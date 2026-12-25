# Copyright 2026 OpenVoiceOS
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The trained-model cache: atomic entries, reuse on restart, a size limit, an off switch."""
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List
from unittest.mock import patch

import pytest

from ovos_padatious import IntentContainer
from ovos_padatious import training_manager
from ovos_padatious.cache_store import (COMMIT_LOCK, MARKER, STAGING_PREFIX, STALE_STAGING_SECONDS,
                                        adopt_cache_dir, cache_entries, cache_size, commit_entry,
                                        mark_cache_dir, orphan_files,
                                        prune_cache, remove_stale_staging, staging_directory,
                                        touch_entry)
from ovos_padatious.intent import Intent
from ovos_padatious.util import has_combining_marks

WEATHER = ["what is the weather", "how is the weather today", "will it rain"]
TIME = ["what time is it", "tell me the time", "what is the time now"]
ALARM = ["set an alarm for {time}", "wake me up at {time}"]


def _trained(cache_dir: Path) -> IntentContainer:
    container = IntentContainer(str(cache_dir))
    container.add_intent("skill:weather", WEATHER)
    container.add_intent("skill:time", TIME)
    container.add_intent("skill:alarm", ALARM)
    container.train()
    return container


def _hashes(cache_dir: Path) -> List[str]:
    return sorted(p.name for p in cache_dir.glob("*.hash"))


def test_a_restart_with_the_same_intents_trains_nothing(tmp_path: Path) -> None:
    _trained(tmp_path)
    # TrainingManager.train catches what a training raises, so the call
    # itself is what has to be absent; padaos would answer the query anyway
    with patch.object(Intent, "train") as train:
        again = _trained(tmp_path)
    train.assert_not_called()
    assert again.calc_intent("what time is it").name == "skill:time"


def test_changed_lines_retrain_only_that_intent(tmp_path: Path) -> None:
    _trained(tmp_path)
    trained = []
    real = Intent.train

    def record(self, data):
        trained.append(self.name)
        return real(self, data)

    with patch.object(Intent, "train", record):
        container = IntentContainer(str(tmp_path))
        container.add_intent("skill:weather", WEATHER + ["is it sunny"])
        container.add_intent("skill:time", TIME)
        container.add_intent("skill:alarm", ALARM)
        container.train(refresh=False)
    assert trained == ["skill:weather"]


_START_AS_VERSION_99 = """
import runpy, sys, types
version = types.ModuleType("ovos_padatious.version")
version.VERSION_MAJOR, version.__version__ = 99, "99.0.0a1"
sys.modules["ovos_padatious.version"] = version
import ovos_padatious
from ovos_padatious.intent import Intent
assert ovos_padatious.__version__ == "99.0.0a1"
trained = []
Intent.train = lambda self, data: trained.append(self.name)
store = runpy.run_path(sys.argv[1])
store["_trained"](sys.argv[2])
print("trained", trained)
"""


def test_a_new_package_version_alone_retrains_nothing(tmp_path: Path) -> None:
    _trained(tmp_path)
    # a new process: the version is read when the package is imported
    result = subprocess.run([sys.executable, "-c", _START_AS_VERSION_99, __file__, str(tmp_path)],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "trained []"


def test_another_training_format_retrains(tmp_path: Path) -> None:
    _trained(tmp_path)
    trained = []
    real = Intent.train

    def record(self, data):
        trained.append(self.name)
        return real(self, data)

    with patch.object(training_manager, "TRAINING_FORMAT", "other"), \
            patch.object(Intent, "train", record):
        _trained(tmp_path)
    assert sorted(trained) == ["skill:alarm", "skill:time", "skill:weather"]


def test_save_leaves_no_staging_directory(tmp_path: Path) -> None:
    _trained(tmp_path)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(STAGING_PREFIX)]
    assert _hashes(tmp_path) == ["skill:alarm.hash", "skill:time.hash", "skill:weather.hash"]


def test_a_save_killed_before_the_commit_leaves_no_hash(tmp_path: Path) -> None:
    """The old hash goes first: a half-moved entry is retrained, never loaded."""
    _trained(tmp_path)
    before = (tmp_path / "skill:weather.intent.net").read_bytes()

    def killed(staging, cache_dir, name):
        os.remove(os.path.join(cache_dir, name + ".hash"))
        net = name + ".intent.net"
        os.replace(os.path.join(staging, net), os.path.join(cache_dir, net))
        raise KeyboardInterrupt  # the process dies between two renames

    container = IntentContainer(str(tmp_path))
    container.add_intent("skill:weather", WEATHER + ["is it sunny"])
    with patch.object(training_manager, "commit_entry", killed):
        with pytest.raises(KeyboardInterrupt):
            container.train()
    assert not (tmp_path / "skill:weather.hash").exists()
    assert (tmp_path / "skill:weather.intent.net").read_bytes() != before

    trained = []
    real = Intent.train

    def record(self, data):
        trained.append(self.name)
        return real(self, data)

    with patch.object(Intent, "train", record):
        restarted = IntentContainer(str(tmp_path))
        restarted.add_intent("skill:weather", WEATHER + ["is it sunny"])
        restarted.train()
    assert trained == ["skill:weather"]


def test_a_corrupt_network_is_retrained(tmp_path: Path) -> None:
    _trained(tmp_path)
    (tmp_path / "skill:time.intent.net").write_text("FANN_FLO_2.1\nnum_layers=")
    container = _trained(tmp_path)
    assert container.calc_intent("tell me the time").name == "skill:time"


def test_commit_moves_the_hash_last(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "x.hash").write_bytes(b"old")
    moved: List[str] = []
    real = os.replace

    def watch(src, dst):
        moved.append(os.path.basename(dst))
        if os.path.basename(dst) != "x.hash":
            assert not (cache / "x.hash").exists(), "the old hash must be gone first"
        return real(src, dst)

    with staging_directory(str(cache)) as staging:
        for name in ("x.hash", "x.intent.net", "x.intent.ids", "x.pos"):
            Path(staging, name).write_text(name)
        with patch("ovos_padatious.cache_store.os.replace", watch):
            commit_entry(staging, str(cache), "x")
    assert moved[-1] == "x.hash"
    assert (cache / "x.hash").read_text() == "x.hash"


def test_commit_without_a_hash_changes_nothing(tmp_path: Path) -> None:
    (tmp_path / "x.hash").write_bytes(b"old")
    with staging_directory(str(tmp_path)) as staging:
        Path(staging, "x.intent.net").write_text("net")
        with pytest.raises(FileNotFoundError):
            commit_entry(staging, str(tmp_path), "x")
    assert (tmp_path / "x.hash").read_bytes() == b"old"
    assert not (tmp_path / "x.intent.net").exists()


def test_stale_staging_directories_are_removed(tmp_path: Path) -> None:
    mark_cache_dir(str(tmp_path))
    old = tmp_path / f"{STAGING_PREFIX}dead"
    old.mkdir()
    (old / "x.hash").write_text("h")
    fresh = tmp_path / f"{STAGING_PREFIX}live"
    fresh.mkdir()
    past = time.time() - 7200
    os.utime(old, (past, past))
    assert remove_stale_staging(str(tmp_path)) == 1
    assert not old.exists()
    assert fresh.exists()


def test_entries_group_their_files_by_the_longest_name(tmp_path: Path) -> None:
    for name in ("s:alarm.cancel.hash", "s:alarm.cancel.intent.net", "s:alarm.cancel.pos",
                 "s:alarm.cancel.all.hash", "s:alarm.cancel.all.intent.net",
                 "s:alarm.cancel.all.pos.{time}.l.net", "{s:ent}.hash", "{s:ent}.samples",
                 "padaos-patterns.json"):
        (tmp_path / name).write_text("x")
    entries = cache_entries(str(tmp_path))
    assert sorted(entries) == ["s:alarm.cancel", "s:alarm.cancel.all", "{s:ent}"]
    assert sorted(os.path.basename(p) for p in entries["s:alarm.cancel"][2]) == [
        "s:alarm.cancel.hash", "s:alarm.cancel.intent.net", "s:alarm.cancel.pos"]
    assert len(entries["s:alarm.cancel.all"][2]) == 3


def _entry(folder: Path, name: str, size: int, age: float) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    mark_cache_dir(str(folder))
    (folder / f"{name}.intent.net").write_bytes(b"n" * size)
    (folder / f"{name}.hash").write_bytes(b"h")
    when = time.time() - age
    os.utime(folder / f"{name}.hash", (when, when))


def test_prune_removes_the_least_recently_used_entries_first(tmp_path: Path) -> None:
    _entry(tmp_path / "en-US", "s:old", 500, age=300)
    _entry(tmp_path / "fr-FR", "s:older", 500, age=600)
    _entry(tmp_path / "en-US", "s:new", 500, age=10)
    (tmp_path / "en-US" / "padaos-patterns.json").write_text("{}")
    removed = prune_cache(str(tmp_path), max_bytes=1000)
    assert removed == 2
    assert sorted(p.name for p in (tmp_path / "en-US").iterdir() if p.name != COMMIT_LOCK) == [
        MARKER, "padaos-patterns.json", "s:new.hash", "s:new.intent.net"]
    assert [p.name for p in (tmp_path / "fr-FR").iterdir() if p.name != COMMIT_LOCK] == [MARKER]
    assert cache_size(str(tmp_path)) <= 900


def test_prune_under_the_limit_or_without_one_removes_nothing(tmp_path: Path) -> None:
    _entry(tmp_path / "en-US", "s:a", 400, age=300)
    assert prune_cache(str(tmp_path), max_bytes=10_000) == 0
    assert prune_cache(str(tmp_path), max_bytes=0) == 0
    assert (tmp_path / "en-US" / "s:a.hash").exists()


def test_a_cache_hit_marks_the_entry_used(tmp_path: Path) -> None:
    _trained(tmp_path)
    past = time.time() - 3600
    os.utime(tmp_path / "skill:time.hash", (past, past))
    _trained(tmp_path)
    assert os.path.getmtime(tmp_path / "skill:time.hash") > past + 1800


def test_touch_of_a_missing_entry_is_harmless(tmp_path: Path) -> None:
    touch_entry(str(tmp_path), "nothing")


def test_combining_mark_check_matches_the_unicode_categories() -> None:
    import unicodedata

    assert not has_combining_marks(["plain ascii line", "another one"])
    assert not has_combining_marks(["qué tiempo hace mañana"])  # precomposed letters
    assert has_combining_marks(["qué"])
    assert has_combining_marks(["मौसम कैसा है"])
    for c in ("̀", "ः", "⃝", "\U000101FD"):
        assert unicodedata.category(c).startswith("M")
        assert has_combining_marks([f"a{c}b"])


def test_combining_mark_check_is_fast_on_long_intents() -> None:
    lines = ["what is the weather like in {location} tomorrow morning please"] * 400
    has_combining_marks(lines)  # builds the set once
    start = time.perf_counter()
    for _ in range(50):
        has_combining_marks(lines)
    assert (time.perf_counter() - start) / 50 < 0.002


def _pipeline(config: dict):
    from ovos_utils.fakebus import FakeBus
    from ovos_padatious.opm import PadatiousPipeline

    return PadatiousPipeline(FakeBus(), config=config)


def test_the_pipeline_keeps_its_models_in_the_configured_cache(tmp_path: Path) -> None:
    pipeline = _pipeline({"intent_cache": str(tmp_path / "cache")})
    try:
        assert pipeline.intent_cache_dir == str(tmp_path / "cache")
        assert all(c.cache_dir.startswith(str(tmp_path / "cache")) for c in pipeline.containers.values())
    finally:
        pipeline.shutdown()
    assert (tmp_path / "cache").is_dir()


def test_the_off_switch_keeps_nothing_after_shutdown(tmp_path: Path) -> None:
    pipeline = _pipeline({"intent_cache": str(tmp_path / "cache"), "persistent_intent_cache": False})
    ephemeral = pipeline.intent_cache_dir
    try:
        assert not ephemeral.startswith(str(tmp_path))
        assert os.path.isdir(ephemeral)
        assert not (tmp_path / "cache").exists()
    finally:
        pipeline.shutdown()
    assert not os.path.exists(ephemeral)


def test_the_pipeline_prunes_a_cache_past_its_limit_on_start(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _entry(cache / "en-US", "s:stale", 600_000, age=86400)
    _entry(cache / "en-US", "s:recent", 600_000, age=10)
    stale_staging = cache / "en-US" / f"{STAGING_PREFIX}dead"
    stale_staging.mkdir()
    past = time.time() - 7200
    os.utime(stale_staging, (past, past))
    pipeline = _pipeline({"intent_cache": str(cache), "intent_cache_max_mb": 1})
    pipeline.shutdown()
    assert not (cache / "en-US" / "s:stale.hash").exists()
    assert (cache / "en-US" / "s:recent.hash").exists()
    assert not stale_staging.exists()


def test_a_limit_that_is_not_a_number_does_not_stop_the_pipeline(tmp_path: Path) -> None:
    pipeline = _pipeline({"intent_cache": str(tmp_path / "cache"), "intent_cache_max_mb": "lots"})
    pipeline.shutdown()


def _orphan(folder: Path, name: str, size: int, age: float) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(b"o" * size)
    when = time.time() - age
    os.utime(path, (when, when))
    return path


def test_prune_removes_networks_no_hash_owns_before_any_entry(tmp_path: Path) -> None:
    """A commit killed after it removed the hash leaves networks no entry owns."""
    _entry(tmp_path / "en-US", "s:kept", 300, age=600)
    orphan = _orphan(tmp_path / "en-US", "s:gone.intent.net", 1_100, age=7200)
    sidecar = _orphan(tmp_path / "en-US", "s:gone.pos.{x}.l.ids", 50, age=7200)
    patterns = tmp_path / "en-US" / "padaos-patterns.json"
    patterns.write_text("{}")
    assert prune_cache(str(tmp_path), max_bytes=1_000) == 0
    assert not orphan.exists() and not sidecar.exists()
    assert (tmp_path / "en-US" / "s:kept.hash").exists()
    assert patterns.exists()


def test_a_recent_network_without_a_hash_may_be_a_commit_in_progress(tmp_path: Path) -> None:
    _orphan(tmp_path / "en-US", "s:moving.intent.net", 10, age=5)
    old = _orphan(tmp_path / "en-US", "s:old.intent.net", 10, age=STALE_STAGING_SECONDS + 60)
    mark_cache_dir(str(tmp_path / "en-US"))
    (tmp_path / "en-US" / COMMIT_LOCK).write_text("")
    assert orphan_files(str(tmp_path / "en-US")) == [str(old)]


def test_a_commit_waits_for_another_committer(tmp_path: Path) -> None:
    """Commits into one cache directory are serialized, also across processes (flock)."""
    import fcntl
    import threading

    with staging_directory(str(tmp_path)) as staging:
        Path(staging, "x.hash").write_text("h")
        Path(staging, "x.intent.net").write_text("n")
        holder = open(tmp_path / COMMIT_LOCK, "a")  # another process's open file
        fcntl.flock(holder, fcntl.LOCK_EX)
        done = threading.Event()
        worker = threading.Thread(target=lambda: (commit_entry(staging, str(tmp_path), "x"), done.set()))
        worker.start()
        assert not done.wait(0.3)
        fcntl.flock(holder, fcntl.LOCK_UN)
        holder.close()
        assert done.wait(5)
        worker.join(5)
    assert (tmp_path / "x.hash").read_text() == "h"


def test_a_save_never_recreates_a_removed_cache_directory(tmp_path: Path) -> None:
    gone = tmp_path / "removed"
    with pytest.raises(FileNotFoundError):
        with staging_directory(str(gone)):
            pass
    assert not gone.exists()


INVALID_LIMITS = ["inf", "1e309", float("inf"), "-inf", float("-inf"), "nan", float("nan"),
                  -1, -0.5, "-3", True, False, "lots", "", None, [], {}]


def _past_the_default_limit(cache: Path) -> None:
    _entry(cache / "en-US", "s:a", 10, age=10)


@pytest.mark.parametrize("limit", INVALID_LIMITS, ids=repr)
def test_a_limit_that_is_not_a_finite_number_uses_the_default(tmp_path: Path, limit) -> None:
    from ovos_utils.log import LOG
    _past_the_default_limit(tmp_path / "cache")
    with patch.object(LOG, "warning") as warning:
        pipeline = _pipeline({"intent_cache": str(tmp_path / "cache"), "intent_cache_max_mb": limit})
    pipeline.shutdown()
    messages = [call.args[0] for call in warning.call_args_list]
    limit_messages = [m for m in messages if "intent_cache_max_mb" in m]
    assert len(limit_messages) == 1
    assert repr(limit) in limit_messages[0] and "512" in limit_messages[0]
    assert (tmp_path / "cache" / "en-US" / "s:a.hash").exists()


@pytest.mark.parametrize("limit", INVALID_LIMITS, ids=repr)
def test_an_invalid_limit_is_the_default_not_one_megabyte_or_none(tmp_path: Path, limit) -> None:
    """600 kB of entries: under the 512 MB default, over the 1 MB that True would mean."""
    cache = tmp_path / "cache"
    _entry(cache / "en-US", "s:a", 600_000, age=100)
    _entry(cache / "en-US", "s:b", 600_000, age=10)
    pipeline = _pipeline({"intent_cache": str(cache), "intent_cache_max_mb": limit})
    pipeline.shutdown()
    assert (cache / "en-US" / "s:a.hash").exists() and (cache / "en-US" / "s:b.hash").exists()


@pytest.mark.parametrize("limit", [0, 0.0, "0"])
def test_a_limit_of_zero_means_no_limit(tmp_path: Path, limit) -> None:
    from ovos_utils.log import LOG
    cache = tmp_path / "cache"
    _entry(cache / "en-US", "s:a", 2_000_000, age=100)
    with patch.object(LOG, "warning") as warning:
        pipeline = _pipeline({"intent_cache": str(cache), "intent_cache_max_mb": limit})
    pipeline.shutdown()
    assert not [c for c in warning.call_args_list if "intent_cache_max_mb" in c.args[0]]
    assert (cache / "en-US" / "s:a.hash").exists()


def test_a_fractional_limit_is_in_megabytes(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _entry(cache / "en-US", "s:a", 400_000, age=100)
    _entry(cache / "en-US", "s:b", 400_000, age=10)
    pipeline = _pipeline({"intent_cache": str(cache), "intent_cache_max_mb": 0.5})
    pipeline.shutdown()
    assert not (cache / "en-US" / "s:a.hash").exists()
    assert (cache / "en-US" / "s:b.hash").exists()


def test_a_foreign_file_does_not_make_prune_remove_every_entry(tmp_path: Path) -> None:
    for i in range(5):
        _entry(tmp_path / "en-US", f"s:e{i}", 100, age=100 - i)
    (tmp_path / "en-US" / "big.bin").write_bytes(b"x" * 2_000_000)
    assert prune_cache(str(tmp_path), max_bytes=1_000_000) == 0
    assert _hashes(tmp_path / "en-US") == [f"s:e{i}.hash" for i in range(5)]
    assert (tmp_path / "en-US" / "big.bin").exists()


def test_entries_over_the_limit_are_pruned_beside_a_foreign_file(tmp_path: Path) -> None:
    for i in range(5):
        _entry(tmp_path / "en-US", f"s:e{i}", 300, age=100 - i)
    (tmp_path / "en-US" / "big.bin").write_bytes(b"x" * 2_000_000)
    assert prune_cache(str(tmp_path), max_bytes=1_000) == 3
    assert _hashes(tmp_path / "en-US") == ["s:e3.hash", "s:e4.hash"]


def test_prune_leaves_a_directory_the_cache_did_not_create(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "pic.hash").write_text("h")
    (photos / "pic.samples").write_bytes(b"s" * 3_000_000)
    _entry(tmp_path / "en-US", "s:a", 100, age=10)
    assert prune_cache(str(tmp_path), max_bytes=1_000) == 0
    assert (photos / "pic.hash").exists() and (photos / "pic.samples").exists()
    assert cache_size(str(tmp_path)) == 101


def test_stale_staging_is_not_removed_from_a_directory_without_the_marker(tmp_path: Path) -> None:
    old = tmp_path / f"{STAGING_PREFIX}dead"
    old.mkdir()
    past = time.time() - 7200
    os.utime(old, (past, past))
    assert remove_stale_staging(str(tmp_path)) == 0
    assert old.exists()


def test_a_save_marks_the_language_directory(tmp_path: Path) -> None:
    _trained(tmp_path)
    assert (tmp_path / MARKER).is_file()


def test_the_pipeline_adopts_the_served_languages_of_an_older_cache(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _entry(cache / "en-US", "s:old", 600_000, age=86400)
    _entry(cache / "en-US", "s:recent", 600_000, age=10)
    (cache / "en-US" / MARKER).unlink()  # written by a version without the marker
    _entry(cache / "xx-XX", "s:other", 600_000, age=99999)  # a language nobody serves
    (cache / "xx-XX" / MARKER).unlink()
    pipeline = _pipeline({"intent_cache": str(cache), "intent_cache_max_mb": 1})
    pipeline.shutdown()
    assert (cache / "en-US" / MARKER).is_file()
    assert not (cache / "en-US" / "s:old.hash").exists()
    assert (cache / "en-US" / "s:recent.hash").exists()
    assert not (cache / "xx-XX" / MARKER).exists()
    assert (cache / "xx-XX" / "s:other.hash").exists()


def test_adopting_needs_an_entry(tmp_path: Path) -> None:
    assert adopt_cache_dir(str(tmp_path / "missing")) is False
    (tmp_path / "note.txt").write_text("x")
    assert adopt_cache_dir(str(tmp_path)) is False
    assert not (tmp_path / MARKER).exists()


def test_staging_bytes_do_not_count_toward_the_limit(tmp_path: Path) -> None:
    _entry(tmp_path / "en-US", "s:a", 300, age=10)
    leftover = tmp_path / "en-US" / f"{STAGING_PREFIX}dead"
    leftover.mkdir()
    (leftover / "s:x.intent.net").write_bytes(b"x" * 5_000_000)
    assert cache_size(str(tmp_path)) == 301
    assert prune_cache(str(tmp_path), max_bytes=1_000) == 0
    assert (tmp_path / "en-US" / "s:a.hash").exists()
    assert leftover.exists()  # younger than an hour: another process may be saving


def test_shutdown_waits_for_training_before_it_removes_the_ephemeral_cache(tmp_path: Path) -> None:
    import threading

    pipeline = _pipeline({"persistent_intent_cache": False})
    ephemeral = pipeline.intent_cache_dir
    lang_dir = next(iter(pipeline.containers.values())).cache_dir
    finished = threading.Event()

    def late_pass():
        time.sleep(0.3)  # a network still training when shutdown starts
        Path(lang_dir, "late.intent.net").write_text("n")
        finished.set()

    trainer = threading.Thread(target=late_pass, daemon=True)
    with pipeline._train_spawn_lock:
        pipeline._background_trainer = trainer
    trainer.start()
    pipeline.shutdown()
    assert finished.is_set()
    assert not os.path.exists(ephemeral)



def test_pruning_waits_for_a_commit_in_progress(tmp_path: Path) -> None:
    """A network listed as unowned before a commit publishes its hash is not removed under it."""
    import fcntl
    import threading

    lang = tmp_path / "en-US"
    _entry(lang, "s:least_used", 1_000, age=600)
    network = _orphan(lang, "s:moving.intent.net", 50, age=STALE_STAGING_SECONDS + 60)
    holder = open(lang / COMMIT_LOCK, "a")  # another process committing s:moving
    fcntl.flock(holder, fcntl.LOCK_EX)
    done = threading.Event()
    pruner = threading.Thread(target=lambda: (prune_cache(str(tmp_path), max_bytes=1_000), done.set()))
    pruner.start()
    try:
        assert not done.wait(0.3)
        (lang / "s:moving.hash").write_bytes(b"h")  # the commit publishes its hash
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        holder.close()
    assert done.wait(5)
    pruner.join(5)
    assert network.exists()  # owned by the hash its commit published
    assert not (lang / "s:least_used.hash").exists()


def test_an_entry_committed_again_since_the_listing_is_not_evicted(tmp_path: Path) -> None:
    from ovos_padatious import cache_store

    _entry(tmp_path / "en-US", "s:old", 600, age=600)
    _entry(tmp_path / "en-US", "s:new", 600, age=10)
    listed = cache_store.cache_entries

    def listing_then_commit(cache_dir: str):
        entries = listed(cache_dir)
        os.utime(tmp_path / "en-US" / "s:old.hash")  # a commit lands after the listing
        return entries

    with patch.object(cache_store, "cache_entries", listing_then_commit):
        prune_cache(str(tmp_path), max_bytes=1_000)
    assert (tmp_path / "en-US" / "s:old.hash").exists()
    assert (tmp_path / "en-US" / "s:old.intent.net").exists()


def test_a_directory_that_cannot_be_locked_does_not_stop_the_pruning_of_the_others(
        tmp_path: Path) -> None:
    _entry(tmp_path / "aa", "s:locked", 600, age=900)
    _entry(tmp_path / "bb", "s:old", 600, age=600)
    _entry(tmp_path / "bb", "s:new", 600, age=10)
    stale = _orphan(tmp_path / "bb", "s:gone.intent.net", 50, age=2 * STALE_STAGING_SECONDS)
    os.chmod(tmp_path / "aa", 0o500)  # no .commit.lock can be made in it
    try:
        removed = prune_cache(str(tmp_path), max_bytes=1_500)
    finally:
        os.chmod(tmp_path / "aa", 0o700)
    assert removed == 1
    assert (tmp_path / "aa" / "s:locked.hash").exists()
    assert not (tmp_path / "bb" / "s:old.hash").exists()
    assert (tmp_path / "bb" / "s:new.hash").exists()
    assert not stale.exists()


def test_recent_networks_without_a_hash_never_make_an_entry_go(tmp_path: Path) -> None:
    """In-flight files of another process are not counted against the limit."""
    _entry(tmp_path / "en-US", "s:kept", 300, age=600)
    moving = _orphan(tmp_path / "en-US", "s:moving.intent.net", 1_100, age=5)
    assert prune_cache(str(tmp_path), max_bytes=1_000) == 0
    assert (tmp_path / "en-US" / "s:kept.hash").exists()
    assert moving.exists()


def test_a_pass_that_outlives_the_shutdown_wait_removes_the_ephemeral_cache_when_it_ends(
        tmp_path: Path) -> None:
    import threading

    pipeline = _pipeline({"persistent_intent_cache": False})
    pipeline._EPHEMERAL_SHUTDOWN_WAIT_S = 0.05
    ephemeral = pipeline.intent_cache_dir
    lang_dir = next(iter(pipeline.containers.values())).cache_dir
    release = threading.Event()

    def slow_pass():
        release.wait(10)
        Path(lang_dir, "late.intent.net").write_text("n")  # still writing after the wait

    trainer = threading.Thread(target=slow_pass, daemon=True)
    with pipeline._train_spawn_lock:
        pipeline._background_trainer = trainer
    trainer.start()
    pipeline.shutdown()
    assert os.path.isdir(lang_dir)  # never removed under a writer
    release.set()
    trainer.join(5)
    deadline = time.monotonic() + 5
    while os.path.exists(ephemeral) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not os.path.exists(ephemeral)


def test_no_training_pass_starts_after_shutdown(tmp_path: Path) -> None:
    pipeline = _pipeline({"intent_cache": str(tmp_path / "cache")})
    pipeline.shutdown()
    pipeline._spawn_background_trainer()
    assert pipeline._background_trainer is None


def test_shutdown_waits_for_an_instant_train_pass_before_it_removes_the_ephemeral_cache(
        tmp_path: Path) -> None:
    """instant_train trains on the caller's thread, which is no thread of the pipeline."""
    import threading

    pipeline = _pipeline({"persistent_intent_cache": False, "instant_train": True})
    pipeline._EPHEMERAL_SHUTDOWN_WAIT_S = 0.05
    ephemeral = pipeline.intent_cache_dir
    lang_dir = next(iter(pipeline.containers.values())).cache_dir
    container = next(iter(pipeline.containers.values()))
    inside, release = threading.Event(), threading.Event()

    def slow_train(*args, **kwargs):
        inside.set()
        release.wait(10)
        Path(lang_dir, "late.intent.net").write_text("n")

    with patch.object(type(container), "needs_compile", new_callable=lambda: property(lambda self: True)), \
            patch.object(container, "train", slow_train):
        caller = threading.Thread(target=pipeline.train, daemon=True)  # a bus handler thread
        caller.start()
        assert inside.wait(5)
        pipeline.shutdown()
        assert os.path.isdir(lang_dir)  # never removed under the pass
        release.set()
        caller.join(5)
    deadline = time.monotonic() + 5
    while os.path.exists(ephemeral) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not os.path.exists(ephemeral)


def test_no_instant_train_pass_starts_after_shutdown(tmp_path: Path) -> None:
    pipeline = _pipeline({"intent_cache": str(tmp_path / "cache"), "instant_train": True})
    container = next(iter(pipeline.containers.values()))
    pipeline.shutdown()
    with patch.object(type(container), "needs_compile", new_callable=lambda: property(lambda self: True)), \
            patch.object(container, "train") as train:
        pipeline.train()
    train.assert_not_called()


def test_the_background_worker_stops_after_shutdown_instead_of_spinning(tmp_path: Path) -> None:
    pipeline = _pipeline({"intent_cache": str(tmp_path / "cache")})
    container = next(iter(pipeline.containers.values()))
    with patch.object(type(container), "needs_compile", new_callable=lambda: property(lambda self: True)), \
            patch.object(type(container), "_wait_for_quiet", lambda self: None):
        pipeline.shutdown()
        worker = __import__("threading").Thread(target=pipeline._train_worker, daemon=True)
        worker.start()
        worker.join(2)
        assert not worker.is_alive()
