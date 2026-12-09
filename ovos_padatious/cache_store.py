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
"""The on-disk layout of the trained-model cache: atomic entries, bounded size.

An entry is one trained intent or entity: ``<name>.hash`` plus the files its
``save()`` writes beside it (``<name>.intent.net``, ``<name>.intent.ids``,
``<name>.pos``, ``<name>.pos.<token>.<l|r>.<net|ids>``, ``<name>.samples``).
The ``.hash`` file is the commit point: :class:`TrainingManager` loads an entry
only when its hash matches the registration, so an entry is written to a
staging directory first and moved in with its old hash removed first and the
new hash moved last. A process killed at any moment leaves either no hash
(the entry is retrained) or a hash whose files are all complete.

Only directories the cache created are touched by cleanup: each language
directory holds a :data:`MARKER` file, written when the cache first saves into
it. A directory with entries but no marker (written by an older version) is
adopted by :func:`adopt_cache_dir` when the running process serves its
language; any other directory is left alone, size and all.

Loading an entry refreshes the modification time of its hash, so the oldest
hashes belong to the entries no registration asked for the longest: those are
removed first when a cache grows past its limit.
"""
import os
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from typing import Dict, Iterator, List, Tuple

from ovos_utils.log import LOG

try:  # serializes commits between processes sharing a cache (POSIX)
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

#: Prefix of the per-save staging directories inside a cache directory.
STAGING_PREFIX = ".staging-"
#: A staging directory older than this belongs to a process that died. Model
#: files without a hash are left alone for as long: a commit may be moving them.
STALE_STAGING_SECONDS = 3600.0
#: Written into every language directory the cache creates or first saves
#: into. Cleanup (pruning, staging removal) only touches directories with it.
MARKER = ".padatious-intent-cache"
#: The file every commit in one cache directory takes an exclusive lock on.
COMMIT_LOCK = ".commit.lock"
_commit_lock = threading.Lock()
#: What follows ``<name>`` in the files of one entry (see the module docstring).
_ENTRY_SUFFIXES = (".intent.", ".pos.", ".samples")
_ENTRY_EXACT = (".pos",)


def mark_cache_dir(cache_dir: str) -> None:
    """Write :data:`MARKER` into ``cache_dir`` unless it is there."""
    marker = os.path.join(cache_dir, MARKER)
    if not os.path.isfile(marker):
        with open(marker, "a"):
            pass


def adopt_cache_dir(cache_dir: str) -> bool:
    """Mark a directory of entries that an older version wrote.

    Args:
        cache_dir (str): The cache directory of a language the process serves.

    Returns:
        bool: Whether the directory now carries the marker.
    """
    try:
        names = os.listdir(cache_dir)
    except OSError:
        return False
    if MARKER in names:
        return True
    if not any(n.endswith(".hash") for n in names):
        return False
    mark_cache_dir(cache_dir)
    return True


def _is_cache_dir(path: str) -> bool:
    return os.path.isfile(os.path.join(path, MARKER))


@contextmanager
def _commit_guard(cache_dir: str) -> Iterator[None]:
    """Hold the commit lock of ``cache_dir``: no commit runs until the block ends.

    Between threads of one process (``_commit_lock``) and, on POSIX, between
    processes sharing the directory (an exclusive ``flock`` on ``.commit.lock``).

    Args:
        cache_dir (str): The cache directory of one language.

    Yields:
        None
    """
    with _commit_lock, open(os.path.join(cache_dir, COMMIT_LOCK), "a") as lock_file:
        if fcntl is not None:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield


@contextmanager
def staging_directory(cache_dir: str) -> Iterator[str]:
    """A private directory beside the cache, removed when the block ends.

    Created inside ``cache_dir`` so that moving its files into the cache is a
    rename on the same filesystem.

    Args:
        cache_dir (str): The cache directory of one language.

    Yields:
        str: The staging directory.
    """
    # never recreated here: a cache directory removed on purpose (the
    # ephemeral cache at shutdown) must not come back from a late save
    if not os.path.isdir(cache_dir):
        raise FileNotFoundError(cache_dir)
    mark_cache_dir(cache_dir)
    staging = tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=cache_dir)
    try:
        yield staging
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def commit_entry(staging: str, cache_dir: str, name: str) -> None:
    """Move the entry ``name`` saved in ``staging`` into ``cache_dir``.

    The old ``<name>.hash`` is removed before any file is replaced and the new
    one is moved in last, each with an atomic rename. Commits into one cache
    directory are serialized, between threads and between processes sharing
    the directory (an exclusive ``flock`` on ``.commit.lock``), so one
    committer's hash never ends up over another committer's networks.

    Args:
        staging (str): The directory ``save()`` wrote to.
        cache_dir (str): The cache directory of one language.
        name (str): The entry's name (the intent or wrapped entity name).

    Raises:
        FileNotFoundError: ``save()`` wrote no ``<name>.hash``.
    """
    hash_file = name + ".hash"
    if not os.path.isfile(os.path.join(staging, hash_file)):
        raise FileNotFoundError(os.path.join(staging, hash_file))
    mark_cache_dir(cache_dir)
    with _commit_guard(cache_dir):
        try:
            os.remove(os.path.join(cache_dir, hash_file))
        except FileNotFoundError:
            pass
        for file_name in sorted(os.listdir(staging)):
            if file_name != hash_file:
                os.replace(os.path.join(staging, file_name), os.path.join(cache_dir, file_name))
        os.replace(os.path.join(staging, hash_file), os.path.join(cache_dir, hash_file))


def touch_entry(cache_dir: str, name: str) -> None:
    """Mark the entry ``name`` as used now, so a size limit removes it last.

    Args:
        cache_dir (str): The cache directory of one language.
        name (str): The entry's name.
    """
    try:
        os.utime(os.path.join(cache_dir, name + ".hash"))
    except OSError:
        pass


def remove_stale_staging(cache_dir: str, now: float = 0.0) -> int:
    """Remove the staging directories a killed process left behind.

    A directory without :data:`MARKER` is not the cache's and is left alone.

    Args:
        cache_dir (str): The cache directory of one language.
        now (float): The current time; ``time.time()`` when 0.

    Returns:
        int: How many directories were removed.
    """
    now = now or time.time()
    removed = 0
    if not _is_cache_dir(cache_dir):
        return 0
    try:
        names = os.listdir(cache_dir)
    except OSError:
        return 0
    for file_name in names:
        path = os.path.join(cache_dir, file_name)
        if not file_name.startswith(STAGING_PREFIX) or not os.path.isdir(path):
            continue
        try:
            if now - os.path.getmtime(path) < STALE_STAGING_SECONDS:
                continue
        except OSError:
            continue
        shutil.rmtree(path, ignore_errors=True)
        removed += 1
    return removed


def _owner(file_name: str, names: List[str]) -> str:
    """The longest entry name ``file_name`` belongs to, or ``""``."""
    for name in names:  # longest first
        rest = file_name[len(name):] if file_name.startswith(name) else None
        if rest is None:
            continue
        if rest == ".hash" or rest in _ENTRY_EXACT or rest.startswith(_ENTRY_SUFFIXES):
            return name
    return ""


def cache_entries(cache_dir: str) -> Dict[str, Tuple[float, int, List[str]]]:
    """Every committed entry of one cache directory.

    Args:
        cache_dir (str): The cache directory of one language.

    Returns:
        dict: ``name -> (hash mtime, total bytes, file paths)``.
    """
    try:
        files = [f for f in os.listdir(cache_dir)
                 if os.path.isfile(os.path.join(cache_dir, f))]
    except OSError:
        return {}
    names = sorted((f[:-len(".hash")] for f in files if f.endswith(".hash")),
                   key=len, reverse=True)
    entries: Dict[str, Tuple[float, int, List[str]]] = {}
    for file_name in files:
        name = _owner(file_name, names)
        if not name:
            continue
        path = os.path.join(cache_dir, file_name)
        try:
            size = os.path.getsize(path)
        except OSError:
            continue
        mtime, total, paths = entries.get(name, (0.0, 0, []))
        if file_name == name + ".hash":
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                pass
        entries[name] = (mtime, total + size, paths + [path])
    return entries


def _model_file(file_name: str) -> bool:
    """Whether ``file_name`` has the shape of a saved network or its sidecar."""
    return (file_name.endswith((".pos", ".samples"))
            or ".intent." in file_name or ".pos." in file_name)


def _unowned_model_files(cache_dir: str) -> List[str]:
    """Model files of ``cache_dir`` that no ``.hash`` owns, whatever their age."""
    try:
        files = [f for f in os.listdir(cache_dir)
                 if os.path.isfile(os.path.join(cache_dir, f))]
    except OSError:
        return []
    names = sorted((f[:-len(".hash")] for f in files if f.endswith(".hash")),
                   key=len, reverse=True)
    return [os.path.join(cache_dir, f) for f in files
            if not f.endswith(".hash") and _model_file(f) and not _owner(f, names)]


def _older_than_staging_limit(path: str, now: float) -> bool:
    """Whether ``path`` was last changed :data:`STALE_STAGING_SECONDS` ago or more."""
    try:
        return now - os.path.getmtime(path) >= STALE_STAGING_SECONDS
    except OSError:
        return False


def orphan_files(cache_dir: str, now: float = 0.0) -> List[str]:
    """Model files no ``.hash`` owns, older than :data:`STALE_STAGING_SECONDS`.

    A commit removes the old hash before it moves the networks in, so a
    process killed in between leaves networks that no entry owns: never
    loaded, never pruned as an entry. Files of another shape (the padaos
    pattern cache, the commit lock) are not model files. Call it under
    :func:`_commit_guard` before removing what it returns: a commit in
    progress also has networks no hash owns yet.

    Args:
        cache_dir (str): The cache directory of one language.
        now (float): The current time; ``time.time()`` when 0.

    Returns:
        List[str]: Their paths.
    """
    now = now or time.time()
    return [path for path in _unowned_model_files(cache_dir)
            if _older_than_staging_limit(path, now)]


def _cache_dirs(cache_root: str) -> List[str]:
    """The language directories under ``cache_root`` that carry the marker."""
    paths = (os.path.join(cache_root, folder) for folder in sorted(os.listdir(cache_root)))
    return [path for path in paths if _is_cache_dir(path)]


def cache_size(cache_root: str) -> int:
    """Total bytes of the entries cleanup may remove.

    Files that are not entries (staging directories, the padaos pattern
    cache) and directories without :data:`MARKER` do not count.

    Args:
        cache_root (str): The directory holding one cache directory per language.

    Returns:
        int: The size in bytes.
    """
    return sum(size for path in _cache_dirs(cache_root)
               for _, size, _ in cache_entries(path).values())


def prune_cache(cache_root: str, max_bytes: int) -> int:
    """Remove the least recently used entries until the cache fits ``max_bytes``.

    It removes down to 90 % of the limit, so a cache at its limit is not
    pruned again on every start. The limit counts only entries, in the language
    directories that carry :data:`MARKER`; every such directory shares it.
    Model files no entry owns (left by a commit that was killed, see
    :func:`orphan_files`) are removed first, at any limit. Then the least
    recently used entries go, each under the commit lock and only if its hash
    is unchanged since the listing. Other files (the padaos pattern cache,
    staging directories) and unmarked directories are never counted or
    removed.

    Args:
        cache_root (str): The directory holding one cache directory per language.
        max_bytes (int): The limit; 0 or less means no limit.

    Returns:
        int: How many entries were removed.
    """
    if not os.path.isdir(cache_root):
        return 0
    cache_dirs = _cache_dirs(cache_root)
    for path in cache_dirs:
        # under the commit lock: a commit in progress has networks no hash
        # owns yet. A directory that cannot be locked is skipped.
        try:
            with _commit_guard(path):
                for orphan in orphan_files(path):
                    try:
                        os.remove(orphan)
                    except OSError:
                        pass
        except OSError:
            continue
    if max_bytes <= 0:
        return 0
    candidates = [(mtime, size, path, name, paths) for path in cache_dirs
                  for name, (mtime, size, paths) in cache_entries(path).items()]
    total = sum(size for _, size, _, _, _ in candidates)
    if total <= max_bytes:
        return 0
    target = int(max_bytes * 0.9)
    candidates.sort(key=lambda item: (item[0], item[3]))
    removed = 0
    for mtime, size, folder, name, paths in candidates:
        if total <= target:
            break
        try:
            with _commit_guard(folder):
                # committed or loaded again since the listing: its files are no
                # longer the ones listed, or it is no longer the least used
                if os.path.getmtime(os.path.join(folder, name + ".hash")) != mtime:
                    continue
                # the hash first: what is left of an entry is never loaded again
                for path in sorted(paths, key=lambda p: not p.endswith(".hash")):
                    try:
                        os.remove(path)
                    except OSError:
                        pass
        except OSError:
            # the entry is gone, or its directory cannot be locked
            continue
        total -= size
        removed += 1
    LOG.info(f"padatious intent cache pruned: {removed} least recently used entries removed, "
             f"{total / 1e6:.1f} MB of entries left (limit {max_bytes / 1e6:.1f} MB)")
    return removed
