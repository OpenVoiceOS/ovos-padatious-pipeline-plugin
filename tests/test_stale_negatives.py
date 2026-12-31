"""A network trains against the lines of all other intents, so it has to be
trained again when those lines change what the network sees. A restart that
changes nothing must still train nothing, whatever the order and the timing
of the registrations."""
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

from ovos_bus_client.message import Message
from ovos_utils.messagebus import FakeBus

from ovos_padatious import training_manager
from ovos_padatious.entity import Entity
from ovos_padatious.entity_edge import EntityEdge
from ovos_padatious.intent import Intent
from ovos_padatious.intent_container import IntentContainer
from ovos_padatious.negatives import Negatives
from ovos_padatious.opm import PadatiousPipeline
from ovos_padatious.simple_intent import SimpleIntent
from ovos_padatious.training_manager import TrainingManager

SKILLS = {
    "lights:on": ["turn on the {thing}", "switch the {thing} on"],
    "lights:off": ["turn off the {thing}", "switch the {thing} off"],
    "music:play": ["play {song}", "put on some {genre} music"],
    "clock:time": ["what time is it", "tell me the time"],
}
# shares words with lights:on ("turn", "on", "the") and none with clock:time
CHANGED = {**SKILLS, "music:play": SKILLS["music:play"] + ["turn on the music"]}


# lines of ovos-ocp-pipeline-plugin and ovos-skill-alerts, en-US
OCP = {
    "ocp:play": ["play {query}", "start {query}"],
    "ocp:next": ["next song", "play the next song", "go to the next song", "skip song"],
}
ALERTS = {
    "alerts:change_media_properties": [
        "(change|set|adjust|make) (my|the|my next|the next) {schedkind} to be (audible|playable|recorded)",
        "(change|set|adjust|make) (my|the|my next|the next) {schedkind} to play {mediaform}",
        "(change|set|adjust) (my|the|my next|the next) {schedkind} sound to {mediaform}",
        "(set|make) my alarm to play {mediakind}",
    ],
    "alerts:create_reminder": [
        "(set|create|add|schedule) a [new] reminder [to {reminder}] [at {date}]",
        "remind (me|us) [to {reminder}] [at {date}]",
        "remind me in {duration} [to {reminder}]",
    ],
}


class TestStaleNegatives(unittest.TestCase):
    def setUp(self):
        self.cache = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.cache, ignore_errors=True)
        self.trained = []
        # the pipelines of other test modules can still train in their own threads
        here = threading.get_ident()
        for cls in (Intent, Entity):
            real = cls.train

            def counting(obj, data, real=real):
                if threading.get_ident() == here:
                    self.trained.append(obj.name)
                return real(obj, data)

            patcher = mock.patch.object(cls, "train", counting)
            patcher.start()
            self.addCleanup(patcher.stop)

    def boot(self, skills, cache=None, passes=(), entities=None):
        """Register ``skills`` in order; train after each name in ``passes`` and at the end."""
        self.trained.clear()
        container = IntentContainer(cache or self.cache)
        self.addCleanup(container.shutdown)
        for name, lines in (entities or {}).items():
            container.add_entity(name, lines)
        for name, lines in skills.items():
            container.add_intent(name, lines)
            if name in passes:
                container.train(refresh=False)
        container.train()
        return container

    @staticmethod
    def score(container, name, query):
        return next(m.conf for m in container.calc_intents(query) if m.name == name)

    def test_a_changed_intent_retrains_the_ones_that_see_its_lines(self):
        self.boot(SKILLS)
        container = self.boot(CHANGED)
        self.assertIn("lights:on", self.trained)
        self.assertNotIn("clock:time", self.trained)
        fresh = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, fresh, ignore_errors=True)
        expected = self.boot(CHANGED, cache=fresh)
        for query in ("turn on the music", "turn on the lamp", "turn the music"):
            for name in ("lights:on", "lights:off"):
                self.assertEqual(self.score(container, name, query),
                                 self.score(expected, name, query), (name, query))

    def assert_answers_like_an_empty_cache(self, container, skills):
        fresh = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, fresh, ignore_errors=True)
        expected = self.boot(skills, cache=fresh)
        for query in ("make my next alarm to play loud music", "change my alarm to play the news",
                      "remind me to play the next song at noon", "play the next song",
                      "play some jazz music", "start a reminder song"):
            # the networks alone: padaos would hide them where a line matches exactly
            got, want = ({m.name: (m.conf, m.matches) for m in c.intents.calc_intents(query, c.entities)}
                         for c in (container, expected))
            self.assertEqual(got, want, query)

    def test_a_new_skill_gives_the_scores_and_slot_values_of_an_empty_cache(self):
        for before, added in ((OCP, ALERTS), (ALERTS, OCP)):
            with self.subTest(before=list(before)):
                cache = tempfile.mkdtemp()
                self.addCleanup(shutil.rmtree, cache, ignore_errors=True)
                self.boot(before, cache=cache)
                skills = {**before, **added}
                self.assert_answers_like_an_empty_cache(self.boot(skills, cache=cache), skills)

    def test_a_changed_skill_gives_the_scores_and_slot_values_of_an_empty_cache(self):
        self.boot({**ALERTS, **OCP})
        lines = OCP["ocp:next"] + ["put the next song on", "make the next song loud music"]
        changed = {**ALERTS, **OCP, "ocp:next": lines}
        self.assert_answers_like_an_empty_cache(self.boot(changed), changed)

    def test_another_word_order_trains_only_the_slot_networks(self):
        self.boot({"a:x": ["put {song} on now"], "b:y": ["put it on now"]})
        with mock.patch.object(SimpleIntent, "train", autospec=True, side_effect=SimpleIntent.train) as intents, \
                mock.patch.object(EntityEdge, "train", autospec=True, side_effect=EntityEdge.train) as slots:
            self.boot({"a:x": ["put {song} on now"], "b:y": ["on it put now"]})
        ours = {"a:x", "b:y"}  # not the ones of a pipeline that another test module left training
        self.assertEqual([net.args[0].name for net in intents.call_args_list if net.args[0].name in ours], ["b:y"])
        self.assertEqual({(edge.args[0].intent_name, edge.args[0].key) for edge in slots.call_args_list
                          if edge.args[0].intent_name in ours},
                         {("a:x", "{song}.l"), ("a:x", "{song}.r")})

    def test_a_replaced_line_is_enough(self):
        self.boot({"a:x": ["open the door"], "b:y": ["the open window", "shut it"]})
        self.boot({"a:x": ["open the door"], "b:y": ["the window", "shut it"]})
        self.assertCountEqual(self.trained, ["a:x", "b:y"])

    def test_a_new_intent_retrains_the_ones_that_see_its_lines(self):
        self.boot(SKILLS)
        self.boot({**SKILLS, "tv:on": ["turn on the television"]})
        self.assertIn("lights:on", self.trained)

    def test_a_changed_entity_retrains_the_other_entities(self):
        self.boot(SKILLS, entities={"thing": ["lamp", "big lamp"], "song": ["yesterday"]})
        self.boot(SKILLS, entities={"thing": ["lamp", "big lamp"], "song": ["yesterday", "the lamp"]})
        self.assertCountEqual(self.trained, ["{thing}", "{song}"])

    def test_a_restart_without_a_change_trains_nothing(self):
        self.boot(SKILLS)
        backwards = dict(reversed(list(SKILLS.items())))
        self.boot(backwards)
        self.assertEqual(self.trained, [])
        # passes that run while most skills are still missing
        self.boot(SKILLS, passes=SKILLS)
        self.assertEqual(self.trained, [])
        self.trained.clear()
        container = IntentContainer(self.cache)
        self.addCleanup(container.shutdown)
        for name, lines in backwards.items():
            container.add_intent(name, lines)
            container.train()
        self.assertEqual(self.trained, [])

    def test_the_restart_after_a_refresh_trains_nothing(self):
        self.boot(SKILLS)
        self.boot(CHANGED)
        self.boot(CHANGED)
        self.assertEqual(self.trained, [])

    def test_an_intent_trained_before_the_last_skill_registered_is_refreshed(self):
        self.boot(CHANGED, passes=["lights:on"])
        self.assertEqual(self.trained.count("lights:on"), 2)

    def test_a_skill_that_was_absent_during_a_change_is_seen_when_it_returns(self):
        self.boot({n: SKILLS[n] for n in ("lights:on", "clock:time")})
        self.boot(CHANGED)
        self.assertIn("lights:on", self.trained)

    def test_a_cache_without_the_record_is_refreshed_once(self):
        self.boot(SKILLS)
        for file_name in os.listdir(self.cache):
            if file_name.endswith(".seen"):
                os.remove(os.path.join(self.cache, file_name))
        self.boot(SKILLS)
        self.assertCountEqual(self.trained, SKILLS)
        self.boot(SKILLS)
        self.assertEqual(self.trained, [])

    def test_an_intent_removed_during_the_refresh_stays_removed(self):
        self.boot(SKILLS)
        container = IntentContainer(self.cache)
        self.addCleanup(container.shutdown)
        for name, lines in CHANGED.items():
            container.add_intent(name, lines)
        container.train(refresh=False)
        real = Intent.save

        def remove_then_save(obj, folder):
            container.remove_intent(obj.name)
            return real(obj, folder)

        with mock.patch.object(Intent, "save", remove_then_save):
            container.refresh()
        self.assertNotIn("lights:on", container.intent_names)

    def stale(self):
        """A container on the trained cache where ``music:play`` changed, not refreshed."""
        self.boot(SKILLS)
        container = IntentContainer(self.cache)
        self.addCleanup(container.shutdown)
        for name, lines in CHANGED.items():
            container.add_intent(name, lines)
        container.train(refresh=False)
        self.trained.clear()
        return container

    def test_a_cache_that_cannot_be_written_stops_the_refresh(self):
        self.boot(SKILLS, entities={"thing": ["lamp"], "song": ["yesterday"]})
        for file_name in os.listdir(self.cache):  # as an older version leaves it
            if file_name.endswith(".seen"):
                os.remove(os.path.join(self.cache, file_name))
        for _ in range(2):  # each start: nothing reaches the disk
            container = IntentContainer(self.cache)
            self.addCleanup(container.shutdown)
            for name, lines in (("thing", ["lamp"]), ("song", ["yesterday"])):
                container.add_entity(name, lines)
            for name, lines in SKILLS.items():
                container.add_intent(name, lines)
            container.train(refresh=False)
            self.trained.clear()
            with mock.patch.object(Intent, "save", side_effect=OSError(28, "No space left on device")), \
                    mock.patch.object(Entity, "save", side_effect=OSError(28, "No space left on device")):
                container.refresh()
                self.assertEqual(len(self.trained), 1)
                self.assertFalse(container.needs_refresh)
            self.assertCountEqual(container.intent_names, SKILLS)

    def test_one_model_that_fails_does_not_stop_the_others(self):
        container = self.stale()
        real = Intent.train

        def failing(obj, data):
            if obj.name == "lights:on":
                raise ValueError("bad model")
            return real(obj, data)

        with mock.patch.object(Intent, "train", failing):
            container.refresh()
        self.assertIn("lights:off", self.trained)
        self.assertIn("lights:on", container.intent_names)
        self.assertFalse(container.needs_refresh)

    def test_a_pass_inside_an_unchanged_registration_still_sees_its_lines(self):
        manager = TrainingManager(Intent, self.cache)
        manager.add("a:x", ["turn on the music"])
        manager.train()
        manager.add("b:y", ["turn on the {thing}"])
        real = training_manager.lines_hash

        def pass_in_between(lines):
            with mock.patch.object(training_manager, "lines_hash", real):
                manager.train()
            return real(lines)

        with mock.patch.object(training_manager, "lines_hash", pass_in_between):
            manager.add("a:x", ["turn on the music"])
        model = next(o for o in manager.objects if o.name == "b:y")
        self.assertIn(manager.registered["a:x"], model.seen)
        self.assertEqual(model.rows, model.digest_rows(Negatives(manager.train_data), manager.train_data))


class TestPipelineRefresh(unittest.TestCase):
    """The pipeline refreshes in the background, once the registrations are quiet."""

    LANG = "en-US"

    def pipeline(self, quiet, **config):
        cache = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, cache, ignore_errors=True)
        for name, value in (("_REFRESH_QUIET_S", quiet), ("_TRAIN_DEBOUNCE_S", 0.05)):
            patcher = mock.patch.object(IntentContainer, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        pipeline = PadatiousPipeline(FakeBus(), config={"intent_cache": cache, **config})
        self.addCleanup(pipeline.shutdown)
        return pipeline, pipeline.containers[self.LANG]

    def register(self, pipeline, name):
        skill_id = name.split(":")[0]
        pipeline.register_intent(Message("padatious:register_intent", {
            "name": name, "samples": CHANGED[name], "lang": self.LANG, "skill_id": skill_id,
        }, {"skill_id": skill_id}))
        self.assertTrue(pipeline.wait_until_trained(timeout=60))

    def wait_for_refresh(self, pipeline, container):
        worker = pipeline._background_trainer
        if worker is not None:
            worker.join(timeout=60)
        self.assertFalse(container.needs_refresh)

    def test_the_worker_refreshes_after_the_quiet_time(self):
        for config in ({}, {"instant_train": True}, {"domain_engine": True}):
            with self.subTest(config):
                pipeline, container = self.pipeline(0.2, **config)
                generation = container.compiled_generation
                for name in CHANGED:
                    self.register(pipeline, name)
                self.wait_for_refresh(pipeline, container)
                self.assertGreater(container.compiled_generation, generation)

    def test_no_refresh_while_registrations_arrive(self):
        for config in ({}, {"disable_padaos": True}):
            with self.subTest(config):
                pipeline, container = self.pipeline(3600, **config)
                with mock.patch.object(IntentContainer, "_refresh") as refresh:
                    for name in CHANGED:
                        self.register(pipeline, name)
                    refresh.assert_not_called()
                self.assertTrue(container.needs_refresh)

    def test_an_unchanged_registration_restarts_the_quiet_time(self):
        for disable_padaos in (False, True):
            with self.subTest(disable_padaos=disable_padaos):
                cache = tempfile.mkdtemp()
                self.addCleanup(shutil.rmtree, cache, ignore_errors=True)
                for _ in range(2):  # the second one loads everything from the cache
                    container = IntentContainer(cache, disable_padaos=disable_padaos)
                    self.addCleanup(container.shutdown)
                    container.add_entity("thing", ["lamp"])
                    entity_delay = container.refresh_delay
                    container._last_dirty_at = 0.0
                    container.add_intent("lights:on", SKILLS["lights:on"])
                    self.assertGreater(entity_delay, 50)
                    self.assertGreater(container.refresh_delay, 50)
                    container.train()


if __name__ == "__main__":
    unittest.main()
