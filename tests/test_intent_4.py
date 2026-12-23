# Copyright 2020 Mycroft AI Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Tests for the OVOS-INTENT-4 spec registration contract.

Padatious consumes the new ``ovos.intent.register.template`` /
``ovos.entity.register`` / deregister / enable / disable topics *in
addition to* the legacy ``padatious:register_intent`` family. These tests
verify the spec payloads land in the same internal container.

"""
from threading import Thread
from unittest import TestCase, mock

from ovos_bus_client.message import Message
from ovos_bus_client.session import Session
from ovos_spec_tools import SpecMessage

from ovos_padatious.opm import PadatiousPipeline


def session_ctx(session_id, skill_id=None):
    """Build a message context carrying an explicit session (INTENT-4 §11.3)."""
    ctx = {"session": Session(session_id).serialize()}
    if skill_id is not None:
        ctx["skill_id"] = skill_id
    return ctx


def template_msg(skill_id, intent_name, samples, blacklist=None, lang="en-US"):
    """Build an ovos.intent.register.template payload (INTENT-4 §6.1)."""
    data = {"skill_id": skill_id, "intent_name": intent_name,
            "lang": lang, "samples": samples}
    if blacklist is not None:
        data["blacklist"] = blacklist
    return Message(SpecMessage.INTENT_REGISTER_TEMPLATE, data,
                   {"skill_id": skill_id})


def entity_msg(skill_id, entity_name, samples, lang="en-US"):
    """Build an ovos.entity.register payload (INTENT-4 §7.1)."""
    return Message(SpecMessage.ENTITY_REGISTER,
                   {"skill_id": skill_id, "entity_name": entity_name,
                    "lang": lang, "samples": samples},
                   {"skill_id": skill_id})


class TestIntent4Registration(TestCase):
    def setUp(self):
        self.pipeline = PadatiousPipeline(mock.Mock())

    # ---- §6 template registration ------------------------------------ #

    def test_register_template_indexed(self):
        """A template registration maps onto the internal padatious name."""
        msg = template_msg("music.skill", "play_music",
                            ["(play|put on) {query}",
                             "i want to listen to {query}"])
        self.pipeline.handle_register_template(msg)
        # internal name is <skill_id>:<intent_name>
        self.assertIn("music.skill:play_music",
                      self.pipeline.registered_intents)
        self.assertIn("music.skill:play_music",
                      self.pipeline._skill2intent["music.skill"])

    def test_register_template_blacklist_mapped(self):
        """§6 'blacklist' is forwarded as padatious 'blacklisted_words'."""
        msg = template_msg("music.skill", "play_music",
                            ["play {query}"], blacklist=["trailer"])
        with mock.patch.object(self.pipeline, "register_intent") as reg:
            self.pipeline.handle_register_template(msg)
        reg.assert_called_once()
        forwarded = reg.call_args[0][0]
        self.assertEqual(forwarded.data["blacklisted_words"], ["trailer"])
        self.assertEqual(forwarded.data["name"], "music.skill:play_music")

    def test_register_template_empty_samples_rejected(self):
        """§6.3 malformed: empty samples is not indexed."""
        msg = template_msg("music.skill", "bad_intent", [])
        self.pipeline.handle_register_template(msg)
        self.assertNotIn("music.skill:bad_intent",
                         self.pipeline.registered_intents)

    def test_register_template_missing_identity_rejected(self):
        msg = Message(SpecMessage.INTENT_REGISTER_TEMPLATE,
                      {"samples": ["hello"]}, {})
        self.pipeline.handle_register_template(msg)
        self.assertEqual(self.pipeline.registered_intents, [])

    # ---- §7 entity registration -------------------------------------- #

    def test_register_entity_indexed(self):
        msg = entity_msg("music.skill", "engine",
                         ["spotify", "youtube music"])
        self.pipeline.handle_register_entity_spec(msg)
        names = [e["name"] for e in self.pipeline.registered_entities]
        self.assertIn("music.skill:engine", names)

    def test_register_entity_empty_rejected(self):
        msg = entity_msg("music.skill", "engine", [])
        self.pipeline.handle_register_entity_spec(msg)
        self.assertEqual(self.pipeline.registered_entities, [])

    # ---- §8 deregister / enable / disable ---------------------------- #

    def test_deregister_intent(self):
        self.pipeline.handle_register_template(
            template_msg("music.skill", "play_music", ["play {query}"]))
        self.pipeline.handle_deregister_intent_spec(
            Message(SpecMessage.INTENT_DEREGISTER,
                    {"skill_id": "music.skill", "intent_name": "play_music",
                     "lang": "en-US"}, {"skill_id": "music.skill"}))
        self.assertNotIn("music.skill:play_music",
                         self.pipeline.registered_intents)

    def test_skill_deregister(self):
        self.pipeline.handle_register_template(
            template_msg("music.skill", "play_music", ["play {query}"]))
        self.pipeline.handle_register_entity_spec(
            entity_msg("music.skill", "engine", ["spotify"]))
        self.pipeline.handle_deregister_skill_spec(
            Message(SpecMessage.SKILL_DEREGISTER,
                    {"skill_id": "music.skill"}, {"skill_id": "music.skill"}))
        self.assertNotIn("music.skill:play_music",
                         self.pipeline.registered_intents)
        self.assertEqual(self.pipeline.registered_entities, [])

    def test_disable_then_enable(self):
        """Disable (OVOS-INTENT-4 §8.5) is a session-scoped match-time gate:
        it neither removes the registration nor mutates the container."""
        self.pipeline.handle_register_template(
            template_msg("music.skill", "play_music", ["play {query}"]))
        disable = Message(SpecMessage.INTENT_DISABLE,
                          {"skill_id": "music.skill",
                           "intent_name": "play_music", "lang": "en-US"},
                          session_ctx("sat-1", "music.skill"))
        self.pipeline.handle_disable_intent_spec(disable)
        self.assertIn("music.skill:play_music",
                      self.pipeline.registered_intents)
        self.assertIn(("sat-1", "music.skill:play_music"),
                      self.pipeline._disabled_intents)

        enable = Message(SpecMessage.INTENT_ENABLE,
                         {"skill_id": "music.skill",
                          "intent_name": "play_music", "lang": "en-US"},
                         session_ctx("sat-1", "music.skill"))
        self.pipeline.handle_enable_intent_spec(enable)
        self.assertIn("music.skill:play_music",
                      self.pipeline.registered_intents)
        self.assertNotIn(("sat-1", "music.skill:play_music"),
                         self.pipeline._disabled_intents)

    def test_cross_skill_disable_and_enable(self):
        """OVOS-INTENT-4 §3.2: enable/disable are control messages, not
        ownership claims. The payload skill_id names the TARGET intent's
        skill; context.skill_id names the SOURCE issuing the control, and
        the two MAY differ (cross-skill control, e.g. an admin UI or a
        conflict-resolving skill suppressing another skill's intent)."""
        self.pipeline.handle_register_template(
            template_msg("music.skill", "play_music", ["play {query}"]))

        disable = Message(SpecMessage.INTENT_DISABLE,
                          {"skill_id": "music.skill",
                           "intent_name": "play_music", "lang": "en-US"},
                          session_ctx("sat-1", "controller.skill"))
        self.pipeline.handle_disable_intent_spec(disable)
        self.assertIn("music.skill:play_music",
                      self.pipeline.registered_intents)
        self.assertIn(("sat-1", "music.skill:play_music"),
                      self.pipeline._disabled_intents)

        enable = Message(SpecMessage.INTENT_ENABLE,
                         {"skill_id": "music.skill",
                          "intent_name": "play_music", "lang": "en-US"},
                         session_ctx("sat-1", "controller.skill"))
        self.pipeline.handle_enable_intent_spec(enable)
        self.assertNotIn(("sat-1", "music.skill:play_music"),
                         self.pipeline._disabled_intents)

    def test_disable_is_session_scoped_other_sessions_unaffected(self):
        """OVOS-INTENT-4 §8.5: disable affects only the session that issued
        it. Default session and an unrelated satellite must keep matching."""
        pipeline = PadatiousPipeline(mock.Mock(), config={"instant_train": True})
        pipeline.first_train.set()
        pipeline.handle_register_template(
            template_msg("music.skill", "play_music", ["play music"]))
        pipeline.wait_until_trained(timeout=10.0)

        pipeline.handle_disable_intent_spec(Message(
            SpecMessage.INTENT_DISABLE,
            {"skill_id": "music.skill", "intent_name": "play_music", "lang": "en-US"},
            session_ctx("sat-1", "music.skill")))

        msg_sat1 = Message("recognizer_loop:utterance", {}, session_ctx("sat-1"))
        msg_sat2 = Message("recognizer_loop:utterance", {}, session_ctx("sat-2"))
        msg_default = Message("recognizer_loop:utterance", {}, {})

        self.assertIsNone(pipeline.calc_intent(["play music"], "en-US", msg_sat1))
        self.assertIsNotNone(pipeline.calc_intent(["play music"], "en-US", msg_sat2))
        self.assertIsNotNone(pipeline.calc_intent(["play music"], "en-US", msg_default))

        pipeline.handle_enable_intent_spec(Message(
            SpecMessage.INTENT_ENABLE,
            {"skill_id": "music.skill", "intent_name": "play_music", "lang": "en-US"},
            session_ctx("sat-1", "music.skill")))
        self.assertIsNotNone(pipeline.calc_intent(["play music"], "en-US", msg_sat1))
        pipeline.shutdown()

    def _trained_pipeline(self):
        pipeline = PadatiousPipeline(mock.Mock(), config={"instant_train": True})
        self.addCleanup(pipeline.shutdown)
        pipeline.first_train.set()
        pipeline.handle_register_template(
            template_msg("music.skill", "play_music", ["play music"]))
        pipeline.wait_until_trained(timeout=10.0)
        return pipeline

    @staticmethod
    def _toggle_msg(topic, context):
        return Message(topic, {"skill_id": "music.skill",
                               "intent_name": "play_music", "lang": "en-US"},
                       context)

    @staticmethod
    def _matches(pipeline, context):
        msg = Message("recognizer_loop:utterance", {}, context)
        return pipeline.calc_intent(["play music"], "en-US", msg) is not None

    def test_disable_on_default_session_is_device_wide(self):
        """OVOS-INTENT-4 §8.5: every session inherits the default
        registration, so a disable under the default session reaches them."""
        pipeline = self._trained_pipeline()
        pipeline.handle_disable_intent_spec(
            self._toggle_msg(SpecMessage.INTENT_DISABLE, {"skill_id": "music.skill"}))
        self.assertFalse(self._matches(pipeline, {}))
        self.assertFalse(self._matches(pipeline, session_ctx("sat-1")))

        pipeline.handle_enable_intent_spec(
            self._toggle_msg(SpecMessage.INTENT_ENABLE, {"skill_id": "music.skill"}))
        self.assertTrue(self._matches(pipeline, {}))
        self.assertTrue(self._matches(pipeline, session_ctx("sat-1")))

    def test_enable_on_named_session_keeps_the_default_disable(self):
        """OVOS-INTENT-4 §8.5: enable re-arms what a disable on the same
        session suppressed, not what the default session suppressed."""
        pipeline = self._trained_pipeline()
        pipeline.handle_disable_intent_spec(
            self._toggle_msg(SpecMessage.INTENT_DISABLE, {"skill_id": "music.skill"}))
        pipeline.handle_enable_intent_spec(
            self._toggle_msg(SpecMessage.INTENT_ENABLE,
                             session_ctx("sat-1", "music.skill")))
        self.assertFalse(self._matches(pipeline, session_ctx("sat-1")))

    def test_enable_on_default_session_keeps_the_named_disable(self):
        """OVOS-INTENT-4 §8.5: a disable under a named session ends only with
        an enable under that session."""
        pipeline = self._trained_pipeline()
        pipeline.handle_disable_intent_spec(
            self._toggle_msg(SpecMessage.INTENT_DISABLE,
                             session_ctx("sat-1", "music.skill")))
        pipeline.handle_enable_intent_spec(
            self._toggle_msg(SpecMessage.INTENT_ENABLE, {"skill_id": "music.skill"}))
        self.assertFalse(self._matches(pipeline, session_ctx("sat-1")))
        self.assertTrue(self._matches(pipeline, {}))

    def test_disable_after_deregister_is_a_noop(self):
        """OVOS-INTENT-4 §8.5: a disable of an intent that is not registered
        changes nothing, so a later registration starts enabled."""
        pipeline = self._trained_pipeline()
        context = {"skill_id": "music.skill"}
        pipeline.handle_deregister_intent_spec(
            self._toggle_msg(SpecMessage.INTENT_DEREGISTER, context))
        pipeline.handle_disable_intent_spec(
            self._toggle_msg(SpecMessage.INTENT_DISABLE, context))
        self.assertEqual(pipeline._disabled_intents, set())

    def test_registration_keeps_the_disable(self):
        """OVOS-INTENT-4 §8.1: a replacement preserves the disabled state."""
        pipeline = self._trained_pipeline()
        pipeline.handle_disable_intent_spec(
            self._toggle_msg(SpecMessage.INTENT_DISABLE, {"skill_id": "music.skill"}))
        pipeline.handle_register_template(
            template_msg("music.skill", "play_music", ["play music", "start music"]))
        pipeline.wait_until_trained(timeout=10.0)
        self.assertFalse(self._matches(pipeline, {}))

    def test_deregistration_keeps_the_disable_of_other_intents(self):
        pipeline = self._trained_pipeline()
        context = {"skill_id": "music.skill"}
        pipeline.handle_register_template(
            template_msg("music.skill", "stop_music", ["stop music"]))
        pipeline.handle_disable_intent_spec(
            self._toggle_msg(SpecMessage.INTENT_DISABLE, context))
        pipeline.handle_deregister_intent_spec(Message(
            SpecMessage.INTENT_DEREGISTER,
            {"skill_id": "music.skill", "intent_name": "stop_music"}, context))
        self.assertFalse(self._matches(pipeline, {}))

    def test_deregistration_during_a_disable_leaves_no_disabled_state(self):
        """Bus handlers run concurrently. A deregistration that starts after
        the disable found the intent must still reset the state (§8.1)."""
        pipeline = self._trained_pipeline()
        context = {"skill_id": "music.skill"}
        threads = []

        class Registered(list):
            def __contains__(self, name):
                found = super().__contains__(name)
                if not threads:
                    threads.append(Thread(
                        target=pipeline.handle_deregister_intent_spec,
                        args=(Message(SpecMessage.INTENT_DEREGISTER,
                                      {"skill_id": "music.skill",
                                       "intent_name": "play_music"}, context),)))
                    threads[0].start()
                    threads[0].join(0.5)
                return found

        pipeline.registered_intents = Registered(pipeline.registered_intents)
        pipeline.handle_disable_intent_spec(
            self._toggle_msg(SpecMessage.INTENT_DISABLE, context))
        threads[0].join(10)
        self.assertEqual(pipeline.registered_intents, [])
        self.assertEqual(pipeline._disabled_intents, set())

    def test_legacy_detach_intent_resets_the_disable(self):
        """OVOS-INTENT-4 §8.1: a deregistration resets the state. The legacy
        topics deregister too."""
        pipeline = self._trained_pipeline()
        context = {"skill_id": "music.skill"}
        pipeline.handle_disable_intent_spec(
            self._toggle_msg(SpecMessage.INTENT_DISABLE, context))
        pipeline.handle_detach_intent(Message(
            "detach_intent", {"intent_name": "music.skill:play_music"}, context))
        self.assertEqual(pipeline._disabled_intents, set())

    def test_legacy_detach_skill_resets_the_disable(self):
        pipeline = self._trained_pipeline()
        context = {"skill_id": "music.skill"}
        pipeline.handle_disable_intent_spec(
            self._toggle_msg(SpecMessage.INTENT_DISABLE, context))
        pipeline.handle_detach_skill(Message(
            "detach_skill", {"skill_id": "music.skill"}, context))
        self.assertEqual(pipeline._disabled_intents, set())

    def test_disable_accepts_the_legacy_intent_suffix(self):
        """Registration folds ``play_music.intent`` onto ``play_music``, so a
        disable with either name reaches the intent."""
        pipeline = self._trained_pipeline()
        pipeline.handle_disable_intent_spec(Message(
            SpecMessage.INTENT_DISABLE,
            {"skill_id": "music.skill", "intent_name": "play_music.intent"},
            {"skill_id": "music.skill"}))
        self.assertFalse(self._matches(pipeline, {}))

    def test_disable_noop_for_unregistered_and_idempotent(self):
        """Disabling a never-registered name is a no-op (nothing is added
        to the gate); disabling/enabling twice is also a no-op."""
        disable_unknown = Message(SpecMessage.INTENT_DISABLE,
                                  {"skill_id": "music.skill",
                                   "intent_name": "no_such_intent", "lang": "en-US"},
                                  session_ctx("sat-1", "music.skill"))
        self.pipeline.handle_disable_intent_spec(disable_unknown)
        self.assertEqual(self.pipeline._disabled_intents, set())

        self.pipeline.handle_register_template(
            template_msg("music.skill", "play_music", ["play {query}"]))
        disable = Message(SpecMessage.INTENT_DISABLE,
                          {"skill_id": "music.skill",
                           "intent_name": "play_music", "lang": "en-US"},
                          session_ctx("sat-1", "music.skill"))
        self.pipeline.handle_disable_intent_spec(disable)
        self.pipeline.handle_disable_intent_spec(disable)  # twice-disable is a no-op
        self.assertEqual(self.pipeline._disabled_intents,
                         {("sat-1", "music.skill:play_music")})

        enable = Message(SpecMessage.INTENT_ENABLE,
                         {"skill_id": "music.skill",
                          "intent_name": "play_music", "lang": "en-US"},
                         session_ctx("sat-1", "music.skill"))
        self.pipeline.handle_enable_intent_spec(enable)
        self.pipeline.handle_enable_intent_spec(enable)  # twice-enable is a no-op
        self.assertEqual(self.pipeline._disabled_intents, set())

    def test_deregister_after_disable_leaves_no_stale_pair(self):
        """Deregistering a disabled intent must drop its gate entries too,
        so a later enable cannot resurrect a definition that is gone."""
        self.pipeline.handle_register_template(
            template_msg("music.skill", "play_music", ["play {query}"]))
        disable = Message(SpecMessage.INTENT_DISABLE,
                          {"skill_id": "music.skill",
                           "intent_name": "play_music", "lang": "en-US"},
                          session_ctx("sat-1", "music.skill"))
        self.pipeline.handle_disable_intent_spec(disable)
        self.assertIn(("sat-1", "music.skill:play_music"),
                      self.pipeline._disabled_intents)

        self.pipeline.handle_deregister_intent_spec(
            Message(SpecMessage.INTENT_DEREGISTER,
                    {"skill_id": "music.skill", "intent_name": "play_music",
                     "lang": "en-US"}, {"skill_id": "music.skill"}))
        self.assertEqual(self.pipeline._disabled_intents, set())
        self.assertNotIn("music.skill:play_music",
                         self.pipeline.registered_intents)

        enable = Message(SpecMessage.INTENT_ENABLE,
                         {"skill_id": "music.skill",
                          "intent_name": "play_music", "lang": "en-US"},
                         session_ctx("sat-1", "music.skill"))
        self.pipeline.handle_enable_intent_spec(enable)
        self.assertNotIn("music.skill:play_music",
                         self.pipeline.registered_intents)

    # ---- match ------------------------------------------------------- #

    @mock.patch("ovos_padatious.opm.PadatiousPipeline.train")
    def test_template_intent_matches_utterance(self, _mock_train):
        """End-to-end: a template registered via the spec topic matches."""
        pipeline = PadatiousPipeline(
            mock.Mock(), config={"instant_train": True})
        pipeline.first_train.set()
        pipeline.handle_register_template(
            template_msg("hello.skill", "greet",
                         ["hello there", "hi there", "good morning"]))
        # train for real now that an intent exists
        with mock.patch.object(pipeline, "bus"):
            pipeline.containers["en-US"].train()
        match = pipeline.calc_intent("hello there", lang="en-US")
        self.assertIsNotNone(match)
        self.assertEqual(match.name, "hello.skill:greet")
