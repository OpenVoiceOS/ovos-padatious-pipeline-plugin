"""A closed pipeline must not answer the bus next to its replacement."""
import shutil
import tempfile
import unittest
from unittest import mock

from ovos_bus_client.message import Message
from ovos_utils.fakebus import FakeBus

from ovos_padatious.opm import PadatiousPipeline


class TestShutdownRemovesHandlers(unittest.TestCase):
    def setUp(self):
        self.cache = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.cache, ignore_errors=True)
        self.bus = FakeBus()

    def pipeline(self):
        with mock.patch("ovos_padatious.opm.Configuration", return_value={"lang": "en-US"}):
            return PadatiousPipeline(self.bus, config={"intent_cache": self.cache})

    def listeners(self):
        return {topic: len(self.bus.ee.listeners(topic))
                for topic in self.bus.ee.event_names() if self.bus.ee.listeners(topic)}

    def test_a_train_request_after_a_reload_is_answered_once(self):
        old, new = self.pipeline(), self.pipeline()
        self.addCleanup(new.shutdown)
        self.assertTrue(old.wait_until_trained(timeout=30))
        self.assertTrue(new.wait_until_trained(timeout=30))
        old.shutdown()

        trained = []
        self.bus.on("mycroft.skills.trained", trained.append)
        # a trained pipeline has nothing to compile, so it answers in this call
        self.bus.emit(Message("mycroft.skills.train"))
        self.assertEqual(1, len(trained))

    def test_shutdown_leaves_no_handler_on_the_bus(self):
        before = self.listeners()  # the handlers of the bus itself
        pipeline = self.pipeline()
        self.assertEqual(1, self.listeners().get("mycroft.skills.train"))
        pipeline.shutdown()
        self.assertEqual(before, self.listeners())


if __name__ == "__main__":
    unittest.main()
