"""Concurrent saves on one padaos pattern cache file keep every line (#199).

A save reads the file, adds its container's lines and replaces the file. A
save of another process or thread between the read and the replace must not be
overwritten.
"""
import multiprocessing
import os
import tempfile
import threading
import unittest
from unittest.mock import patch

from ovos_padatious import padaos

WRITERS = 4
ROUNDS = 20


def _lines(writer):
    return [f"writer {writer} says line {n} about {{thing}}" for n in range(ROUNDS)]


def _save_each_line(path, writer, start):
    """Compile and save the lines of ``writer`` one at a time, each from a
    new container, as separate plugins on one cache folder do."""
    start.wait(timeout=60)  # a writer that never starts fails the others, not hangs them
    for n, line in enumerate(_lines(writer)):
        container = padaos.IntentContainer(pattern_cache=path)
        container.add_intent(f"writer{writer}:line{n}", [line])
        container.compile()


class TestConcurrentPatternCacheSaves(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "padaos-patterns.json")

    def assert_no_line_lost(self):
        expected = {line for writer in range(WRITERS) for line in _lines(writer)}
        self.assertEqual(expected - set(padaos._PatternCache(self.path)._load()), set())

    def save_from_threads(self):
        start = threading.Barrier(WRITERS)
        writers = [threading.Thread(target=_save_each_line, args=(self.path, n, start))
                   for n in range(WRITERS)]
        for w in writers:
            w.start()
        for w in writers:
            w.join()

    def test_processes_keep_each_others_lines(self):
        ctx = multiprocessing.get_context("spawn")
        start = ctx.Barrier(WRITERS)
        writers = [ctx.Process(target=_save_each_line, args=(self.path, n, start))
                   for n in range(WRITERS)]
        for w in writers:
            w.start()
        for w in writers:
            w.join()
        # not an assert: a crashed writer is not the lost-line defect
        if any(w.exitcode for w in writers):
            raise RuntimeError(f"writer exit codes: {[w.exitcode for w in writers]}")
        self.assert_no_line_lost()

    def test_threads_keep_each_others_lines(self):
        self.save_from_threads()
        self.assert_no_line_lost()

    def test_threads_keep_each_others_lines_without_flock(self):
        with patch.object(padaos, "fcntl", None):  # Windows
            self.save_from_threads()
        self.assert_no_line_lost()

    @unittest.skipIf(padaos.fcntl is None, "no flock on this system")
    def test_a_lock_that_is_held_does_not_stop_the_compile(self):
        container = padaos.IntentContainer(pattern_cache=self.path)
        container.add_intent("play", ["start {query}"])
        with open(f"{self.path}.lock", "a") as holder:
            padaos.fcntl.flock(holder, padaos.fcntl.LOCK_EX)
            compiling = threading.Thread(target=container.compile, daemon=True)
            compiling.start()
            compiling.join(timeout=30)
            stuck = compiling.is_alive()
        compiling.join()
        self.assertFalse(stuck)
        self.assertIn("start {query}", padaos._PatternCache(self.path)._load())

    def test_a_cache_that_cannot_be_locked_is_still_saved(self):
        os.mkdir(f"{self.path}.lock")  # opening it for writing raises OSError
        container = padaos.IntentContainer(pattern_cache=self.path)
        container.add_intent("play", ["start {query}"])
        container.compile()
        self.assertIn("start {query}", padaos._PatternCache(self.path)._load())
