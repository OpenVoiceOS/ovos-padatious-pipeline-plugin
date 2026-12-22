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

import pytest

from ovos_padatious import padaos

WRITERS = 4
ROUNDS = 20


def _lines(writer):
    return [f"writer {writer} says line {n} about {{thing}}" for n in range(ROUNDS)]


def _save_each_line(path, writer, start):
    """Compile and save the lines of ``writer`` one at a time, each from a
    new container, as separate plugins on one cache folder do."""
    start.wait()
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

    @pytest.mark.xfail(strict=True, raises=AssertionError,
                       reason="ovos-padatious-pipeline-plugin#199")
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

    @pytest.mark.xfail(strict=True, raises=AssertionError,
                       reason="ovos-padatious-pipeline-plugin#199")
    def test_threads_keep_each_others_lines(self):
        start = threading.Barrier(WRITERS)
        writers = [threading.Thread(target=_save_each_line, args=(self.path, n, start))
                   for n in range(WRITERS)]
        for w in writers:
            w.start()
        for w in writers:
            w.join()
        self.assert_no_line_lost()
