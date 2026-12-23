"""A slot blacklist line excludes its value in the form the engine binds.

OVOS-INTENT-2 §4.3: a value that occurs in the exclusion set must not fill the
slot, and a word is a maximal run of letters, marks and digits. Padatious
matches normalized text, so the line and the bound value are compared in the
same normalized form, for each of the ``cast_to_ascii`` and ``stem`` options.
"""
import tempfile

import pytest
from ovos_bus_client.message import Message
from ovos_utils.fakebus import FakeBus

from ovos_padatious.opm import PadatiousPipeline


def bound_word(line, utterance, template="spell {word}", **config):
    """The value of {word} after ``utterance``, with ``line`` in word.blacklist."""
    config = {"instant_train": True, "intent_cache": tempfile.mkdtemp(), **config}
    pipeline = PadatiousPipeline(FakeBus(), config)
    lang = pipeline.lang
    try:
        pipeline.bus.emit(Message("ovos.intent.register.template", {
            "skill_id": "test.skill", "intent_name": "spell", "lang": lang,
            "samples": [template], "slot_blacklist": {"word": [line]}}))
        match = pipeline.match_high([utterance], lang, Message(""))
        assert match is not None
        return match.match_data.get("word")
    finally:
        pipeline.shutdown()


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="ovos-padatious-pipeline-plugin#220")
@pytest.mark.parametrize("line, utterance, config", [
    ("Ten...", "spell ten", {}),
    ("tę, która", "spell tę która", {}),
    ("-ines", "spell ines", {}),
    ("això", "spell això", {"cast_to_ascii": True}),
    ("celle-là", "spell celle-là", {"cast_to_ascii": True}),
    ("others", "spell others", {"stem": True}),
])
def test_a_blacklisted_value_does_not_fill_the_slot(line, utterance, config):
    assert bound_word(line, utterance, **config) is None


@pytest.mark.parametrize("line, utterance, config, value", [
    ("ten", "spell ten dom", {}, "ten dom"),
    ("ten", "spell tent", {}, "tent"),
    ("où", "spell ou", {}, "ou"),
    ("això", "spell aixopluc", {"cast_to_ascii": True}, "aixopluc"),
])
def test_another_value_fills_the_slot(line, utterance, config, value):
    assert bound_word(line, utterance, **config) == value


def test_a_line_as_written_excludes_a_value_the_stemmer_left_whole():
    # the stemmer reads "others-ra" as one word, and the engine binds "others"
    assert bound_word("others", "set others-ra", "set {word}-ra", stem=True) is None
