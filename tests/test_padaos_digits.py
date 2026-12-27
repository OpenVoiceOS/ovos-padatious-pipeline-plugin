"""A name with a digit in it, "DR1" or "P1", is one word when it is written
and often two when it is heard."""
import pytest

from ovos_padatious.padaos import IntentContainer


def matches(line, utterance):
    container = IntentContainer()
    container.add_intent("test", [line])
    container.compile()
    return bool(list(container.calc_intents(utterance)))


@pytest.mark.parametrize("line, utterance", [
    ("show dr1", "show dr1"), ("show dr1", "show dr 1"), ("show dr 1", "show dr 1"),
    ("what is on p1 tonight", "what is on p1 tonight"),
    ("volume 11", "volume 11"), ("play 90s music", "play 90s music"),
    ("set it to 1.5", "set it to 1.5"), ("room {name}1", "room x1"), ("channel #", "channel 7"),
])
def test_digit_after_a_letter(line, utterance):
    assert matches(line, utterance)


@pytest.mark.parametrize("line, utterance", [
    ("show dr1", "show dr"), ("show dr1", "showdr1"),
    ("volume 11", "volume 1 1"), ("set it to 5", "set it to5"),
])
def test_other_spaces_still_matter(line, utterance):
    assert not matches(line, utterance)
