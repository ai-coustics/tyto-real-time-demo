"""What the agent is allowed to see of a turn spoken on bad audio."""

from tyto_demo.brain import Decision
from tyto_demo.trust import rewrite

SAID = "four seven two nine"


def test_a_trusted_turn_is_passed_on_as_heard():
    assert rewrite(SAID, None) == SAID


def test_a_turn_to_repeat_reaches_the_agent_without_its_words():
    text = rewrite(SAID, Decision("repeat", "", ""))
    assert SAID not in text and "say it again" in text


def test_a_turn_to_confirm_keeps_its_words_and_orders_a_read_back():
    text = rewrite(SAID, Decision("confirm", "", ""))
    assert text.startswith(SAID) and "Read back" in text
