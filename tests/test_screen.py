"""How much of a scored window the agent talked through (the echo guard's input)."""

import time

from tyto_demo.screen import AgentLine


def test_speaking_share_counts_finished_and_ongoing_speech_inside_the_window():
    line = AgentLine(lambda message: None)
    now = time.monotonic()
    assert line.speaking_share(5.0) == 0.0
    line._spoke.append((now - 20.0, now - 10.0))  # before the window: not counted
    line._spoke.append((now - 4.0, now - 3.0))
    line._since = now - 1.5  # still talking
    assert 0.45 < line.speaking_share(5.0) < 0.55
    line._since = now - 30.0  # talking for the whole window
    assert line.speaking_share(5.0) == 1.0
