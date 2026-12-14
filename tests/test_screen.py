"""How much of a scored window the agent talked through (the echo guard's input)."""

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame, InterruptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from tyto_demo import screen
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


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_interruption_ends_speech_even_without_a_stop_frame(monkeypatch):
    events = []
    line = AgentLine(events.append)
    now = 10.0
    monkeypatch.setattr(screen, "time", SimpleNamespace(monotonic=lambda: now))
    # Feed the actual frame handlers without starting Pipecat's background tasks.
    monkeypatch.setattr(FrameProcessor, "process_frame", AsyncMock())
    monkeypatch.setattr(line, "push_frame", AsyncMock())
    await line.process_frame(BotStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    now = 11.0
    await line.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

    now = 14.0
    assert not line.speaking and not line.was_speaking(1.0)
    assert line.was_speaking(3.5)
    assert line.speaking_share(5.0) == 0.2
    # A late stop must neither extend the interval nor announce another stop.
    await line.process_frame(BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    assert line.speaking_share(5.0) == 0.2
    assert [e["ev"] for e in events] == ["start", "stop"]
