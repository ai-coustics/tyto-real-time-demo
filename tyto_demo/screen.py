"""The agent's line on screen, in step with what the caller hears.

Sits right after ``transport.output()``. The TTS service announces each sentence
before its audio, but Deepgram Aura has no word timings and its frames run ahead
of playback, so this processor releases the announced words at speaking pace
while the agent is talking. When the agent finishes, whatever is left is shown;
when it is cut off, whatever is left is dropped, so the words on screen are
about the words that were heard.

A speech-to-speech model (``timed=True``) needs none of that: its transcript
arrives in fragments in step with its audio, so each one is shown as it comes
and the line ends when the model's turn does.

Sends the ``transcript`` messages for the agent: ``final: false`` is a delta to
append, ``final: true`` is the whole line. Also sends ``floor`` messages when the
agent becomes audible and when it goes quiet, for the turn-taking strip.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Callable

from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    MetricsFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

SECONDS_PER_CHAR = 0.065  # measured on Aura-2: about 15 characters a second


class AgentLine(FrameProcessor):
    def __init__(self, send: Callable[[dict], None], *, timed: bool = False, **kwargs):
        super().__init__(**kwargs)
        self._send = send
        self._timed = timed
        self._shown = ""  # the line on screen
        self._pending: list[str] = []  # announced words not shown yet
        self._speaking = False
        self._pacer: asyncio.Task | None = None
        self.pace = SECONDS_PER_CHAR  # slower when the agent is told to speak slower
        # When the agent was audible, for speaking_share().
        self._spoke: deque[tuple[float, float]] = deque(maxlen=64)
        self._since: float | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if self._timed and isinstance(frame, TTSTextFrame):
            text = frame.text if self._shown else frame.text.lstrip()
            if text:
                self._shown += text
                self._send({"type": "transcript", "who": "agent", "text": text, "final": False})
        elif self._timed and isinstance(frame, TTSStoppedFrame):
            await self.close()
        elif isinstance(frame, AggregatedTextFrame) and not isinstance(frame, TTSTextFrame):
            if frame.will_be_spoken:
                self._pending += frame.text.split()
                self._start_pacer()
        elif isinstance(frame, BotStartedSpeakingFrame):
            if not self._speaking:
                self._send({"type": "floor", "who": "agent", "ev": "start"})
            self._speaking = True
            self._since = self._since or time.monotonic()
            self._start_pacer()
        elif isinstance(frame, InterruptionFrame):
            self._quiet()
            await self.close()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._quiet()
            if not self._timed:
                await self._stop_pacer()
                self._show(self._pending)  # it finished, so all of it was said
                await self.close()
        await self.push_frame(frame, direction)

    def _quiet(self):
        # A cut-off reply may never get a separate BotStoppedSpeakingFrame.
        if self._since is not None:
            self._spoke.append((self._since, time.monotonic()))
            self._since = None
        if self._speaking:
            self._send({"type": "floor", "who": "agent", "ev": "stop"})
        self._speaking = False

    @property
    def speaking(self) -> bool:
        return self._speaking

    def was_speaking(self, ago: float) -> bool:
        """Whether the agent was audible ``ago`` seconds back."""
        then = time.monotonic() - ago
        if self._since is not None and self._since <= then:
            return True
        return any(a <= then <= b for a, b in self._spoke)

    def speaking_share(self, seconds: float) -> float:
        """How much of the last ``seconds`` the agent was audible, 0 to 1."""
        now = time.monotonic()
        start = now - seconds
        total = sum(max(0.0, min(b, now) - max(a, start)) for a, b in self._spoke)
        if self._since is not None:
            total += now - max(self._since, start)
        return min(1.0, total / seconds)

    async def close(self):
        """End the line where it is. Words not spoken yet are dropped."""
        await self._stop_pacer()
        self._pending = []
        if self._shown:
            self._send({"type": "transcript", "who": "agent", "text": self._shown, "final": True})
            self._shown = ""

    async def cleanup(self):
        await self._stop_pacer()
        await super().cleanup()

    def _show(self, words: list[str]):
        if not words:
            return
        text = (" " if self._shown else "") + " ".join(words)
        self._shown += text
        self._send({"type": "transcript", "who": "agent", "text": text, "final": False})
        del words[:]

    def _start_pacer(self):
        # Words wait until the agent is audible, so the screen never leads the voice.
        if self._speaking and self._pending and (self._pacer is None or self._pacer.done()):
            self._pacer = self.create_task(self._pace(), "agent_line_pacer")

    async def _pace(self):
        while self._pending:
            word = self._pending.pop(0)
            self._show([word])
            await asyncio.sleep(self.pace * (len(word) + 1))

    async def _stop_pacer(self):
        if self._pacer is not None:
            pacer, self._pacer = self._pacer, None
            if not pacer.done():
                await self.cancel_task(pacer)


class ServiceTimes(BaseObserver):
    """Time to first byte of the named services, sent to the page as ``ttfb`` messages.

    ``names`` maps a processor's name to the short name the page knows ("llm", "tts").
    Needs ``PipelineParams(enable_metrics=True)``.
    """

    def __init__(self, send: Callable[[dict], None], names: dict[str, str], **kwargs):
        super().__init__(**kwargs)
        self._send = send
        self._names = names

    async def on_push_frame(self, data: FramePushed):
        if not isinstance(data.frame, MetricsFrame) or not data.first_push:
            return
        for item in data.frame.data:
            service = self._names.get(item.processor)
            if service and isinstance(item, TTFBMetricsData) and item.value > 0:
                self._send({"type": "ttfb", "svc": service, "s": round(item.value, 3)})
