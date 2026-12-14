"""Two ai-coustics voice activity detectors on the incoming audio.

``VoiceTap`` sits right after ``transport.input()`` and runs both dedicated VAD
models on every block of microphone audio:

    ms   VAD Multi Speaker: speech from anyone the microphone picks up
    vf   VAD Voice Focus: speech from the main speaker only

Each model gives a speech probability per 15 ms block. A ``Gate`` turns that
into "speaking" and "quiet" with three knobs the developer panel can move
mid-call: ``threshold`` (probability that counts as speech), ``start`` (seconds
of speech before "speaking") and ``stop`` (seconds of quiet before "quiet").

The tap changes nothing by itself. It tells the page (``vad`` on a change,
``vadp`` with the probabilities ten times a second) and pushes a ``VoiceFrame``
down the pipeline. What acts on those frames is chosen elsewhere: the barge-in
strategy (``BargeInStrategy.source``) and the transcriber's end of turn
(``CleanFluxSTT.end_from``). By default neither does, and Flux decides both.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from loguru import logger

from pipecat.audio.vad.aic_quail_vad import AICQuailVADAnalyzer
from pipecat.frames.frames import Frame, InputAudioRawFrame, SystemFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

MODELS = {"ms": "vad-ms-2.1-xxs-16khz", "vf": "vad-vf-2.1-s-16khz"}
NAMES = {"ms": "VAD Multi Speaker", "vf": "VAD Voice Focus"}
LEVEL_EVERY = 0.1  # seconds of audio between two ``vadp`` messages


@dataclass
class VoiceFrame(SystemFrame):
    """One VAD model changed its mind: the caller's line is speaking, or quiet."""

    model: str = "ms"
    on: bool = False


class Gate:
    """Speech probability in, "speaking" or "quiet" out, with a little patience."""

    def __init__(self):
        self.on = False
        self._run = 0.0  # seconds the probability has disagreed with ``on``

    def step(self, probability: float, seconds: float, *, threshold: float, start: float, stop: float) -> bool | None:
        """Take one block. Returns the new state when it changes, else None."""
        voiced = probability >= threshold
        if voiced == self.on:
            self._run = 0.0
            return None
        self._run += seconds
        if self._run < (start if voiced else stop):
            return None
        self.on, self._run = voiced, 0.0
        return voiced


class VoiceTap(FrameProcessor):
    def __init__(self, send: Callable[[dict], None], *, license_key: str, **kwargs):
        super().__init__(**kwargs)
        self._send = send
        self.threshold, self.start, self.stop = 0.7, 0.2, 0.3
        self._vads: dict[str, AICQuailVADAnalyzer] = {}
        self._gates = {model: Gate() for model in MODELS}
        self._peak = dict.fromkeys(MODELS, 0.0)  # highest probability since the last ``vadp``
        self._heard = dict.fromkeys(MODELS, False)  # a voice since the last take()
        self._last_stop = dict.fromkeys(MODELS, -float("inf"))
        self._since_level = 0.0
        self._audio = b""
        self._rate = 0
        self._block = 0  # bytes per block
        for model, model_id in MODELS.items():
            try:
                self._vads[model] = AICQuailVADAnalyzer(license_key=license_key, model_id=model_id)
            except Exception as e:  # the call goes on without this detector
                logger.error(f"{self}: {NAMES[model]} is off for this call: {e}")

    def take(self, model: str) -> bool:
        """Whether this VAD heard a voice since the last call."""
        heard, self._heard[model] = self._heard[model], self._gates[model].on
        return heard

    def background_only(self) -> bool:
        """Allow a short delay between speech and a Flux interruption proposal."""
        if not all(model in self._vads for model in MODELS):
            return False
        now = time.monotonic()
        active = {k: gate.on or now - self._last_stop[k] < 0.6 for k, gate in self._gates.items()}
        return active["ms"] and not active["vf"]

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame) and self._vads:
            await self._hear(frame)
        await self.push_frame(frame, direction)

    async def _hear(self, frame: InputAudioRawFrame) -> None:
        if frame.sample_rate != self._rate:
            self._rate = frame.sample_rate
            for vad in self._vads.values():
                vad.set_sample_rate(self._rate)
            self._block = next(iter(self._vads.values())).num_frames_required() * 2  # int16
            self._audio = b""
        self._audio += frame.audio
        seconds = self._block / 2 / self._rate
        while len(self._audio) >= self._block:
            block, self._audio = self._audio[: self._block], self._audio[self._block :]
            for model, vad in self._vads.items():
                probability = vad.voice_confidence(block)  # about 0.04 ms a block
                self._peak[model] = max(self._peak[model], probability)
                change = self._gates[model].step(
                    probability, seconds, threshold=self.threshold, start=self.start, stop=self.stop
                )
                if change:
                    self._heard[model] = True
                elif change is False:
                    self._last_stop[model] = time.monotonic()
                if change is not None:
                    self._send({"type": "vad", "model": model, "on": change})
                    await self.push_frame(VoiceFrame(model=model, on=change))
            self._since_level += seconds
            if self._since_level >= LEVEL_EVERY:
                self._send({"type": "vadp", **{m: round(p, 2) for m, p in self._peak.items() if m in self._vads}})
                self._peak = dict.fromkeys(MODELS, 0.0)
                self._since_level = 0.0
