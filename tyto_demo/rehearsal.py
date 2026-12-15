"""Optional live demo effects, applied once to the incoming mono PCM.

The recorder, Tyto, VADs and voice pipeline all receive the same signal. The
policy never sees the selection. Normal calls pass through byte for byte.
"""

from __future__ import annotations

import wave
from functools import lru_cache
from pathlib import Path

import numpy as np
from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.frames.frames import FilterControlFrame

CLIPS = Path(__file__).resolve().parents[1] / "tools" / "clips"
# Different speeds and orders keep the synthetic background voices out of sync.
RATES = (1, 1.22, 0.82, 0.92, 1.09, 0.74, 1.28, 1.16, 0.78, 0.96, 1.06, 0.88)
MODES = ("mic", "voices", "crowd", "dropouts", "quiet", "noise", "reverb")


@lru_cache(maxsize=2)
def _fan(rate: int) -> np.ndarray:
    """A repeatable rush of air. Smooth the hiss over about 0.2 ms at any sample rate."""
    hiss = np.random.default_rng(3).standard_normal(rate * 5, dtype=np.float32)
    width = max(1, round(rate * 0.0002))
    smooth = np.convolve(hiss, np.ones(width, dtype=np.float32), mode="same")
    return smooth * (0.05 * 32768 / np.sqrt(width))


def _room(rate: int) -> np.ndarray:
    """Impulse response with direct sound, then many fading reflections."""
    impulse = np.random.default_rng(1).standard_normal(round(rate * 0.39))
    impulse *= np.exp(np.linspace(0, -4, len(impulse)))
    impulse[:round(rate * 0.009)] = 0  # first reflection arrives 9 ms later
    # Equal-strength reflections can sound like a second speaker on short phrases.
    direct = 0.60
    impulse *= (direct * 0.65) / np.linalg.norm(impulse)
    impulse[0] = direct
    return impulse


@lru_cache(maxsize=4)
def _background(rate: int, count: int) -> np.ndarray:
    clips = []
    for i in (1, 2, 3):
        with wave.open(str(CLIPS / f"tv{i}.wav")) as w:
            # The three tracked clips are 48 kHz, 16-bit mono.
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
            clips.append(pcm[:len(pcm) // 3 * 3].reshape(-1, 3).mean(axis=1))
    # Make the loop once, keeping the total background level similar at both densities.
    mix = np.zeros(rate * 20, dtype=np.float32)
    for i, speed in enumerate(RATES[:count]):
        source = np.concatenate(clips if i % 2 == 0 else clips[::-1])
        voice = np.interp(np.arange(0, len(source), speed * 16000 / rate), np.arange(len(source)), source)
        mix += np.resize(voice, len(mix))
    mix *= 0.18 / np.sqrt(count)
    return mix


class RehearsalInput(BaseAudioFilter):
    def __init__(self):
        self.mode = "mic"
        self.used: list[str] = []
        self._pos = 0
        self._rate = 0
        self._mix = None
        self._impulse = None
        self._tail = np.empty(0)

    async def start(self, sample_rate: int):
        self._rate = sample_rate
        self._prepare(self.mode)

    async def stop(self):
        self.select("mic")

    async def process_frame(self, frame: FilterControlFrame):
        """Only the presenter's explicit input selection changes this filter."""

    def select(self, mode: str) -> None:
        if mode not in MODES or mode == self.mode:
            return
        if self._rate:
            self._prepare(mode)
        self.mode, self._pos = mode, 0

    def _prepare(self, mode: str) -> None:
        if mode in ("voices", "crowd"):
            self._mix = _background(self._rate, 2 if mode == "voices" else 12)
        else:
            self._mix = _fan(self._rate) if mode == "noise" else None
        self._impulse = _room(self._rate) if mode == "reverb" else None
        self._tail = np.empty(0)

    async def filter(self, audio: bytes) -> bytes:
        if self.mode == "mic" or not audio:
            return audio
        if self.mode not in self.used:
            self.used.append(self.mode)
        samples = np.frombuffer(audio, dtype="<i2").astype(np.float32)
        start = self._pos
        self._pos += len(samples)
        if self._mix is not None:
            samples += self._mix[np.arange(start, self._pos) % len(self._mix)]
        elif self._impulse is not None:
            # Overlap-add keeps reflections ringing across microphone packets.
            wet = np.convolve(samples, self._impulse)
            wet[:len(self._tail)] += self._tail
            self._tail = wet[len(samples):].copy()
            samples = wet[:len(samples)]
        elif self.mode == "dropouts":
            # Lose 180 ms out of every 300 ms without changing the stream clock.
            samples[np.arange(start, self._pos) % (self._rate * 3 // 10) < self._rate * 18 // 100] = 0
        elif self.mode == "quiet":
            samples *= 0.04
        return np.clip(samples, -32768, 32767).astype("<i2").tobytes()
