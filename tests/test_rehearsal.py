"""The presenter's effects change only the samples, never the stream clock."""

import numpy as np
import pytest

from tyto_demo.rehearsal import RehearsalInput

pytestmark = pytest.mark.anyio
RATE = 16000


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def mic():
    source = RehearsalInput()
    await source.start(RATE)
    return source


async def test_mic_is_unchanged_by_default_and_after_stop(mic):
    audio = np.arange(-32768, 32768, dtype="<i2").tobytes()
    mic.select("unknown")
    assert await mic.filter(audio) == audio and not mic.used
    mic.select("quiet")
    await mic.filter(audio)
    await mic.stop()
    assert await mic.filter(audio) == audio
    assert mic.used == ["quiet"]  # retained for the call summary


async def test_quiet_attenuates_both_polarities(mic):
    mic.select("quiet")
    audio = np.array([-25000, 0, 10000], dtype="<i2").tobytes()
    assert await mic.filter(audio) == np.array([-1000, 0, 400], dtype="<i2").tobytes()


@pytest.mark.parametrize("rate", [16000, 48000])
async def test_dropouts_mute_180_ms_of_every_300_ms(rate):
    mic = RehearsalInput()
    await mic.start(rate)
    mic.select("dropouts")
    ms = np.full(rate // 1000, 1234, dtype="<i2").tobytes()
    assert await mic.filter(ms * 600) == (bytes(len(ms) * 180) + ms * 120) * 2


@pytest.mark.parametrize("mode", ["voices", "crowd", "dropouts", "noise", "reverb"])
async def test_phase_survives_chunk_boundaries_and_repeated_settings(mic, mode):
    audio = np.full(RATE * 21, 1000, dtype="<i2").tobytes()  # crosses the background loop
    mic.select(mode)
    first = await mic.filter(audio[:610])
    mic.select(mode)
    rendered = first + await mic.filter(audio[610:])
    assert len(rendered) == len(audio) and rendered != audio
    mic.select("mic")
    assert await mic.filter(audio) == audio
    mic.select(mode)
    assert await mic.filter(audio) == rendered
    assert mic.used == [mode]


@pytest.mark.parametrize("mode", ["voices", "noise"])
async def test_background_mixes_with_the_mic_and_clips_without_wrapping(mic, mode):
    mic.select(mode)
    peaks = np.tile(np.array([-32768, 32767], dtype="<i2"), RATE)
    mixed = np.frombuffer(await mic.filter(peaks.tobytes()), dtype="<i2")
    assert mixed.min() == -32768 and mixed.max() == 32767
    assert np.all(mixed[::2] < 0) and np.all(mixed[1::2] > 0)
    assert np.any(mixed != peaks)


@pytest.mark.parametrize("rate", [16000, 48000])
async def test_reverb_rings_across_packets_then_fades_and_clears_on_switch(rate):
    mic = RehearsalInput()
    await mic.start(rate)
    mic.select("reverb")
    silence = bytes(2 * rate // 50)
    assert await mic.filter(silence) == silence
    impulse = np.array([12000], dtype="<i2").tobytes()
    assert await mic.filter(impulse) == np.array([7200], dtype="<i2").tobytes()
    frames = [await mic.filter(silence) for _ in range(21)]
    assert any(frames[0]) and any(frames[8]) and frames[-1] == silence
    tail = np.frombuffer(b"".join(frames), dtype="<i2").astype(float)
    assert 0.60 < np.linalg.norm(tail) / 7200 < 0.70
    await mic.filter(impulse)
    mic.select("mic")
    assert await mic.filter(silence) == silence
    mic.select("reverb")
    assert await mic.filter(silence) == silence


async def test_fan_adds_sound_to_silence_and_restarts_at_the_same_point(mic):
    silence = bytes(RATE * 2)
    mic.select("noise")
    first = await mic.filter(silence)
    assert any(first) and await mic.filter(silence) != first
    mic.select("mic")
    assert await mic.filter(silence) == silence
    mic.select("noise")
    assert await mic.filter(silence) == first


async def test_calls_share_neither_selection_nor_position_nor_history(mic):
    other = RehearsalInput()
    await other.start(RATE)
    silence = bytes(2 * RATE)
    mic.select("crowd")
    first = await mic.filter(silence)
    assert first != silence
    assert await other.filter(silence) == silence and not other.used
    other.select("crowd")
    assert await other.filter(silence) == first
    mic.select("voices")
    assert await mic.filter(silence) != first
    assert other.mode == "crowd" and other.used == ["crowd"]


async def test_selection_can_precede_transport_startup():
    mic = RehearsalInput()
    mic.select("voices")
    await mic.start(RATE)
    silence = bytes(RATE * 2)
    assert await mic.filter(silence) != silence
