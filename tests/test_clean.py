"""Unfiltered microphone audio and turn timing on both voice paths."""

import asyncio
import base64
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import CancelFrame, EndFrame, InputAudioRawFrame
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService

from tyto_demo.clean import DemoFluxSTT
from tyto_demo.live import STAMP_LAG, DemoLiveLLM

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def test_flux_forwards_original_pcm(monkeypatch):
    stt = DemoFluxSTT(api_key="test")
    stt._sample_rate = 16000
    monkeypatch.setattr(stt, "_transport_is_active", lambda: True)
    send = AsyncMock()
    monkeypatch.setattr(stt, "_transport_send_audio", send)
    audio = b"\x01\x02\x03\x04" * 160
    assert [result async for result in stt.run_stt(audio)] == [None]
    send.assert_awaited_once_with(audio)


async def test_live_forwards_original_pcm_and_only_times_session_audio(monkeypatch):
    llm = DemoLiveLLM(api_key="test", tools_instruction="test")
    send = AsyncMock()
    monkeypatch.setattr(llm, "send_client_event", send)
    # At the provider's sample rate, the wire payload is directly comparable.
    frame = InputAudioRawFrame(audio=b"\x01\x02\x03\x04" * 240, sample_rate=24000, num_channels=1)
    await llm._send_user_audio(frame)
    send.assert_not_awaited()
    assert llm._heard_ms == 0
    llm._session_started = True
    await llm._send_user_audio(frame)
    send.assert_awaited_once()
    assert base64.b64decode(send.await_args.args[0].audio) == frame.audio
    assert llm._ago(0) == STAMP_LAG + 0.02


@pytest.mark.parametrize("method, frame", [("cancel", CancelFrame), ("stop", EndFrame)])
async def test_hangup_cancels_pending_turn(monkeypatch, method, frame):
    monkeypatch.setattr(DeepgramFluxSTTService, method, AsyncMock())
    stt = DemoFluxSTT(api_key="test")

    async def cancel_task(task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    monkeypatch.setattr(stt, "cancel_task", cancel_task)
    timer = stt._quiet_timer = asyncio.create_task(stt._end_turn_on_quiet(1.5))
    await asyncio.sleep(0)
    await getattr(stt, method)(frame())
    assert timer.cancelled()
    assert stt._quiet_timer is None


async def test_changing_turn_source_discards_the_previous_detectors_pause():
    stt = DemoFluxSTT(api_key="test")
    stt._quiet = True
    timer = stt._quiet_timer = asyncio.create_task(stt._end_turn_on_quiet(1.5))
    await asyncio.sleep(0)
    stt.end_from = "flux"
    assert stt._quiet_timer is timer
    stt.end_from = "ms"
    await asyncio.sleep(0)
    assert timer.cancelled()
    assert stt._quiet_timer is None and not stt._quiet
