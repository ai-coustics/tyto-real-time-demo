"""A turn must not be handed to Flux after the call ends."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from pipecat.frames.frames import CancelFrame, EndFrame
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService

from tyto_demo import clean


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize("method, frame", [("cancel", CancelFrame), ("stop", EndFrame)])
async def test_hangup_cancels_pending_turn(monkeypatch, method, frame):
    monkeypatch.setattr(clean, "AICFilter", Mock(return_value=AsyncMock()))
    monkeypatch.setattr(DeepgramFluxSTTService, method, AsyncMock())
    stt = clean.CleanFluxSTT(license_key="test", api_key="test")

    async def cancel_task(task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    monkeypatch.setattr(stt, "cancel_task", cancel_task)
    timer = stt._quiet_timer = asyncio.create_task(stt._end_turn_on_quiet(1.5))
    await asyncio.sleep(0)
    await getattr(stt, method)(frame())
    assert timer.cancelled()
    assert stt._quiet_timer is None
