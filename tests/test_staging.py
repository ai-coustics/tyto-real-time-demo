"""The hosted demo accepts browser audio and keeps each browser's history private."""

import json
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from pipecat.frames.frames import InterruptionFrame, OutputAudioRawFrame
from starlette.websockets import WebSocketDisconnect

from deploy import staging
from tyto_demo import history
from tyto_demo.socket_audio import BrowserAudio

ORIGIN = "https://example.modal.run"


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_audio_and_controls():
    receive = AsyncMock()
    codec = BrowserAudio(receive)
    pcm = b"\x00\x01" * 320
    frame = await codec.deserialize(pcm)
    assert (frame.audio, frame.sample_rate, frame.num_channels) == (pcm, 16000, 1)
    assert await codec.deserialize(pcm[:-1]) is None
    assert await codec.deserialize("bad") is None
    assert await codec.deserialize("[]") is None
    receive.assert_not_called()
    await codec.deserialize('{"type":"hangup"}')
    receive.assert_awaited_once_with({"type": "hangup"})
    assert await codec.serialize(OutputAudioRawFrame(pcm, 24000, 1)) == pcm
    assert json.loads(await codec.serialize(InterruptionFrame())) == {"type": "clear"}


@pytest.fixture
def page(monkeypatch):
    monkeypatch.setenv("STAGING_ORIGIN", ORIGIN)
    with TestClient(staging.app, base_url=ORIGIN) as client:
        response = client.get("/")
        assert 'data-transport="websocket"' in response.text
        assert "httponly" in response.headers["set-cookie"].lower()
        yield client


@pytest.mark.parametrize("origin", [ORIGIN, "https://example.us-east.modal.run"])
def test_call_history_and_audio_are_browser_scoped(page, monkeypatch, origin):
    call_id = "20261214-120000"

    async def fake_call(args, recordings):
        assert args.body == {"agent": "live", "tyto_acts": False}
        history.save_audio(call_id, bytes(320), 16000, 1, directory=recordings)
        history.save_call(call_id, times=[8], risks=[0.2], summary={}, duration=8, directory=recordings)
        await args.websocket.send_json({"type": "ended", "call": call_id})
        await args.websocket.close()

    monkeypatch.setattr(staging, "bot", fake_call)
    with page.websocket_connect(f"{ORIGIN.replace('https:', 'wss:')}/ws?agent=live&tyto_acts=false",
                                headers={"origin": origin}) as socket:
        assert socket.receive_json()["call"] == call_id
    entry, = page.get("/api/calls").json()
    assert entry["id"] == call_id
    assert page.get(entry["audio"]).content.startswith(b"RIFF")
    page.cookies.clear()
    page.get("/")
    assert page.get("/api/calls").json() == []
    assert page.get(entry["audio"]).status_code == 404


def test_untrusted_origin_or_no_session_cannot_start_calls(page):
    for origin in ("https://other.example", ORIGIN):
        with pytest.raises(WebSocketDisconnect):
            with page.websocket_connect("wss://example.modal.run/ws", headers={"origin": origin}):
                pytest.fail("Unexpected WebSocket connection")
        page.cookies.clear()
