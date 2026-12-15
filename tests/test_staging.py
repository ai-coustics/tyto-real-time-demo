"""The hosted demo accepts browser audio and keeps each browser's history private."""

import json
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from pipecat.frames.frames import InterruptionFrame, OutputAudioRawFrame
from starlette.websockets import WebSocketDisconnect

from bot import LIVE_MODEL, control_catalog, valid_tuning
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


def test_controls_available_before_connecting(page):
    catalog = page.get("/api/controls").json()
    cascade, live = catalog["cascade"], catalog["live"]
    assert set(cascade["controls"]) == set(cascade["defaults"])
    assert cascade["defaults"]["llm"] in dict(cascade["llms"])
    assert cascade["defaults"]["end_from"] in dict(cascade["sources"])
    assert set(live["controls"]) == {"vad_start", "vad_stop", "vad_threshold"}
    assert live["defaults"]["llm"] == LIVE_MODEL
    for agent in ("cascade", "live"):
        assert "WebSocket" in dict(catalog[agent]["stack"])["Framework"]
        assert "Cleaning" not in dict(catalog[agent]["stack"])
        assert catalog[agent]["controls"] == control_catalog(hosted=False)[agent]["controls"]


@pytest.mark.parametrize("agent, expected", [
    ("cascade", {"llm": "gpt-4o-mini", "min_words": 2, "vad_stop": 1.5}),
    ("live", {"vad_stop": 1.5}),
])
def test_socket_offer_applies_only_supported_controls(page, monkeypatch, agent, expected):
    async def fake_call(args, recordings):
        await args.websocket.send_json(args.body)
        await args.websocket.close()

    monkeypatch.setattr(staging, "bot", fake_call)
    url = f"wss://example.modal.run/ws?agent={agent}&min_words=2&llm=gpt-4o-mini&vad_stop=9&other=1&clean=true"
    with page.websocket_connect(url, headers={"origin": ORIGIN}) as socket:
        assert socket.receive_json() == {"agent": agent, "tyto_acts": True, "tuning": expected}


def test_invalid_tuning_is_ignored_without_losing_valid_edits():
    assert valid_tuning(None, live=False) == {}
    values = {
        "llm": ["test"], "barge_from": "unknown", "speed": "NaN", "quiet_cap": float("inf"),
        "clean": True, "eot_threshold": False, "min_words": {}, "end_from": "ms",
        "eot_timeout_ms": 1999.5, "vad_start": -1,
    }
    assert valid_tuning(values, live=False) == {"end_from": "ms", "eot_timeout_ms": 1999, "vad_start": 0.05}
    assert valid_tuning(values, live=True) == {"vad_start": 0.05}


def test_untrusted_origin_or_no_session_cannot_start_calls(page):
    for origin in ("https://other.example", ORIGIN):
        with pytest.raises(WebSocketDisconnect):
            with page.websocket_connect("wss://example.modal.run/ws", headers={"origin": origin}):
                pytest.fail("Unexpected WebSocket connection")
        page.cookies.clear()
