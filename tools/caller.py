"""Headless test caller: plays a scripted audio timeline as the mic of a demo call.

usage: .venv/bin/python tools/caller.py <scenario> [-q] [-v] [--live]
           [--settings '{"tyto_acts": false}'] [--tune '{"min_words": 2}'] [--wav out.wav]

The bot has to be running on localhost:7860. Prints every message the bot sends on
the data channel, with the call time. -q hides the scores, --live asks for the
speech-to-speech agent, --wav only writes the scenario's microphone audio to a file.
There is no echo canceller here, so speech over the agent (barge-in) can be tested.
For sustained speech with a rehearsal effect, try talk --settings '{"rehearsal":"dropouts"}'.

Clips: tools/clips (synthetic speech) and the Tyto demo clips of the post-call
analysis repo (TYTO_DEMO_CLIPS, default ~/code/tyto-post-call-analysis/assets/demo).
"""

import asyncio
import fractions
import json
import os
import sys
import time
import wave
from pathlib import Path

import aiohttp
import numpy as np
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamTrack
from av import AudioFrame

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent / "clips"
DEMO = Path(os.environ.get("TYTO_DEMO_CLIPS", Path.home() / "code/tyto-post-call-analysis/assets/demo"))
RATE = 48000


def load(path: Path, gain: float = 1.0) -> np.ndarray:
    with wave.open(str(path)) as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    if sr != RATE:
        n = int(len(x) * RATE / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x * gain


def timeline(items, seconds: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    out = rng.normal(0, 2e-4, int(seconds * RATE)).astype(np.float32)  # a quiet room, never digital zeros
    for start, path, gain in items:
        x = load(path, gain)
        i = int(start * RATE)
        x = x[: max(0, len(out) - i)]
        out[i : i + len(x)] += x
    return np.clip(out, -1, 1)


SCENARIOS = {
    # Continuous speech to test the same rehearsal effects as the browser shortcuts.
    "talk": (27, [(4.0, HERE / "long.wav", 1), (15.0, HERE / "long.wav", 1)]),
    # a clean caller walking through the card update
    "clean": (38, [(1.0, HERE / "hi.wav", 1), (10.0, HERE / "name.wav", 1), (20.0, HERE / "digits.wav", 1)]),
    # short bursts of another voice while the agent answers, quiet room otherwise
    "bursts": (
        40,
        [(1.0, HERE / "hi.wav", 1), (6.3, HERE / "tv1.wav", 0.5), (9.5, HERE / "tv2.wav", 0.5), (12.5, HERE / "tv3.wav", 0.5),
         (17.0, HERE / "name.wav", 1), (21.5, HERE / "tv1.wav", 0.5), (24.5, HERE / "tv3.wav", 0.5), (28.0, HERE / "digits.wav", 1)],
    ),
    # the post-call demo's interfering-speech clip under the whole call
    "voices": (
        46,
        [(0.0, DEMO / "interfering_speech.wav", 1), (19.6, DEMO / "interfering_speech.wav", 1), (39.2, DEMO / "interfering_speech.wav", 1)],
    ),
    # a busy place: other voices under the whole call, the caller on top
    "cafe": (
        50,
        [(0.0, DEMO / "interfering_speech.wav", 0.4), (19.6, DEMO / "interfering_speech.wav", 0.4), (39.2, DEMO / "interfering_speech.wav", 0.4),
         (1.0, HERE / "hi.wav", 1), (16.0, HERE / "name.wav", 1), (30.0, HERE / "digits.wav", 1)],
    ),
    "noise": (40, [(0.0, DEMO / "noise.wav", 1), (1.0, HERE / "hi.wav", 0.6), (14.0, HERE / "name.wav", 0.6), (29.1, DEMO / "noise.wav", 1)]),
    # the whole card update on a clean line: update_card should go through
    "late": (30, [(6.0, HERE / "hi.wav", 1), (16.0, HERE / "name.wav", 1)]),
    "card": (48, [(1.0, HERE / "hi.wav", 1), (10.0, HERE / "name.wav", 1), (19.0, HERE / "digits.wav", 1), (28.0, HERE / "expiry.wav", 1), (38.0, HERE / "yes.wav", 1)]),
    # the same, but the room turns loud before the last detail: update_card should be held
    "cardnoisy": (
        66,
        [(1.0, HERE / "hi.wav", 1), (10.0, HERE / "name.wav", 1), (19.0, HERE / "digits.wav", 1),
         (24.0, DEMO / "noise.wav", 1), (53.0, DEMO / "noise.wav", 1),
         (31.0, HERE / "expiry.wav", 0.8), (42.0, HERE / "yes.wav", 0.8), (53.0, HERE / "yes.wav", 0.8)],
    ),
    # a caller who is barely audible
    "quiet": (40, [(1.0, HERE / "hi.wav", 0.03), (8.0, HERE / "long.wav", 0.03), (22.0, HERE / "long.wav", 0.03)]),
    # a caller far from the microphone
    "reverb": (40, [(0.0, DEMO / "speaker_reverb.wav", 1), (20.0, DEMO / "speaker_reverb.wav", 1)]),
    # a real noisy-room call from recordings/ (gitignored), its raw mic channel replayed
    "room": (48, [(0.0, ROOT / "recordings/20261211-123727.wav", 1)]),
    # the digits arrive while the line drops out, then the line is fine: the card should be held once, then go through
    "cardhold": (
        78,
        [(1.0, HERE / "hi.wav", 1), (10.0, HERE / "name.wav", 1), (16.5, DEMO / "packet_loss.wav", 1), (20.0, HERE / "digits.wav", 1),
         (36.0, HERE / "digits.wav", 1), (47.0, HERE / "expiry.wav", 1), (60.0, HERE / "yes.wav", 1), (70.0, HERE / "yes.wav", 1)],
    ),
    "dropouts": (
        40,
        [(1.0, HERE / "hi.wav", 1), (9.0, DEMO / "packet_loss.wav", 1), (16.0, DEMO / "packet_loss.wav", 1), (23.0, DEMO / "packet_loss.wav", 1),
         (30.0, DEMO / "packet_loss.wav", 1)],
    ),
}


class Mic(MediaStreamTrack):
    kind = "audio"

    def __init__(self, samples: np.ndarray):
        super().__init__()
        self.samples, self.pos, self.t0 = samples, 0, None

    async def recv(self):
        n = RATE // 50
        if self.t0 is None:
            self.t0 = time.monotonic()
        wait = self.t0 + self.pos / RATE - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        chunk = self.samples[self.pos : self.pos + n]
        if len(chunk) < n:
            chunk = np.concatenate([chunk, np.zeros(n - len(chunk), np.float32) + 1e-4])
        frame = AudioFrame.from_ndarray((chunk * 32767).astype("<i2").reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate, frame.pts, frame.time_base = RATE, self.pos, fractions.Fraction(1, RATE)
        self.pos += n
        return frame


async def main():
    name = sys.argv[1]
    settings = json.loads(sys.argv[sys.argv.index("--settings") + 1]) if "--settings" in sys.argv else {}
    seconds, items = SCENARIOS[name]
    if "--wav" in sys.argv:
        out = sys.argv[sys.argv.index("--wav") + 1]
        with wave.open(out, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
            w.writeframes((timeline(items, seconds + 5) * 32767).astype("<i2").tobytes())
        print("wrote", out)
        return
    pc = RTCPeerConnection()
    pc.addTrack(Mic(timeline(items, seconds + 5)))
    dc = pc.createDataChannel("demo")
    t0 = time.monotonic()
    ended = asyncio.Event()
    counts = {}

    @pc.on("track")
    def on_track(track):
        async def drain():
            got = 0
            try:
                while True:
                    await track.recv()
                    got += 1
            except Exception:
                print(f"[agent audio frames received: {got}]")

        asyncio.ensure_future(drain())

    @dc.on("open")
    def on_open():
        if settings:
            dc.send(json.dumps({"type": "settings", **settings}))
        if "--tune" in sys.argv:
            dc.send(json.dumps({"type": "tune", **json.loads(sys.argv[sys.argv.index("--tune") + 1])}))

        async def ping():
            while dc.readyState == "open":
                dc.send("ping: 1")
                await asyncio.sleep(1)

        asyncio.ensure_future(ping())

    @dc.on("message")
    def on_message(raw):
        t = time.monotonic() - t0
        try:
            m = json.loads(raw)
        except ValueError:
            return
        kind = m.get("type")
        counts[kind] = counts.get(kind, 0) + 1
        if kind in ("vadp", "ttfb", "config", "tuning") or (kind == "scores" and "-q" in sys.argv):
            return
        if kind == "scores":
            s = m["scores"]
            print(f"{t:5.1f}  scores risk={s['risk_score']:.2f} noise={s['noise']:.2f} interf={s['interfering_speech']:.2f} "
                  f"pl={s['packet_loss']:.2f} vad={m['vad']} room={'yes' if m['room'] else '-'}")
        elif kind == "transcript":
            if m["final"]:
                print(f"{t:5.1f}  {m['who'].upper():5} {m['text']}")
            elif "-v" in sys.argv:
                print(f"{t:5.1f}      {m['who']} +{m['text']!r} replace={m.get('replace')}")
        else:
            print(f"{t:5.1f}  {json.dumps(m)}")
        if kind == "ended":
            ended.set()

    await pc.setLocalDescription(await pc.createOffer())
    while pc.iceGatheringState != "complete":
        await asyncio.sleep(0.05)
    async with aiohttp.ClientSession() as http:
        async with http.post("http://localhost:7860/api/offer", json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type, "request_data": {"agent": "live" if "--live" in sys.argv else "cascade"}}) as res:
            answer = await res.json()
    await pc.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))
    try:
        await asyncio.wait_for(ended.wait(), timeout=seconds)
    except asyncio.TimeoutError:
        dc.send(json.dumps({"type": "hangup"}))
        try:
            await asyncio.wait_for(ended.wait(), timeout=6)
        except asyncio.TimeoutError:
            print("!! no 'ended' message after hangup")
    print("counts:", counts)
    await pc.close()


asyncio.run(main())
