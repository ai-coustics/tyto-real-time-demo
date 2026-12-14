"""Run one synthetic call. Usage: .venv/bin/python tools/check_staging.py URL [--live]
"""

import argparse
import asyncio
import json
import wave
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
import websockets


def history(client):
    client.get("/").raise_for_status()
    return {c["id"]: c for c in client.get("/api/calls").raise_for_status().json()}


async def caller(ws):
    await ws.send(json.dumps({"type": "settings", "rehearsal": "voices"}))
    # The tracked greeting is 48 kHz mono. Average triples to send 16 kHz PCM16.
    with wave.open(str(Path(__file__).parent / "clips" / "hi.wav")) as clip:
        pcm = np.frombuffer(clip.readframes(clip.getnframes() // 3 * 3), dtype="<i2")
    speech = pcm.reshape(-1, 3).mean(axis=1).astype("<i2").tobytes()
    audio = (bytes(5 * 32000) + speech).ljust(18 * 32000, b"\0")
    clock = asyncio.get_running_loop().time
    start = clock()
    for offset in range(0, len(audio), 640):  # 20 ms
        await ws.send(audio[offset:offset + 640])
        await asyncio.sleep(start + (offset + 640) / 32000 - clock())
    await ws.send('{"type":"hangup"}')


async def call(client, agent):
    req = client.build_request("GET", f"/ws?agent={agent}&tyto_acts=true")
    url = req.url.copy_with(scheme="wss" if req.url.scheme == "https" else "ws")
    headers = {"Cookie": req.headers.get("cookie", "")}
    counts = Counter()
    origin = str(client.base_url).rstrip("/")
    async with websockets.connect(str(url), origin=origin, additional_headers=headers, open_timeout=60) as ws:
        async with asyncio.timeout(60), asyncio.TaskGroup() as tasks:
            async for data in ws:
                if isinstance(data, bytes):
                    if any(data):
                        counts["audio"] += len(data)
                    continue
                msg = json.loads(data)
                kind = msg["type"]
                counts[kind] += 1
                if kind == "status" and msg.get("state") == "live":
                    tasks.create_task(caller(ws))
                elif kind == "ended":
                    break
            else:
                raise RuntimeError("Socket closed before the call ended")
    print(f"{agent}: {counts['scores']} scores, {counts['transcript']} transcripts, "
          f"{counts['audio'] / 48000:.1f}s of non-silent 24 kHz audio")
    if not all(counts[k] for k in ("scores", "audio", "transcript")) or not msg.get("call"):
        raise RuntimeError("Missing call data")
    return msg["call"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=90) as client:
        before = history(client)
        call_id = asyncio.run(call(client, "live" if args.live else "cascade"))
        calls = client.get("/api/calls").raise_for_status().json()
        saved = next((c for c in calls if c["id"] == call_id), None)
        if call_id in before or not saved or not saved.get("audio"):
            raise RuntimeError("New call or recording missing from history")
        path = saved["audio"]
        audio = client.get(path).raise_for_status().content
        if len(audio) <= 44 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
            raise RuntimeError("Empty or invalid WAV recording")
    with httpx.Client(base_url=args.url, timeout=90) as other:
        if call_id in history(other) or other.get(path).status_code not in (401, 403, 404):
            raise RuntimeError("Recording is visible to another browser")
    print("Verified recording playback data and browser isolation")


if __name__ == "__main__":
    main()
