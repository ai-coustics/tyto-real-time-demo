"""Score wav files with Tyto 1.2 the way the bot does: latest 5 s, every second, from 5 s.

usage: [V=-v] .venv/bin/python tools/score.py a.wav b.wav@0.5   (@gain is optional)
"""
import os, sys, wave, asyncio
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
from dotenv import load_dotenv
load_dotenv(ROOT / ".env.local")
from aic_sdk import ProcessorConfig, analyzer_pair
from pipecat.audio.filters.aic_filter import AICModelManager

def load(path, gain=1.0):
    with wave.open(str(path)) as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        x = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768
    if ch > 1: x = x.reshape(-1, ch)[:, 0]
    if sr != 16000:
        t = np.arange(int(len(x) * 16000 / sr)) * sr / 16000
        x = np.interp(t, np.arange(len(x)), x).astype(np.float32)
    return x * gain

async def main():
    model, _ = await AICModelManager.acquire(model_id="tyto-1.2-l-16khz", model_download_dir=Path.home() / ".cache/pipecat/aic-models")
    for arg in sys.argv[1:]:
        path, _, gain = arg.partition("@")
        x = load(path, float(gain or 1))
        collector, analyzer = analyzer_pair(model, os.environ["AIC_SDK_LICENSE"].strip())
        block = model.get_optimal_block_size(16000)
        collector.initialize(ProcessorConfig(16000, block))
        rows, nxt = [], 5.0
        for i in range(0, len(x) - block, block):
            collector.buffer(x[i:i + block])
            if (i + block) / 16000 >= nxt:
                r = analyzer.analyze_buffered(); nxt += 1.0
                rows.append([r.risk_score, r.noise, r.interfering_speech, r.packet_loss, r.codec_degradation, r.speaker_reverb, r.speaker_loudness])
        if not rows:
            print(f"{Path(path).name}: shorter than 5 s, no score"); continue
        a = np.array(rows)
        print(f"\n{Path(path).name} gain={gain or 1}  ({len(a)} scores)")
        print("        risk  noise voices loss  codec reverb loud")
        for name, f in (("median", np.median), ("p10", lambda v, axis: np.percentile(v, 10, axis=axis)), ("p90", lambda v, axis: np.percentile(v, 90, axis=axis)), ("max", np.max)):
            print(f"{name:>6} " + " ".join(f"{v:5.2f}" for v in f(a, axis=0)))
        if "-v" in os.environ.get("V", ""):
            for i, r in enumerate(a): print(f"  {i+5:>3}s " + " ".join(f"{v:5.2f}" for v in r))

asyncio.run(main())
