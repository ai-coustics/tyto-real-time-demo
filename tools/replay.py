"""Replay recorded calls through the policy (TytoBrain), offline.

usage: FIRST=8 .venv/bin/python tools/replay.py [-v] recordings/a.wav recordings/b.wav ...

Per file: seconds, median raw risk, peak smoothed risk, seconds the smoothed risk was
at 0.40 or more, the largest one-second jump, and every decision with its second.
-v prints each second. Raw Tyto scores are cached in recordings/.tyto-raw. Env: FIRST
(first score second, the bot uses 8), ALPHA and RISK (override the smoothing factors).
Agent share comes from the right channel and "caller spoke" from left-channel energy,
so it only approximates a live call (the bot uses VAD Voice Focus and real turns).
In zsh an unquoted variable holding several paths is one argument: use ${=FILES}.
"""
import os, sys, wave, json, asyncio
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
load_dotenv(ROOT / ".env.local")
CACHE = ROOT / "recordings" / ".tyto-raw"; CACHE.mkdir(parents=True, exist_ok=True)
FIRST = float(os.environ.get("FIRST", "5"))

def load(path):
    with wave.open(str(path)) as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        x = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768
    x = x.reshape(-1, ch)
    def rs(v):
        if sr == 16000: return v
        t = np.arange(int(len(v) * 16000 / sr)) * sr / 16000
        return np.interp(t, np.arange(len(v)), v).astype(np.float32)
    return rs(x[:, 0]), rs(x[:, 1] if ch > 1 else np.zeros(len(x), np.float32))

async def raw_scores(path):
    out = CACHE / (Path(path).stem + ".json")
    if out.exists(): return json.loads(out.read_text())
    from aic_sdk import ProcessorConfig, analyzer_pair
    from pipecat.audio.filters.aic_filter import AICModelManager
    model, _ = await AICModelManager.acquire(model_id="tyto-1.2-l-16khz", model_download_dir=Path.home() / ".cache/pipecat/aic-models")
    you, agent = load(path)
    collector, analyzer = analyzer_pair(model, os.environ["AIC_SDK_LICENSE"].strip())
    block = model.get_optimal_block_size(16000)
    collector.initialize(ProcessorConfig(16000, block))
    rows, nxt = [], 5.0
    db = lambda v: 20 * np.log10(np.sqrt(np.mean(v ** 2)) + 1e-9)
    for i in range(0, len(you) - block, block):
        collector.buffer(you[i:i + block])
        t = (i + block) / 16000
        if t >= nxt:
            r = analyzer.analyze_buffered(); nxt += 1.0
            e = i + block
            frames = agent[max(0, e - 80000):e]; frames = frames[: len(frames) // 1600 * 1600].reshape(-1, 1600)
            share = float(np.mean(20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9) > -45)) if len(frames) else 0.0
            last = you[max(0, e - 16000):e].reshape(-1, 1600)
            spoke = bool(np.mean(20 * np.log10(np.sqrt(np.mean(last ** 2, axis=1)) + 1e-9) > -40) > 0.2)
            rows.append(dict(t=round(t), share=round(share, 2), spoke=spoke, s=[r.risk_score, r.noise, r.speaker_reverb, r.speaker_loudness, r.interfering_speech, r.packet_loss, r.codec_degradation]))
    out.write_text(json.dumps(rows)); return rows

async def main():
    from tyto_demo.brain import TytoBrain
    from tyto_demo.decision import Scores
    verbose = "-v" in sys.argv
    import tyto_demo.decision as dec
    if os.environ.get("ALPHA"): dec.SCORE_EMA_ALPHA = float(os.environ["ALPHA"])
    if os.environ.get("RISK"): dec.RISK_EMA_ALPHA = float(os.environ["RISK"])
    for path in [a for a in sys.argv[1:] if a != "-v"]:
        rows = await raw_scores(path)
        now = [0.0]; brain = TytoBrain(clock=lambda: now[0]); out = []; spoke_once = False; sm = []
        for row in rows:
            if row["t"] < FIRST: continue
            now[0] = row["t"]
            keys = ("risk_score", "noise", "speaker_reverb", "speaker_loudness", "interfering_speech", "packet_loss", "codec_degradation")
            if row["spoke"] and not spoke_once: brain.turn_started(); spoke_once = True
            tick = brain.on_scores(Scores(**dict(zip(keys, row["s"]))), agent_share=row["share"], caller_spoke=row["spoke"])
            sm.append(tick.scores.risk_score)
            for d in tick.decisions: out.append(f"{row['t']}:{d.key}{'' if d.on is None else '+' if d.on else '-'}")
            if verbose: print(f"  {row['t']:>3}s share={row['share']:.1f} spoke={int(row['spoke'])} raw={row['s'][0]:.2f} sm={tick.scores.risk_score:.2f} loss={row['s'][5]:.2f} loud={row['s'][3]:.2f} rev={row['s'][2]:.2f} {'SKIP' if tick.skipped else ''} {[d.key for d in tick.decisions] or ''}")
        r = [x["s"][0] for x in rows]
        print(f"{Path(path).stem[-12:]:>12} {len(rows):>3}s med={np.median(r):.2f} peak={max(sm or [0]):.2f} shown={sum(v >= 0.40 for v in sm):>3}s jump={max([b - a for a, b in zip(sm, sm[1:])] or [0]):.2f} | {' '.join(out) or '-'}")
asyncio.run(main())
