"""Replay recorded calls through the policy (TytoBrain), offline.

usage: .venv/bin/python tools/replay.py [-v] [--vf] recordings/a.wav recordings/b.wav ...

Per file: seconds, median raw risk, peak smoothed risk, seconds the smoothed risk was
at 0.40 or more, the largest one-second jump, and every decision with its second.
-v prints each second. Raw Tyto scores are cached in recordings/.tyto-raw. Env: FIRST
(first score second, the bot uses 8), ALPHA and RISK (override the smoothing factors).
Agent share comes from the right channel. "Caller spoke" uses left-channel energy
by default or the live Voice Focus detector with --vf. Both approximate a live call
since recordings lack transcript turn boundaries. Only score decisions are replayed.
In zsh an unquoted variable holding several paths is one argument: use ${=FILES}.
"""
import argparse
import os, sys, wave, json, asyncio
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
from tyto_demo.decision import FIRST_SCORE_SECONDS
load_dotenv(ROOT / ".env.local")
CACHE = ROOT / "recordings" / ".tyto-raw"; CACHE.mkdir(parents=True, exist_ok=True)
FIRST = float(os.environ.get("FIRST", FIRST_SCORE_SECONDS))
MODEL_DIR = Path.home() / ".cache/pipecat/aic-models"


def model_source(model_id):
    """Avoid a network manifest refresh when the requested model is installed."""
    prefix = model_id.replace("-", "_").replace(".", "_")
    installed = list(MODEL_DIR.glob(f"{prefix}_*_v*.aicmodel"))
    if len(installed) == 1:
        return {"model_path": installed[0]}
    # Let the SDK select a compatible version if there are several, or fetch it.
    return {"model_id": model_id, "model_download_dir": MODEL_DIR}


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
    model, _ = await AICModelManager.acquire(**model_source("tyto-1.2-l-16khz"))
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

async def voice_focus(path, rows):
    """Match VoiceTap.take('vf') at each score, including speech before the first one."""
    from pipecat.audio.vad.aic_quail_vad import AICQuailVADAnalyzer
    from tyto_demo.voice import MODELS, Gate

    rate = 16000
    mic = (load(path)[0] * 32768).astype("<i2")
    vad = AICQuailVADAnalyzer(license_key=os.environ["AIC_SDK_LICENSE"].strip(), **model_source(MODELS["vf"]))
    try:
        vad.set_sample_rate(rate)
        block = vad.num_frames_required()
        gate = Gate()
        pos = 0
        flags = []
        for row in rows:
            # A voice already active at the previous score counts until it stops.
            heard = gate.on
            end = min(len(mic), int(row["t"] * rate))
            while pos + block <= end:
                probability = vad.voice_confidence(mic[pos:pos + block].tobytes())
                gate.step(probability, block / rate, threshold=0.7, start=0.2, stop=0.3)
                heard = heard or gate.on
                pos += block
            flags.append(heard)
        return flags
    finally:
        await vad.cleanup()


async def main():
    from tyto_demo.brain import TytoBrain
    from tyto_demo.decision import Scores
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", action="store_true", help="print each score")
    parser.add_argument("--vf", action="store_true", help="detect caller speech with VAD Voice Focus")
    parser.add_argument("paths", nargs="+", metavar="recording.wav")
    args = parser.parse_args()
    os.environ.setdefault("LOGURU_LEVEL", "WARNING")
    import tyto_demo.decision as dec
    if os.environ.get("ALPHA"): dec.SCORE_EMA_ALPHA = float(os.environ["ALPHA"])
    if os.environ.get("RISK"): dec.RISK_EMA_ALPHA = float(os.environ["RISK"])
    for path in args.paths:
        rows = await raw_scores(path)
        active = [row for row in rows if row["t"] >= FIRST]
        flags = await voice_focus(path, active) if args.vf else [row["spoke"] for row in active]
        now = [0.0]; brain = TytoBrain(clock=lambda: now[0]); out = []; sm = []
        for row, spoke in zip(active, flags, strict=True):
            now[0] = row["t"]
            keys = ("risk_score", "noise", "speaker_reverb", "speaker_loudness", "interfering_speech", "packet_loss", "codec_degradation")
            tick = brain.on_scores(Scores(**dict(zip(keys, row["s"]))), agent_share=row["share"], caller_spoke=spoke)
            sm.append(tick.scores.risk_score)
            for d in tick.decisions: out.append(f"{row['t']}:{d.key}{'' if d.on is None else '+' if d.on else '-'}")
            if args.v: print(f"  {row['t']:>3}s share={row['share']:.1f} spoke={int(spoke)} raw={row['s'][0]:.2f} sm={tick.scores.risk_score:.2f} loss={row['s'][5]:.2f} loud={row['s'][3]:.2f} rev={row['s'][2]:.2f} {'SKIP' if tick.skipped else ''} {[d.key for d in tick.decisions] or ''}")
        r = [x["s"][0] for x in rows]
        print(f"{Path(path).stem[-12:]:>12} {len(rows):>3}s med={np.median(r):.2f} peak={max(sm or [0]):.2f} shown={sum(v >= 0.40 for v in sm):>3}s jump={max([b - a for a, b in zip(sm, sm[1:])] or [0]):.2f} | {' '.join(out) or '-'}")
if __name__ == "__main__":
    asyncio.run(main())
