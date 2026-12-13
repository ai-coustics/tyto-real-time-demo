"""Does VAD Voice Focus fire on the agent's echo trace? Caller channel through the VAD, against when the agent spoke.

usage: .venv/bin/python tools/vf.py recordings/a.wav ...
"""
import os, sys, wave
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
load_dotenv(ROOT / ".env.local")
from pipecat.audio.vad.aic_quail_vad import AICQuailVADAnalyzer  # noqa
from tyto_demo.voice import MODELS, Gate
for path in sys.argv[1:]:
    with wave.open(path) as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        x = np.frombuffer(w.readframes(n), dtype="<i2").reshape(-1, ch)
    you, agent = x[:, 0], x[:, 1].astype(np.float32) / 32768
    if sr != 16000:
        t = np.arange(int(len(you) * 16000 / sr)) * sr / 16000
        you = np.interp(t, np.arange(len(you)), you).astype("<i2"); agent = np.interp(t, np.arange(len(agent)), agent)
    vad = AICQuailVADAnalyzer(license_key=os.environ["AIC_SDK_LICENSE"].strip(), model_id=MODELS["vf"]); vad.set_sample_rate(16000)
    block = vad.num_frames_required(); gate = Gate(); on = False; secs = len(you) // 16000
    voiced = np.zeros(secs + 1); talk = np.zeros(secs + 1)
    for i in range(0, len(you) - block, block):
        p = vad.voice_confidence(you[i:i + block].tobytes())
        c = gate.step(p, block / 16000, threshold=0.7, start=0.2, stop=0.3)
        if c is not None: on = c
        s = i // 16000
        voiced[s] += on * block / 16000
        talk[s] += (np.sqrt(np.mean(agent[i:i + block] ** 2)) > 10 ** (-45 / 20)) * block / 16000
    print(Path := os.path.basename(path))
    print(" agent:", "".join("#" if v > 0.5 else "." for v in talk))
    print(" vf   :", "".join("#" if v > 0.3 else "." for v in voiced))
    only = (talk > 0.6) & (voiced > 0.3); alone = talk > 0.6
    print(f" seconds the agent talked: {int(alone.sum())}, of those with VF voice: {int(only.sum())}")
