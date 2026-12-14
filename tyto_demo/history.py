"""Call history: one ``<id>.json`` (scores) and one ``<id>.wav`` per call.

The After the call view ranks these by mean risk and plays the recording under
the risk-over-time bars. Files live in ``recordings/`` (gitignored).
"""

from __future__ import annotations

import json
import re
import wave
from datetime import datetime
from pathlib import Path

RECORDINGS = Path("recordings")
CALL_ID = re.compile(r"^\d{8}-\d{6}$")
MAX_CALLS = 200


def new_call_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}"


def save_audio(call_id: str, audio: bytes, sample_rate: int, num_channels: int, *, directory: Path = RECORDINGS) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{call_id}.wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(num_channels)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(audio)
    return path


def save_call(call_id: str, *, directory: Path = RECORDINGS, times: list[float], risks: list[float], summary: dict, duration: float) -> Path:
    """``times[i]`` is the second of caller audio at which ``risks[i]`` was scored."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{call_id}.json"
    path.write_text(
        json.dumps(
            {
                "id": call_id,
                "name": f"call_{call_id[:4]}-{call_id[4:6]}-{call_id[6:8]}_{call_id[9:11]}-{call_id[11:13]}.wav",
                "duration": round(duration, 2),
                "times": [round(t, 2) for t in times],
                "risks": [round(r, 4) for r in risks],
                **summary,
            }
        )
    )
    return path


def list_calls(directory: Path = RECORDINGS) -> list[dict]:
    """Every saved call, newest first. ``audio`` is set when the recording exists."""
    calls = []
    for path in sorted(directory.glob("*.json"), reverse=True)[:MAX_CALLS]:
        if not CALL_ID.match(path.stem):
            continue
        try:
            call = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        call["audio"] = f"/recordings/{path.stem}.wav" if path.with_suffix(".wav").exists() else None
        calls.append(call)
    return calls


def audio_path(call_id: str, directory: Path = RECORDINGS) -> Path | None:
    """The recording of a call, or None. The id is validated, so it cannot escape the folder."""
    if not CALL_ID.match(call_id):
        return None
    path = directory / f"{call_id}.wav"
    return path if path.exists() else None
