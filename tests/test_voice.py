"""The VAD gate, and the words left over when a turn was ended on a VAD's word."""

from tyto_demo.clean import words_after
from tyto_demo.voice import Gate

BLOCK = 0.015
KNOBS = dict(threshold=0.7, start=0.2, stop=0.3)


def run(gate: Gate, probability: float, seconds: float) -> list[bool]:
    changes = [gate.step(probability, BLOCK, **KNOBS) for _ in range(round(seconds / BLOCK))]
    return [c for c in changes if c is not None]


def test_speech_has_to_last_before_the_gate_opens():
    gate = Gate()
    assert run(gate, 0.9, 0.15) == []  # a click
    assert run(gate, 0.1, 0.05) == []
    assert run(gate, 0.9, 0.25) == [True]


def test_a_short_gap_does_not_close_the_gate():
    gate = Gate()
    run(gate, 0.9, 0.3)
    assert run(gate, 0.1, 0.2) == []  # between two words
    assert run(gate, 0.9, 0.1) == []
    assert run(gate, 0.1, 0.35) == [False]


def test_the_threshold_decides_what_counts_as_speech():
    gate = Gate()
    assert run(gate, 0.69, 1.0) == []
    assert run(gate, 0.7, 0.25) == [True]


def test_words_already_handed_over_are_left_out():
    assert words_after("it expires in march", 0) == "it expires in march"
    assert words_after("it expires in march twenty twenty nine.", 6) == "nine."
    assert words_after("it expires in march", 4) == ""


def test_the_tap_remembers_a_voice_until_it_is_asked():
    from tyto_demo.voice import VoiceTap

    tap = VoiceTap.__new__(VoiceTap)  # no models: only the bookkeeping
    tap._gates, tap._heard = {"vf": Gate()}, {"vf": False}
    assert tap.take("vf") is False
    tap._heard["vf"] = True  # set when the gate opens
    assert tap.take("vf") is True and tap.take("vf") is False
    tap._heard["vf"], tap._gates["vf"].on = True, True  # still speaking when asked
    assert tap.take("vf") is True and tap.take("vf") is True  # counts for the next window too


def test_background_needs_both_detectors_and_no_recent_focused_voice(monkeypatch):
    from types import SimpleNamespace
    from tyto_demo import voice

    tap = voice.VoiceTap.__new__(voice.VoiceTap)
    tap._vads = dict.fromkeys(voice.MODELS)
    tap._gates = {"vf": Gate(), "ms": Gate()}
    tap._gates["ms"].on = True
    tap._last_stop = {"vf": 1.0, "ms": 0.0}
    now = 1.4
    monkeypatch.setattr(voice, "time", SimpleNamespace(monotonic=lambda: now))
    assert not tap.background_only()
    now = 2.0
    assert tap.background_only()
    tap._gates["vf"].on = True
    assert not tap.background_only()
    tap._gates["vf"].on = False
    del tap._vads["vf"]
    assert not tap.background_only()
