"""The per-call policy: smoothing, hold times, the nudge cooldown, the summary."""

from tyto_demo.decision import strongest_cause
from tyto_demo.brain import (
    CLEAN_NOTE,
    NUDGE_COOLDOWN,
    NUDGE_REARM,
    PATIENT_NOTE,
    PATIENT_RELEASE,
    TytoBrain,
    summarize,
)
from tyto_demo.decision import Scores


def make(**overrides) -> Scores:
    base = dict.fromkeys(
        ("risk_score", "noise", "speaker_reverb", "speaker_loudness", "interfering_speech", "packet_loss", "codec_degradation"),
        0.0,
    )
    base.update(overrides)
    return Scores(**base)


CLEAN = make(risk_score=0.1, noise=0.1)
VOICES = make(risk_score=0.7, interfering_speech=0.8)
DROPOUTS = make(risk_score=0.7, packet_loss=0.6)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def feed(brain, scores, n):
    return [brain.on_scores(scores) for _ in range(n)]


def test_one_bad_second_changes_nothing():
    brain = TytoBrain()
    feed(brain, CLEAN, 3)
    tick = brain.on_scores(VOICES)
    assert tick.profile == "eager" and tick.nudge is None and not tick.notes


def test_other_voices_make_barge_in_patient_and_tell_the_agent():
    brain = TytoBrain()
    feed(brain, CLEAN, 2)
    ticks = feed(brain, VOICES, 4)
    changed = [t for t in ticks if t.profile_changed]
    assert len(changed) == 1 and changed[0].profile == "patient"
    assert PATIENT_NOTE in changed[0].notes
    assert ticks[-1].profile == "patient"


def test_patient_is_held_until_the_room_stays_calm():
    brain = TytoBrain()
    feed(brain, VOICES, 4)
    ticks = feed(brain, CLEAN, 12)
    released = next(i for i, t in enumerate(ticks) if t.profile == "eager")
    # the smoothed score has to fall under the trip first, then stay there
    assert released >= PATIENT_RELEASE - 1
    assert all(t.profile == "eager" for t in ticks[released:])


def test_a_room_hovering_around_the_trip_level_stays_patient():
    brain = TytoBrain()
    feed(brain, VOICES, 4)
    hover = [make(risk_score=0.7, interfering_speech=v) for v in (0.5, 0.36, 0.33, 0.36, 0.41, 0.34, 0.32, 0.38, 0.47, 0.35)]
    ticks = [brain.on_scores(s) for s in hover * 2]
    assert all(t.profile == "patient" for t in ticks)


def test_the_first_score_cannot_act_alone():
    brain = TytoBrain()
    tick = brain.on_scores(make(risk_score=0.9, interfering_speech=0.9))
    assert tick.profile == "eager" and tick.nudge is None and tick.scores.risk_score < 0.3


def test_room_note_once_per_cause_and_once_when_clean_again():
    brain = TytoBrain()
    ticks = feed(brain, VOICES, 5) + feed(brain, CLEAN, 12)
    notes = [n for t in ticks for n in t.notes if n.startswith("Audio note")]
    assert len(notes) == 2
    assert "other voices" in notes[0] and notes[1] == CLEAN_NOTE


def test_causes_trading_the_lead_are_each_noted_once():
    brain = TytoBrain()
    feed(brain, VOICES, 5)
    both = [make(risk_score=0.7, interfering_speech=0.8), make(risk_score=0.7, interfering_speech=0.1, packet_loss=0.9)]
    ticks = [brain.on_scores(s) for s in both * 2 * 6]
    notes = [n for t in ticks for n in t.notes if n.startswith("Audio note")]
    assert len(notes) <= 1  # the dropouts, once; the voices were noted before


def test_dropouts_tell_the_agent_to_read_back_but_keep_barge_in_eager():
    brain = TytoBrain()
    ticks = feed(brain, DROPOUTS, 4)
    assert any("repeating them back" in n for t in ticks for n in t.notes)
    assert all(t.profile == "eager" for t in ticks)


def test_no_note_while_the_risk_is_in_the_good_band():
    brain = TytoBrain()
    ticks = feed(brain, make(risk_score=0.2, packet_loss=0.7), 6)
    assert not any(t.notes for t in ticks) and ticks[-1].room == ""


def test_nudges_once_then_waits_for_the_cooldown():
    clock = Clock()
    brain = TytoBrain(clock=clock)
    nudges = []
    for _ in range(int(NUDGE_COOLDOWN) + 5):
        tick = brain.on_scores(VOICES)
        if tick.nudge:
            nudges.append(clock.t)
        clock.t += 1.0
    assert len(nudges) == 2
    assert nudges[1] - nudges[0] >= NUDGE_COOLDOWN


def test_a_problem_that_cleared_and_came_back_is_asked_about_sooner():
    clock = Clock()
    brain = TytoBrain(clock=clock)

    def run(scores, seconds):
        hits = []
        for _ in range(seconds):
            if brain.on_scores(scores).nudge:
                hits.append(clock.t)
            clock.t += 1.0
        return hits

    first = run(VOICES, 6)
    run(CLEAN, 15)
    second = run(VOICES, 20)
    assert len(first) == 1 and len(second) == 1
    assert NUDGE_REARM <= second[0] - first[0] < NUDGE_COOLDOWN


def test_nudge_threshold_is_clamped_to_the_warn_band():
    brain = TytoBrain()
    brain.nudge_threshold = 0.9
    assert brain.nudge_threshold == 0.5
    brain.nudge_threshold = 0.0
    assert brain.nudge_threshold == 0.3


def test_summary_flags_a_call_with_a_fifth_of_its_seconds_degraded():
    assert summarize([0.1] * 8 + [0.6] * 2, {"noise": 2})["flagged"] is True
    fine = summarize([0.1] * 9 + [0.6], {})
    assert fine["flagged"] is False and fine["dominant"] is None
    assert summarize([], {})["windows"] == 0


def test_summary_names_the_most_frequent_cause():
    brain = TytoBrain()
    feed(brain, VOICES, 6)
    feed(brain, DROPOUTS, 2)
    assert brain.summary()["dominant"] == "interfering_speech"


# -- the decisions ------------------------------------------------------------- #


def keys(ticks, on=None):
    return [(d.key, d.on) for t in ticks for d in t.decisions]


def test_a_busy_room_changes_turn_timing_and_interruptions_without_filtering():
    brain = TytoBrain()
    ticks = feed(brain, VOICES, 4)
    assert keys(ticks)[:2] == [("turn_end", True), ("barge_in", True)]
    assert "clean" not in [key for key, _ in keys(ticks)]
    ticks = feed(brain, CLEAN, 14)
    assert {("barge_in", False), ("turn_end", False)} <= set(keys(ticks))


def test_dropouts_make_the_agent_wait_and_speak_briefly_until_the_line_is_stable():
    brain = TytoBrain()
    brain.turn_started()
    ticks = feed(brain, DROPOUTS, 5)
    assert ("brief", True) in keys(ticks) and ("wait", True) in keys(ticks)
    assert brain.line_bad and any("one short sentence" in n for t in ticks for n in t.notes)
    ticks = feed(brain, CLEAN, 14)
    assert ("wait", False) in keys(ticks) and not brain.line_bad


def test_a_noisy_room_does_not_start_the_line_modes():
    brain = TytoBrain()
    ticks = feed(brain, make(risk_score=0.7, noise=0.8, packet_loss=0.36, codec_degradation=0.55), 10)
    assert not brain.line_bad and ("wait", True) not in keys(ticks)
    # a loud event pushes packet loss over the trip level, but noise still leads
    ticks = feed(brain, make(risk_score=0.8, noise=0.88, packet_loss=0.7, codec_degradation=0.55), 6)
    assert not brain.line_bad and ("wait", True) not in keys(ticks)


def test_the_agents_own_echo_is_not_scored():
    brain = TytoBrain()
    echo = make(risk_score=0.7, speaker_reverb=0.85, packet_loss=0.3)
    ticks = [brain.on_scores(echo, agent_share=1.0) for _ in range(8)]
    assert all(t.skipped and not t.decisions and not t.notes for t in ticks)
    assert brain.risks == []
    # the same reading while the caller talks is theirs
    assert not brain.on_scores(echo, agent_share=1.0, caller_spoke=True).skipped


def test_a_turn_spoken_on_bad_audio_is_asked_again_then_only_confirmed():
    brain = TytoBrain()
    bad = make(risk_score=0.8, packet_loss=0.8)
    feed(brain, bad, 2)

    def turn(scores):
        brain.turn_started()
        feed(brain, scores, 2)
        return brain.turn_stopped()

    first, second = turn(bad), turn(bad)
    assert first.key == "repeat" and second.key == "confirm"  # never twice in a row
    assert turn(bad).key == "repeat" and turn(bad).key == "confirm"
    assert turn(bad).key == "confirm"  # and at most twice a call


def test_a_turn_on_clean_audio_or_with_one_stray_spike_is_trusted():
    brain = TytoBrain()
    feed(brain, CLEAN, 3)
    brain.turn_started()
    brain.on_scores(make(risk_score=0.85, packet_loss=0.5))  # one spike: the average stays low
    brain.on_scores(CLEAN)
    assert brain.turn_stopped() is None


def test_the_card_update_is_held_on_bad_audio_then_moved_to_a_link():
    brain = TytoBrain()
    feed(brain, CLEAN, 3)
    assert brain.commit_check() == ("ok", None)
    feed(brain, make(risk_score=0.9, noise=0.9), 6)
    status, decision = brain.commit_check()
    assert status == "hold" and decision.key == "hold"
    status, decision = brain.commit_check()
    assert status == "link" and decision.key == "channel"
    feed(brain, CLEAN, 20)
    assert brain.commit_check()[0] == "ok"


def test_after_two_asks_the_agent_offers_another_channel_and_stops_asking():
    clock = Clock()
    brain = TytoBrain(clock=clock)
    seen = []
    for _ in range(200):
        clock.t += 1
        seen += [d.key for d in brain.on_scores(VOICES).decisions if d.say]
    assert seen == ["ask", "ask", "channel"]


def test_quiet_speech_is_asked_about_once_and_only_while_the_caller_speaks():
    brain = TytoBrain()
    quiet = make(risk_score=0.03, speaker_loudness=0.27)
    assert not any(t.decisions for t in feed(brain, quiet, 10))  # nobody speaking: not judged
    ticks = [brain.on_scores(quiet, caller_spoke=True) for _ in range(12)]
    said = [d for t in ticks for d in t.decisions]
    assert [d.key for d in said] == ["speak_up"] and "speak up" in said[0].say


def test_normal_speech_is_not_asked_to_speak_up():
    brain = TytoBrain()
    ticks = [brain.on_scores(make(risk_score=0.03, speaker_loudness=0.7), caller_spoke=True) for _ in range(12)]
    assert not any(t.decisions for t in ticks)


def test_a_flagged_call_is_routed_to_qa_and_kept_out_of_training():
    brain = TytoBrain()
    feed(brain, VOICES, 10)
    summary = brain.summary()
    assert summary["route"] == "qa_review" and summary["training"] == "excluded"
    assert summary["decisions"] and [d["key"] for d in summary["decisions"][:2]] == ["turn_end", "barge_in"]
    clean = TytoBrain()
    feed(clean, CLEAN, 10)
    assert clean.summary()["route"] == "none" and clean.summary()["training"] == "eligible"


def test_a_caller_far_from_the_microphone_is_asked_to_come_closer_once():
    brain = TytoBrain()
    far = make(risk_score=0.13, speaker_reverb=0.7, speaker_loudness=0.6)
    ticks = [brain.on_scores(far, caller_spoke=True) for _ in range(15)]
    said = [d for t in ticks for d in t.decisions if d.say]
    assert [d.key for d in said] == ["closer"] and "speakerphone" in said[0].say


def test_a_detail_taken_on_bad_audio_holds_the_card_once_even_if_the_room_is_quiet_now():
    brain = TytoBrain()
    feed(brain, make(risk_score=0.8, packet_loss=0.8), 3)
    brain.turn_started()
    feed(brain, make(risk_score=0.8, packet_loss=0.8), 2)
    assert brain.turn_stopped().key == "repeat"
    feed(brain, CLEAN, 20)
    brain.turn_started()
    assert brain.turn_stopped() is None  # they said it again, clean
    assert brain.commit_check()[0] == "hold"  # read back first
    brain.turn_started()
    assert brain.turn_stopped() is None  # a clear yes
    assert brain.commit_check()[0] == "ok"


def test_busy_room_does_not_imply_audio_was_filtered():
    brain = TytoBrain()
    feed(brain, VOICES, 6)
    brain.turn_started()
    feed(brain, VOICES, 2)
    decision = brain.turn_stopped()
    assert decision.key == "repeat" and "cleaned" not in decision.why
    brain.turn_started()
    feed(brain, VOICES, 2)
    assert brain.turn_stopped().key == "confirm"


def test_dropouts_in_a_busy_room_still_cost_the_turn():
    brain = TytoBrain()
    feed(brain, VOICES, 6)
    brain.turn_started()
    feed(brain, make(risk_score=0.9, interfering_speech=0.5, packet_loss=0.9), 3)
    assert brain.turn_stopped().key == "repeat"


def test_one_second_of_leading_packet_loss_does_not_start_the_line_modes():
    # a loud moment in a noisy room: after smoothing, loss leads for a single score, then noise again
    brain = TytoBrain()
    brain.turn_started()
    room = make(risk_score=0.4, noise=0.6, packet_loss=0.2)
    loud = make(risk_score=0.6, noise=0.3, packet_loss=0.95)
    feed(brain, room, 10)
    led = [strongest_cause(brain.on_scores(x).scores)["key"] for x in (loud, loud, room, room)]
    assert led.count("packet_loss") == 1 and not brain.line_bad
    # dropouts that stay do start them
    feed(brain, loud, 3)
    assert brain.line_bad


def test_the_line_modes_wait_for_the_callers_first_word():
    # the opening seconds of a real call read as packet loss before anyone has spoken
    brain = TytoBrain()
    loss = make(risk_score=0.6, packet_loss=0.9)
    feed(brain, loss, 6)
    assert not brain.line_bad
    brain.turn_started()
    feed(brain, loss, 2)
    assert brain.line_bad


def test_the_turn_ends_on_the_callers_voice_only_for_other_voices_and_not_on_a_dropping_line():
    brain = TytoBrain()
    noise = make(risk_score=0.6, noise=0.7)
    assert ("turn_end", True) not in keys(feed(brain, noise, 4))  # noise does not hold a turn open
    brain = TytoBrain()
    brain.turn_started()
    feed(brain, VOICES, 4)
    lossy = make(risk_score=0.7, interfering_speech=0.6, packet_loss=0.9)
    ticks = feed(brain, lossy, 12)
    assert ("wait", True) in keys(ticks) and ("turn_end", False) in keys(ticks)


def test_a_window_holding_only_the_agents_echo_is_left_out_even_when_she_spoke_part_of_it():
    brain = TytoBrain()
    echo = make(risk_score=0.78, packet_loss=0.76, speaker_reverb=0.4, speaker_loudness=0.3)
    ticks = [brain.on_scores(echo, agent_share=0.4) for _ in range(6)]
    assert all(t.skipped for t in ticks) and not keys(ticks) and not brain.risks
    # the same reading while the caller speaks is theirs
    assert not brain.on_scores(echo, agent_share=0.4, caller_spoke=True).skipped


def test_a_busy_room_is_heard_while_the_agent_talks():
    brain = TytoBrain()
    ticks = [brain.on_scores(VOICES, agent_share=0.9) for _ in range(4)]
    assert not any(t.skipped for t in ticks) and ("barge_in", True) in keys(ticks)


def test_a_quiet_room_that_reads_as_noise_changes_nothing():
    brain = TytoBrain()
    assert not keys(feed(brain, make(risk_score=0.05, noise=0.62, speaker_loudness=0.7), 20))


def test_speech_to_speech_warns_about_other_voices_without_claiming_a_filter():
    brain = TytoBrain(speech_to_speech=True)
    ticks = feed(brain, VOICES, 6)
    assert keys(ticks) == [("ask", None)]
    assert any("other voices" in note for t in ticks for note in t.notes)
    assert all(t.profile == "eager" for t in ticks)


def test_watch_only_scores_without_using_up_actions_or_tainting_turns():
    brain = TytoBrain()
    brain.acting = False
    brain.turn_started()
    watched = feed(brain, VOICES, 8)
    assert all(not t.decisions and not t.notes and not t.nudge and t.profile == "eager" for t in watched)
    assert brain.turn_stopped() is None and brain.commit_check() == ("ok", None)
    assert brain.summary()["flagged"] and brain.summary()["decisions"] == []
    brain.acting = True
    # No second warmup or cooldown for an ask that was never spoken.
    tick = brain.on_scores(VOICES)
    assert keys([tick]) == [("turn_end", True), ("barge_in", True), ("ask", None)]
    assert PATIENT_NOTE in tick.notes and len(brain.risks) == 9


def test_switching_off_and_back_on_reapplies_modes_without_repeating_a_spoken_ask():
    brain = TytoBrain(clock=Clock())
    feed(brain, VOICES, 8)
    brain.acting = False
    before = list(brain.log)
    assert not keys(feed(brain, VOICES, 4))
    assert brain.log == before
    brain.acting = True
    assert keys(feed(brain, VOICES, 1)) == [("turn_end", True), ("barge_in", True)]


def test_live_agent_never_announces_controls_owned_by_the_model():
    brain = TytoBrain(speech_to_speech=True)
    brain.turn_started()
    ticks = feed(brain, VOICES, 8) + feed(brain, DROPOUTS, 12) + feed(brain, CLEAN, 16)
    assert not any(on is not None for key, on in keys(ticks))
    assert not any(n.startswith(("Turn-taking note:", "Line note:")) for t in ticks for n in t.notes)
    assert {d["key"] for d in brain.log} == {"ask"}


def test_voices_below_the_solo_threshold_need_support_from_risk_or_noise():
    for risk, noise, expected in [(0.1, 0.1, False), (0.23, 0.1, False), (0.24, 0.4, True), (0.4, 0.1, True)]:
        ticks = feed(TytoBrain(), make(interfering_speech=0.40, risk_score=risk, noise=noise), 12)
        for key in ("barge_in", "turn_end"):
            assert ((key, True) in keys(ticks)) == expected


def test_noise_needs_fresh_agreement_and_echo_cannot_supply_it():
    brain = TytoBrain()
    fan = make(noise=0.72, risk_score=0.07)
    loud = make(noise=0.81, risk_score=0.81)
    feed(brain, fan, 8)
    assert not brain.on_scores(loud).decisions
    echo = make(noise=0.72, packet_loss=0.73, risk_score=0.88)
    assert brain.on_scores(echo, agent_share=0.6).skipped
    assert not brain.on_scores(fan).decisions
    assert ("barge_in", True) in keys(feed(brain, loud, 2))


def test_an_old_risk_spike_cannot_make_a_fan_trigger_turn_changes():
    brain = TytoBrain()
    feed(brain, make(risk_score=0.65, noise=0.35), 5)
    ticks = feed(brain, make(risk_score=0.07, noise=0.67), 2)
    assert ticks[-1].scores.risk_score > 0.2 and not keys(ticks)


def test_voice_asks_need_fresh_speech_without_the_agent_and_share_the_call_limit():
    clock = Clock()
    brain = TytoBrain(clock=clock)
    quiet = make(risk_score=0.07, speaker_loudness=0.24)
    assert not keys([brain.on_scores(quiet, agent_share=0.7, caller_spoke=True) for _ in range(6)])
    feed(brain, VOICES, 8)
    clock.t += NUDGE_COOLDOWN
    assert brain.on_scores(VOICES).nudge
    for _ in range(6):
        brain.on_scores(quiet, caller_spoke=True)
    clock.t += NUDGE_COOLDOWN
    assert not any(d.say for d in brain.on_scores(CLEAN).decisions)
    assert keys([brain.on_scores(quiet, caller_spoke=True)]) == [("channel", None)]


def test_recent_cut_bridges_weak_voice_readings_only_with_background_evidence():
    weak = make(risk_score=0.1, interfering_speech=0.40)
    for background, gap, expected in [(True, 1, True), (False, 1, False), (True, 6, False)]:
        clock = Clock()
        brain = TytoBrain(clock=clock)
        feed(brain, weak, 5)
        assert brain.interruption(background_only=background) == background
        clock.t += gap
        tick = brain.on_scores(weak)
        assert (("barge_in", True) in keys([tick])) == expected
        if expected:
            assert "cut-off" in next(d.why for d in tick.decisions if d.key == "barge_in")
    # No Tyto evidence yet. A cut alone cannot change the call.
    other = TytoBrain()
    assert not other.interruption(background_only=True)
    assert not keys(feed(other, CLEAN, 6))


def test_repeated_voices_can_arrive_after_a_cut_but_old_scores_expire():
    clock = Clock()
    brain = TytoBrain(clock=clock)
    weak = make(risk_score=0.1, interfering_speech=0.48)
    assert not brain.interruption(background_only=True)
    for i in range(4):
        clock.t = i + 1
        tick = brain.on_scores(weak)
    assert ("barge_in", True) in keys([tick])
    clock.t += 6
    assert not brain.interruption(background_only=True)


def test_noisy_room_can_have_a_dip_but_stale_readings_do_not_count():
    room = make(risk_score=0.65, noise=0.82)
    for gap, expected in [(1, True), (6, False)]:
        clock = Clock()
        brain = TytoBrain(clock=clock)
        feed(brain, make(risk_score=0.05, noise=0.60), 4)
        brain.on_scores(room)
        brain.on_scores(CLEAN)
        clock.t += gap
        assert (("barge_in", True) in keys([brain.on_scores(room)])) == expected


def test_sustained_loss_while_giving_digits_holds_the_card_even_if_risk_never_crosses():
    brain = TytoBrain()
    feed(brain, CLEAN, 4)
    brain.turn_started()
    ticks = [brain.on_scores(make(packet_loss=loss, risk_score=risk), caller_spoke=True)
             for loss, risk in [(0.86, 0.40), (0.84, 0.28), (0.71, 0.17)]]
    assert not keys(ticks[:2]) and ("wait", True) in keys(ticks)
    assert max(brain.risks) < 0.30
    decision = brain.turn_stopped()
    assert decision.key == "repeat" and "Packet loss" in decision.why
    feed(brain, CLEAN, 15)
    brain.turn_started()
    assert brain.turn_stopped() is None
    assert brain.commit_check()[0] == "hold"
    brain.turn_started()
    assert brain.turn_stopped() is None
    assert brain.commit_check()[0] == "ok"


def test_loss_memory_rejects_silence_echo_and_gaps():
    for spoke, share, gap in [(False, 0, 1), (True, 0.6, 1), (True, 0, 3)]:
        clock = Clock()
        brain = TytoBrain(clock=clock)
        brain.turn_started()
        for i in range(3):
            clock.t = i * gap
            brain.on_scores(make(packet_loss=0.85, risk_score=0.35), agent_share=share, caller_spoke=spoke)
        assert not brain.line_bad and brain.turn_stopped() is None


def test_one_weaker_reading_in_a_sustained_dropout_still_counts():
    brain = TytoBrain()
    brain.turn_started()
    for loss in (0.85, 0.76, 0.68):
        brain.on_scores(make(packet_loss=loss, risk_score=0.35), caller_spoke=True)
    assert brain.line_bad and brain.turn_stopped().key == "repeat"


def test_high_loss_during_agent_overlap_cannot_change_the_line_modes():
    brain = TytoBrain()
    brain.turn_started()
    for _ in range(6):
        tick = brain.on_scores(make(packet_loss=0.85, risk_score=0.81), caller_spoke=True, agent_share=0.65)
        assert not tick.notes and not tick.nudge
    assert not brain.line_bad


def test_competing_voices_take_priority_over_reverb_in_prompts_notes_and_history():
    mixed = make(risk_score=0.75, interfering_speech=0.53, speaker_reverb=0.97, speaker_loudness=0.7)
    for live in (False, True):
        brain = TytoBrain(speech_to_speech=live)
        ticks = [brain.on_scores(mixed, caller_spoke=True) for _ in range(12)]
        assert ticks[-1].scores.speaker_reverb > 0.9  # keep the actual reading
        assert ticks[-1].cause == brain.summary()["dominant"] == "interfering_speech"
        assert [t.nudge.key for t in ticks if t.nudge] == ["interfering_speech"]
        assert "other voices" in ticks[-1].room
        assert "speaker_reverb" not in brain.causes
        assert not any(d.key == "closer" for t in ticks for d in t.decisions)


def test_fresh_voices_stop_a_stale_reverb_prompt_before_the_average_catches_up():
    # In a real recording the room read high reverb in silence, then other
    # voices arrived. Risk crossed the ask threshold before the voice average.
    brain = TytoBrain()
    quiet = make(risk_score=0.25, speaker_reverb=0.88, speaker_loudness=0.4, interfering_speech=0.1)
    feed(brain, quiet, 9)
    voices = make(risk_score=0.9, speaker_reverb=0.48, speaker_loudness=0.65, interfering_speech=0.53)
    ticks = [brain.on_scores(voices, caller_spoke=True) for _ in range(5)]
    assert ticks[1].scores.risk_score > 0.40 and ticks[1].scores.speaker_reverb > 0.60
    assert ticks[1].scores.interfering_speech < 0.35
    assert [t.nudge.key for t in ticks if t.nudge] == ["interfering_speech"]
    assert "speaker_reverb" not in brain.causes


def test_low_risk_mixed_speech_does_not_trigger_distance_advice_but_isolated_reverb_can():
    clock = Clock()
    brain = TytoBrain(clock=clock)
    for i in range(16):
        clock.t = i
        tick = brain.on_scores(make(risk_score=0.1, speaker_reverb=0.86, speaker_loudness=0.7,
                                    interfering_speech=0.55 if i < 8 else 0.05), caller_spoke=True)
        if i < 11:
            assert tick.cause != "speaker_reverb" and not any(d.say for d in tick.decisions)
    assert [d["key"] for d in brain.log if d["on"] is None] == ["closer"]


def test_recent_risky_speech_cannot_turn_into_a_distance_prompt_during_its_tail():
    brain = TytoBrain()
    far = make(risk_score=0.07, speaker_reverb=0.88, speaker_loudness=0.65)
    brain.on_scores(make(risk_score=0.8, interfering_speech=0.60, speaker_reverb=0.8,
                         speaker_loudness=0.7), caller_spoke=True)
    for _ in range(4):
        tick = brain.on_scores(far, caller_spoke=True)
        assert tick.cause != "speaker_reverb" and not any(d.say for d in tick.decisions)
    assert any(d.key == "closer" for d in brain.on_scores(far, caller_spoke=True).decisions)


def test_normal_codec_readings_do_not_outvote_competing_speech_in_history():
    brain = TytoBrain()
    feed(brain, make(codec_degradation=0.56), 30)
    feed(brain, VOICES, 7)
    assert brain.summary()["dominant"] == "interfering_speech"
    feed(brain, make(codec_degradation=0.9, risk_score=0.7), 20)
    assert brain.summary()["dominant"] == "codec_degradation"


def test_quiet_mixed_speech_does_not_give_microphone_advice():
    brain = TytoBrain()
    mixed = make(risk_score=0.11, speaker_loudness=0.18, interfering_speech=0.65, speaker_reverb=0.87)
    ticks = [brain.on_scores(mixed, caller_spoke=True) for _ in range(10)]
    assert not any(d.say for tick in ticks for d in tick.decisions)


def test_moderate_codec_score_cannot_hide_competing_speech_in_the_same_window():
    brain = TytoBrain()
    mixed = make(risk_score=0.54, interfering_speech=0.40, codec_degradation=0.65, speaker_reverb=0.87)
    ticks = [brain.on_scores(mixed, caller_spoke=True) for _ in range(15)]
    assert ticks[-1].cause == brain.summary()["dominant"] == "interfering_speech"
    assert [t.nudge.key for t in ticks if t.nudge] == ["interfering_speech"]
