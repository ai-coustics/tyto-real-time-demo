"""The per-call Tyto policy: one raw score in, what the agent should do out.

``decision.py`` answers "what does this reading mean?". This module adds the
state a live call needs on top of it: smoothing, hold times so the agent does
not flap between modes, and pacing so it does not nag. Pure Python, no Pipecat,
so every rule here is unit tested (``tests/test_brain.py``).

Every decision the agent makes about the audio comes out of this module as a
``Decision``. ``bot.py`` only carries them out:

    modes (on, then off again)
      barge_in   short background speech no longer stops it    noise or voices
      turn_end   the turn ends when the caller's voice stops   other voices
      wait       a gap is not the end of the caller's turn     line dropping out
      brief      slower speech, one short sentence at a time   line dropping out
    one-offs
      ask        ask the caller to fix the top cause           risk over the line
      speak_up   ask the caller to speak up                    quiet speech
      closer     ask the caller to come off speakerphone       far from the microphone
      channel    offer a text link or callback                 two asks did not help
      repeat     do not use the transcript, ask again          bad audio during a turn
      confirm    use the transcript only after a read-back     repeat limit reached
      hold       refuse to commit the card update              details taken on bad audio
    after the call
      route      QA review, kept out of training data          flagged call
"""

from __future__ import annotations

import statistics
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Callable

from .decision import (
    CODEC_TRIP,
    COMPOSITE_CLEAR,
    COMPOSITE_NUDGE,
    NOISE_AGREE,
    NOISY_KEYS,
    NOISY_TRIP,
    NUDGE_THRESHOLD_DEFAULT,
    NUDGE_THRESHOLD_MAX,
    NUDGE_THRESHOLD_MIN,
    THRESHOLDS,
    WINDOW_SECONDS,
    EnvMonitor,
    Nudge,
    Scores,
    busy_voices,
    pick_vad_profile,
    room_state_summary,
    strongest_cause,
)

# Calm scores in a row (one per second) before a mode is released. Going into a
# mode is immediate: the smoothing already asked for 2-3 bad seconds. The room
# modes start at decision.NOISY_TRIP and stay until noise and other voices are
# both back under PATIENT_CLEAR, so a room that hovers around the trip level
# does not switch back and forth.
PATIENT_RELEASE = 5
PATIENT_CLEAR = 0.30
ROOM_RELEASE = 3

# The line modes. Packet loss is the signal: real dropouts read 0.55-0.95, a
# noisy room with no loss up to 0.36 (and briefly 0.5 when something loud happens,
# which is why the line also has to be the strongest cause). Codec only counts when it is extreme,
# because an ordinary WebRTC call already reads 0.45-0.60.
LINE_TRIP = {"packet_loss": 0.45, "codec_degradation": CODEC_TRIP}
LINE_CLEAR = {"packet_loss": 0.30, "codec_degradation": 0.60}
LINE_PERSIST = 2  # scores in a row before the line modes start: a loud second can lead once
LINE_RELEASE = 5
SEVERE_LOSS = 0.70
SUSTAINED_LOSS_FLOOR = 0.60

# The caller is asked once per problem. A problem that stays gets a reminder
# after NUDGE_COOLDOWN; one that cleared and came back, after NUDGE_REARM. After
# MAX_ASKS requests that did not help, the agent offers another channel instead.
NUDGE_COOLDOWN = 40.0
NUDGE_REARM = 20.0
MAX_ASKS = 2

# With a real microphone the browser's echo canceller leaves a faint trace of
# the agent's own voice, and Tyto scores that trace as risky, reverberant
# speech. A window the agent talked through, with nothing from the caller, says
# nothing about the caller's audio and is left out. It does not take much of the
# agent: a window she talked through for 2 of its 5 seconds, with the caller's own
# speech already out of it, reads risk 0.55-0.80 and packet loss up to 0.76 in a
# silent room. Other voices still count, as does noise without that loss signature.
ECHO_SHARE = 0.3

# A caller turn is not trusted when a window scored while they spoke was in the
# bad band. The smoothed risk has to agree, so one stray spike does not count.
# All audio is unfiltered. Ask again before falling back to a read-back.
TURN_BAD_RISK = COMPOSITE_NUDGE
TURN_AGREE = 0.40
MAX_REPEATS = 2

# The card update is not committed while the risk is over the line, or when any
# of the details came in on a turn that was not trusted. It is held once: the
# agent reads everything back. If the audio is still bad then, the update moves
# to a text link.
HOLD_RISK = NUDGE_THRESHOLD_DEFAULT

# Quiet speech: loudness is 0 in silence, 0.6-0.85 for normal speech and about
# 0.3 for speech 30 dB down. Judged only on windows in which the caller spoke.
QUIET_FLOOR = 0.05
QUIET_BELOW = 0.32
QUIET_WINDOWS = 5

# Far from the microphone: reverb is under 0.25 for a close caller and 0.6-0.9
# across a room. It barely moves the risk score, so like quiet speech it is
# judged on its own, over the same run of windows in which the caller spoke.
FAR_ABOVE = 0.60

# After the call: a second counts as degraded at this risk, and the call is
# flagged for review when this share of its seconds was degraded.
DEGRADED_THRESHOLD = 0.30
FLAG_FRACTION = 0.20

PATIENT_NOTE = (
    "Turn-taking note: it is busy around the caller, so short bursts of background "
    "speech no longer interrupt you. If you were cut off just before this, tell the "
    "caller once, in a few words, that it sounds busy around them and that you will "
    "keep going unless they talk to you."
)
CLEAN_NOTE = "Audio note: the caller's audio is clean again."
BRIEF_NOTE = (
    "Line note: the caller's line is dropping out. Until told otherwise, answer in one "
    "short sentence, and read back every name or number they give you."
)
STABLE_NOTE = "Line note: the caller's line is stable again. Answer normally."
CHANNEL_LINE = (
    "I am still having trouble hearing you clearly. I can text you a link to finish "
    "this, or call you back later. Which would you prefer?"
)
CHANNEL_NOTE = (
    "Audio note: you just offered the caller a text link or a callback because their "
    "audio is not improving. Take their choice, confirm it in one sentence, and do not "
    "ask them to fix their audio again."
)
SPEAK_UP_LINE = "You're very quiet on my end. Could you speak up a little?"
COME_CLOSER_LINE = "Your voice sounds a little echoey. Could you move closer to the mic or come off speakerphone?"

ROOM_WORDS = {"noise": "Noise", "interfering_speech": "Other voices"}


@dataclass(frozen=True)
class Decision:
    """One thing the agent does about the audio.

    ``on`` is True or False for a mode that starts or ends, None for a one-off.
    ``say`` is a line the agent speaks at once, ``note`` a line for its context.
    """

    key: str
    title: str
    why: str
    on: bool | None = None
    say: str = ""

    def message(self) -> dict:
        return {"type": "decision", "key": self.key, "title": self.title, "why": self.why, "on": self.on, "say": self.say}


@dataclass
class Tick:
    """What one score changes. ``notes`` are new lines for the agent's context."""

    scores: Scores
    room: str  # the Aware note in force, "" when the room is clean
    profile: str  # "eager" | "patient"
    profile_changed: bool = False
    notes: list[str] = field(default_factory=list)
    nudge: Nudge | None = None
    decisions: list[Decision] = field(default_factory=list)
    skipped: bool = False  # the agent's own echo: nothing was updated
    cause: str | None = None


@dataclass(frozen=True)
class Reading:
    t: float
    raw: Scores
    caller_only: bool


class TytoBrain:
    def __init__(
        self,
        nudge_threshold: float = NUDGE_THRESHOLD_DEFAULT,
        clock: Callable[[], float] = time.monotonic,
        speech_to_speech: bool = False,
    ):
        # Speech-to-speech models own turn timing and interruptions.
        self._turn_knobs = not speech_to_speech
        self._clock = clock
        self._started = clock()
        self._monitor = EnvMonitor(min_persist=1, threshold=nudge_threshold)
        self._smoothed: Scores | None = None
        # Short-lived evidence, never audio or transcripts. Do not let a gap
        # in scoring stretch five readings across an entire conversation.
        self._recent: deque[Reading] = deque(maxlen=5)
        self._background_cut: float | None = None
        self._acting = True
        self._heard = False  # the caller has said something on this call
        self._reset_modes()
        # Per-call limits survive switching to watch-only and back.
        self._last_nudge: float | None = None
        self._cleared_since_nudge = False
        self._asks = 0
        self._channel_offered = False
        self._asked_voice: set[str] = set()
        self._repeats = 0
        self._tainted = False  # a detail was taken on a turn that was not trusted
        self._holds = 0
        # For the call summary.
        self.risks: list[float] = []
        self.causes: Counter[str] = Counter()
        self.log: list[dict] = []

    def _reset_modes(self) -> None:
        # room modes
        self._profile = "eager"
        self._fast_end = False  # the caller's turn ends on their own voice (busy room)
        self._calm = 0  # scores in a row that would pick "eager"
        # line modes
        self._line_bad = False
        self._line_hot = 0
        self._line_calm = 0
        # notes for the agent
        self._room_key: str | None = None
        self._room = ""
        self._room_clear = 0
        self._noted: set[str] = set()  # causes the agent has been told about
        # asking the caller
        self._voice: deque[tuple[float, float]] = deque(maxlen=QUIET_WINDOWS)  # (loudness, reverb) while they spoke
        # trusting the caller's turns
        self._turn_open = False
        self._turn_bad = 0.0  # worst risk scored while they spoke
        self._turn_loss = 0.0
        self._last_turn = "trust"

    @property
    def acting(self) -> bool:
        return self._acting

    @acting.setter
    def acting(self, on: bool) -> None:
        if self._acting and not on:
            # The bot resets its knobs. Re-evaluate from the current scores when
            # switched back on, even if the room never went quiet in between.
            self._reset_modes()
        self._acting = on

    @property
    def nudge_threshold(self) -> float:
        return self._monitor.threshold

    @nudge_threshold.setter
    def nudge_threshold(self, value: float) -> None:
        self._monitor.threshold = min(NUDGE_THRESHOLD_MAX, max(NUDGE_THRESHOLD_MIN, value))

    @property
    def line_bad(self) -> bool:
        return self._line_bad

    def _expire(self, now: float) -> None:
        while self._recent and now - self._recent[0].t >= WINDOW_SECONDS:
            self._recent.popleft()
        if self._background_cut is not None and now - self._background_cut >= WINDOW_SECONDS:
            self._background_cut = None

    def interruption(self, *, background_only: bool) -> bool:
        """Remember an actual cut with multi-speaker activity but no focused voice.

        A cut alone does not prove who spoke. Require separate Tyto evidence.
        Scores that arrive just after the cut can still influence the next decision.
        """
        now = self._clock()
        self._expire(now)
        self._background_cut = now if background_only else None
        return background_only and self._voices_recur()

    def _voices_recur(self) -> bool:
        return sum(r.raw.interfering_speech > THRESHOLDS["interfering_speech"][1] for r in self._recent) >= 2

    def _caller_reverb(self, scores: Scores) -> bool:
        """Attribute reflections to the caller only on recent, isolated speech."""
        limit = THRESHOLDS["interfering_speech"][1]
        if scores.interfering_speech > limit or self._voices_recur():
            return False
        # Wait out the five-second window after a high-risk voice burst.
        # Its trailing reflections can otherwise sound like a distant caller.
        if any(r.raw.interfering_speech > limit and r.raw.risk_score >= COMPOSITE_CLEAR for r in self._recent):
            return False

        def clear_sample(r: Reading) -> bool:
            return (r.caller_only and r.raw.speaker_loudness > QUIET_FLOOR
                    and r.raw.interfering_speech <= limit and r.raw.speaker_reverb >= FAR_ABOVE)

        return clear_sample(self._recent[-1]) and sum(map(clear_sample, self._recent)) >= 3

    def _sustained_loss(self) -> bool:
        # A short dropout can be over before smoothed risk crosses 0.40.
        # Require three adjacent caller readings without substantial agent echo.
        last = list(self._recent)[-3:]
        return (
            len(last) == 3 and last[-1].t - last[0].t <= 2.5
            and all(r.caller_only and r.raw.packet_loss >= SUSTAINED_LOSS_FLOOR for r in last)
            and statistics.median(r.raw.packet_loss for r in last) >= SEVERE_LOSS
            and any(r.raw.risk_score >= COMPOSITE_CLEAR for r in last)
        )

    # -- one Tyto score ----------------------------------------------------------- #

    def on_scores(self, raw: Scores, *, agent_share: float = 0.0, caller_spoke: bool = False) -> Tick:
        """``agent_share`` is how much of the scored window the agent talked through;
        ``caller_spoke`` whether the caller had the floor since the last score."""
        self._heard = self._heard or caller_spoke
        room = raw.interfering_speech >= NOISY_TRIP or (
            raw.noise >= NOISY_TRIP and raw.packet_loss < LINE_TRIP["packet_loss"]
        )
        if agent_share >= ECHO_SHARE and not caller_spoke and not room:
            return Tick(scores=self._smoothed or _CALM, room=self._room, profile=self._profile, skipped=True)

        now = self._clock()
        self._expire(now)
        caller_only = caller_spoke and agent_share < ECHO_SHARE
        self._recent.append(Reading(now, raw, caller_only))
        # The average starts from silence, so the very first score cannot act on
        # its own either: Tyto 1.2 throws single-second spikes on calm audio.
        scores = self._smoothed = raw.ema(self._smoothed or _CALM)
        caller_reverb = self._caller_reverb(scores)
        cause = strongest_cause(scores, allow_reverb=caller_reverb)
        self.risks.append(scores.risk_score)
        if cause:
            self.causes[cause["key"]] += 1
        tick = Tick(scores=scores, room=self._room, profile=self._profile, cause=cause["key"] if cause else None)
        if not self.acting:
            return tick

        loss = bool(cause and cause["key"] == "packet_loss" and self._sustained_loss())
        if loss:
            self._turn_loss = max(self._turn_loss, scores.packet_loss)
        if (self._turn_open or caller_spoke) and raw.risk_score >= TURN_BAD_RISK and scores.risk_score >= TURN_AGREE:
            self._turn_bad = max(self._turn_bad, raw.risk_score)

        # Echo can look like loss even with a little caller speech in the mix.
        # These windows can still tell us about the room.
        overlap = agent_share >= ECHO_SHARE
        if not (overlap and cause and cause["key"] in LINE_TRIP):
            self._note_the_room(tick, cause)
        self._line_modes(tick, cause if not overlap else None, loss)
        if self._turn_knobs:
            self._room_modes(tick, raw)
        self._ask(tick, raw, caller_only, overlap, caller_reverb)
        for decision in tick.decisions:
            self._record(decision)
        return tick

    def _note_the_room(self, tick: Tick, cause: dict | None) -> None:
        # Tell the agent about each cause once per rough patch, however often the
        # lead changes between them. A cause under the good band is not worth a
        # note: Tyto 1.2 reads the silence between sentences as a little packet loss.
        scores = tick.scores
        key = cause["key"] if cause and scores.risk_score >= COMPOSITE_CLEAR else None
        if key is None:
            self._room_clear += 1
            if self._room_key is not None and self._room_clear >= ROOM_RELEASE:
                self._room_key, self._room = None, ""
                self._noted.clear()
                tick.notes.append(CLEAN_NOTE)
        else:
            self._room_clear = 0
            if key != self._room_key:
                self._room_key, self._room = key, room_state_summary(scores, cause=cause)
                if key not in self._noted:
                    self._noted.add(key)
                    tick.notes.append(self._room)
        tick.room = self._room

    def _room_modes(self, tick: Tick, raw: Scores) -> None:
        # Busy room: at once. Quiet again: after a calm stretch.
        scores = tick.scores
        first = len(tick.decisions)
        # Residual risk from an earlier echo plus a fan can look like a noisy
        # room. Require agreement now and in another recent reading.
        noisy = [r for r in self._recent if r.raw.noise >= NOISY_TRIP and r.raw.risk_score >= NOISE_AGREE]
        confirmed = len(noisy) >= 2 and noisy[-1] is self._recent[-1]
        # A cut, or room noise plus elevated raw risk, supports weaker voices.
        # Neither can activate the mode on its own.
        cut = self._background_cut is not None and self._voices_recur()
        mixed = (scores.noise >= THRESHOLDS["interfering_speech"][1]
                 and sum(r.raw.risk_score >= NOISE_AGREE for r in self._recent) >= 2)
        voices = busy_voices(scores, corroborated=cut or mixed)
        wanted = pick_vad_profile(scores, noise_confirmed=confirmed, corroborated=cut or mixed)
        calm = all(getattr(scores, k) < PATIENT_CLEAR and getattr(raw, k) < NOISY_TRIP for k in NOISY_KEYS)
        self._calm = self._calm + 1 if calm else 0
        if wanted == "patient" and self._profile == "eager":
            self._profile, tick.profile_changed = "patient", True
            top = "interfering_speech" if voices else "noise"
            what = f"{ROOM_WORDS[top]} around you ({getattr(scores, top):.2f})"
            if voices and cut:
                what = f"Other voices ({scores.interfering_speech:.2f}) during a cut-off reply"
            tick.notes.append(PATIENT_NOTE)
            tick.decisions.append(Decision("barge_in", "Wait for four words", f"{what}. A short burst of speech will no longer interrupt the agent.", on=True))
        elif self._profile == "patient" and self._calm >= PATIENT_RELEASE:
            self._profile, tick.profile_changed = "eager", True
            tick.decisions.append(Decision("barge_in", "Restore interruption settings", "The room is quiet again.", on=False))
        tick.profile = self._profile
        # Other voices keep a turn open after the caller has stopped: Flux hears
        # speech and waits. So the turn ends when the caller's own voice stops (VAD
        # Voice Focus). Not on a line that drops out, where a gap is not an end.
        if self._profile == "patient" and voices and not self._line_bad and not self._fast_end:
            self._fast_end = True
            # Keep the four-word rule last in the list of active modes.
            tick.decisions.insert(
                first,
                Decision("turn_end", "Listen for your pause", "Other voices can keep a turn open. The agent waits for your voice to pause.", on=True),
            )
        elif self._fast_end and (self._profile == "eager" or self._line_bad):
            self._fast_end = False
            why = "The line is dropping out: a gap is not the end of your turn." if self._line_bad else "The room is quiet again."
            tick.decisions.append(Decision("turn_end", "Normal end of turn", why, on=False))

    def _line_modes(self, tick: Tick, cause: dict | None, loss: bool) -> None:
        # The line has to be the strongest cause: a loud event in a noisy room
        # pushes packet loss over the trip level for a few seconds too.
        scores = tick.scores
        leads = cause["key"] if cause else None
        # Not before the caller's first word: the opening seconds of a call read as
        # packet loss on their own, and nothing can be lost until someone speaks.
        tripped = (self._heard and scores.risk_score >= COMPOSITE_CLEAR
                   and leads in LINE_TRIP and getattr(scores, leads) >= LINE_TRIP[leads])
        calm = all(getattr(scores, k) < v for k, v in LINE_CLEAR.items())
        self._line_calm = self._line_calm + 1 if calm else 0
        self._line_hot = self._line_hot + 1 if tripped else 0
        if (loss or self._line_hot >= LINE_PERSIST) and not self._line_bad:
            self._line_bad = True
            if not self._turn_knobs:
                return
            tick.notes.append(BRIEF_NOTE)
            what = f"The line is dropping out ({scores.packet_loss:.2f})"
            tick.decisions += [
                Decision("brief", "Speak slower and shorter", f"{what}: less is lost when a word goes missing.", on=True),
                Decision("wait", "Wait longer for you", f"{what}: a gap is not taken as the end of your turn.", on=True),
            ]
        elif self._line_bad and self._line_calm >= LINE_RELEASE:
            self._line_bad = False
            if not self._turn_knobs:
                return
            tick.notes.append(STABLE_NOTE)
            tick.decisions += [
                Decision("brief", "Normal speaking pace", "The line is stable again.", on=False),
                Decision("wait", "Normal reply timing", "The line is stable again.", on=False),
            ]

    def _ask(self, tick: Tick, raw: Scores, caller_only: bool, overlap: bool, caller_reverb: bool) -> None:
        scores = tick.scores
        if scores.risk_score < COMPOSITE_CLEAR:
            self._cleared_since_nudge = True
        if self._channel_offered:
            return
        # Distance and level need a fresh caller sample. Do not act on a
        # stale median just because the ask cooldown ended during silence.
        # Judge the caller's volume only when we can single out their voice.
        fresh = (caller_only and raw.speaker_loudness > QUIET_FLOOR
                 and max(raw.interfering_speech, scores.interfering_speech) <= THRESHOLDS["interfering_speech"][1])
        if fresh:
            self._voice.append((raw.speaker_loudness, raw.speaker_reverb))
        can_ask_closer = caller_reverb and "closer" not in self._asked_voice
        nudge = self._monitor.evaluate(scores, allow_reverb=can_ask_closer)
        if nudge and nudge.key == "packet_loss" and (overlap or not self._heard):
            return
        if not self._may_ask():
            return
        if nudge:
            title, why = {
                "interfering_speech": ("Ask for fewer voices", "Other voices can be mistaken for your answer."),
                "speaker_reverb": ("Ask you to move closer", "Reflections can blur the ends of your words."),
                "noise": ("Ask for a quieter spot", "Background sounds can cover your words."),
                "packet_loss": ("Check the connection", "Gaps in the audio can hide a word or a digit."),
            }[nudge.key]
            decision = Decision("ask", title, why, say=nudge.text)
        elif fresh and len(self._voice) == QUIET_WINDOWS:
            loud = statistics.median(v[0] for v in self._voice)
            reverb = statistics.median(v[1] for v in self._voice)
            if can_ask_closer and reverb >= FAR_ABOVE:
                decision = Decision("closer", "Ask you to come closer", f"Your voice lingers between words. Moving closer can reduce reverb ({reverb:.2f}).", say=COME_CLOSER_LINE)
            elif loud < QUIET_BELOW and "speak_up" not in self._asked_voice:
                decision = Decision("speak_up", "Ask you to speak up", f"Your voice is very quiet on the line ({loud:.2f}).", say=SPEAK_UP_LINE)
            else:
                return
        else:
            return

        if self._asks >= MAX_ASKS:
            self._channel_offered = True
            tick.notes.append(CHANNEL_NOTE)
            decision = Decision("channel", "Offer another channel", "Two requests did not help. Offer a text link or callback.", say=CHANNEL_LINE)
        elif nudge:
            tick.nudge = nudge
            if nudge.key == "speaker_reverb":
                self._asked_voice.add("closer")
        else:
            self._asked_voice.add(decision.key)
        tick.decisions.append(decision)
        self._asked()

    def _may_ask(self) -> bool:
        if self._last_nudge is None:
            return True
        wait = NUDGE_REARM if self._cleared_since_nudge else NUDGE_COOLDOWN
        return self._clock() - self._last_nudge >= wait

    def _asked(self) -> None:
        self._asks += 1
        self._last_nudge = self._clock()
        self._cleared_since_nudge = False

    # -- the caller's turns ------------------------------------------------------- #

    def turn_started(self) -> None:
        self._heard = True
        self._turn_loss = 0.0
        self._turn_open, self._turn_bad = self.acting, 0.0

    def turn_stopped(self) -> Decision | None:
        """How far to trust what the caller just said: None means as heard.

        ``repeat``: the transcript is not used, the agent asks again. Never twice
        in a row and at most MAX_REPEATS times a call, so a room that stays bad
        does not trap the caller. After that, ``confirm``: the transcript is used,
        but only after the agent has read it back.
        """
        risk, self._turn_open, self._turn_bad = self._turn_bad, False, 0.0
        loss, self._turn_loss = self._turn_loss, 0.0
        if not (risk or loss):
            self._last_turn = "trust"
            return None
        self._tainted = True
        reason = f"Packet loss reached {loss:.2f}" if loss else f"Risk was {risk:.2f}"
        if self._last_turn != "repeat" and self._repeats < MAX_REPEATS:
            self._repeats += 1
            self._last_turn = "repeat"
            decision = Decision("repeat", "Ask you to repeat", f"{reason} while you spoke. The agent asks again.")
        else:
            self._last_turn = "confirm"
            decision = Decision("confirm", "Read it back first", f"{reason} while you spoke. The agent confirms before acting.")
        self._record(decision)
        return decision

    def commit_check(self) -> tuple[str, Decision | None]:
        """May the agent commit what it collected (the card update)?

        ``ok``; ``hold``: read the details back and try again; ``link``: stop
        trying by voice and finish over another channel.
        """
        if not self.acting:
            return "ok", None
        risk = self._smoothed.risk_score if self._smoothed else 0.0
        if risk >= HOLD_RISK:
            reason = f"risk is {risk:.2f}"
        elif self._last_turn != "trust":
            reason = "your last answer came through bad audio"
        elif self._tainted:
            reason = "a detail was taken on bad audio"
        else:
            self._holds = 0
            return "ok", None
        self._tainted = False  # the read-back that follows covers it
        self._holds += 1
        if self._holds == 1:
            decision = Decision("hold", "Hold the card update", f"Not saved: {reason}. The agent reads the details back first.")
            self._record(decision)
            return "hold", decision
        self._channel_offered = True
        decision = Decision("channel", "Finish by text link", f"Still not saved: {reason}. The update moves to a secure link.")
        self._record(decision)
        return "link", decision

    # -- after the call ----------------------------------------------------------- #

    def _record(self, decision: Decision) -> None:
        self.log.append({"t": round(self._clock() - self._started, 1), "key": decision.key, "title": decision.title, "on": decision.on})

    def summary(self) -> dict:
        return {**summarize(self.risks, self.causes), "decisions": self.log}


_CALM = Scores(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def summarize(risks: list[float], causes: dict[str, int]) -> dict:
    """The call in a few numbers, and where it goes next. Same rule as the browser's ``summarize()``."""
    n = max(1, len(risks))
    degraded = sum(r >= DEGRADED_THRESHOLD for r in risks) / n
    dominant = max(causes.items(), key=lambda kv: kv[1])[0] if causes else None
    flagged = degraded >= FLAG_FRACTION
    return {
        "windows": len(risks),
        "mean_risk": sum(risks) / n,
        "degraded_fraction": degraded,
        "dominant": dominant,
        "flagged": flagged,
        # Routing: a flagged call goes to QA, and its audio is not good enough to
        # train or evaluate a speech model on.
        "route": "qa_review" if flagged else "none",
        "training": "excluded" if flagged else "eligible",
    }
