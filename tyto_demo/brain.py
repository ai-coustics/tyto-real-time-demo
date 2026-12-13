"""The per-call Tyto policy: one raw score in, what the agent should do out.

``decision.py`` answers "what does this reading mean?". This module adds the
state a live call needs on top of it: smoothing, hold times so the agent does
not flap between modes, and pacing so it does not nag. Pure Python, no Pipecat,
so every rule here is unit tested (``tests/test_brain.py``).

Every decision the agent makes about the audio comes out of this module as a
``Decision``. ``bot.py`` only carries them out:

    modes (on, then off again)
      clean      enhance the audio the transcriber hears       noise or voices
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
      confirm    use the transcript only after a read-back     bad audio, already asked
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
    COMPOSITE_CLEAR,
    COMPOSITE_NUDGE,
    NOISY_KEYS,
    NOISY_TRIP,
    NUDGE_THRESHOLD_DEFAULT,
    NUDGE_THRESHOLD_MAX,
    NUDGE_THRESHOLD_MIN,
    EnvMonitor,
    Nudge,
    Scores,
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
LINE_TRIP = {"packet_loss": 0.45, "codec_degradation": 0.70}
LINE_CLEAR = {"packet_loss": 0.30, "codec_degradation": 0.60}
LINE_PERSIST = 2  # scores in a row before the line modes start: a loud second can lead once
LINE_RELEASE = 5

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
# silent room. The room itself is still heard: a window with noise or other
# voices over the trip level is scored whoever is talking.
ECHO_SHARE = 0.3

# A caller turn is not trusted when a window scored while they spoke was in the
# bad band. The smoothed risk has to agree, so one stray spike does not count.
# What happens next depends on whether cleaning can help. Noise and other voices
# are removed before the transcriber once cleaning is on, so those words are
# kept and read back. Words lost to dropouts are gone: the caller is asked again.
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
SPEAK_UP_LINE = "Sorry, you are very quiet on my end. Could you speak up or move closer to the microphone?"
COME_CLOSER_LINE = "Sorry, you sound far from the microphone. Could you move closer, or come off speakerphone?"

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


class TytoBrain:
    def __init__(
        self,
        nudge_threshold: float = NUDGE_THRESHOLD_DEFAULT,
        clock: Callable[[], float] = time.monotonic,
        speech_to_speech: bool = False,
    ):
        # A speech-to-speech model hears the audio itself and ends turns itself:
        # cleaning is worded for it, and there is no turn end to move.
        self._hears = "the model" if speech_to_speech else "speech-to-text"
        self._turn_knobs = not speech_to_speech
        self._clock = clock
        self._started = clock()
        self._monitor = EnvMonitor(min_persist=1, threshold=nudge_threshold)
        self._smoothed: Scores | None = None
        # room modes
        self._profile = "eager"
        self._fast_end = False  # the caller's turn ends on their own voice (busy room)
        self._calm = 0  # scores in a row that would pick "eager"
        # line modes
        self._line_bad = False
        self._line_hot = 0
        self._heard = False  # the caller has said something on this call
        self._line_calm = 0
        # notes for the agent
        self._room_key: str | None = None
        self._room = ""
        self._room_clear = 0
        self._noted: set[str] = set()  # causes the agent has been told about
        # asking the caller
        self._last_nudge: float | None = None
        self._cleared_since_nudge = False
        self._asks = 0
        self._channel_offered = False
        self._voice: deque[tuple[float, float]] = deque(maxlen=QUIET_WINDOWS)  # (loudness, reverb) while they spoke
        self._asked_voice: set[str] = set()
        # trusting the caller's turns
        self._turn_open = False
        self._turn_bad = 0.0  # worst risk scored while they spoke
        self._turn_cleaned = True  # every bad window of the turn was a room problem, with cleaning on
        self._last_turn = "trust"
        self._repeats = 0
        self._tainted = False  # a detail was taken on a turn that was not trusted
        self._holds = 0
        # For the call summary.
        self.risks: list[float] = []
        self.causes: Counter[str] = Counter()
        self.log: list[dict] = []

    @property
    def nudge_threshold(self) -> float:
        return self._monitor.threshold

    @nudge_threshold.setter
    def nudge_threshold(self, value: float) -> None:
        self._monitor.threshold = min(NUDGE_THRESHOLD_MAX, max(NUDGE_THRESHOLD_MIN, value))

    @property
    def line_bad(self) -> bool:
        return self._line_bad

    # -- one Tyto score ----------------------------------------------------------- #

    def on_scores(self, raw: Scores, *, agent_share: float = 0.0, caller_spoke: bool = False) -> Tick:
        """``agent_share`` is how much of the scored window the agent talked through;
        ``caller_spoke`` whether the caller had the floor since the last score."""
        self._heard = self._heard or caller_spoke
        room = max(raw.noise, raw.interfering_speech) >= NOISY_TRIP
        if agent_share >= ECHO_SHARE and not caller_spoke and not room:
            return Tick(scores=self._smoothed or _CALM, room=self._room, profile=self._profile, skipped=True)

        # The average starts from silence, so the very first score cannot act on
        # its own either: Tyto 1.2 throws single-second spikes on calm audio.
        scores = self._smoothed = raw.ema(self._smoothed or _CALM)
        cause = strongest_cause(scores)
        self.risks.append(scores.risk_score)
        if cause:
            self.causes[cause["key"]] += 1
        tick = Tick(scores=scores, room=self._room, profile=self._profile)

        if (self._turn_open or caller_spoke) and raw.risk_score >= TURN_BAD_RISK and scores.risk_score >= TURN_AGREE:
            self._turn_bad = max(self._turn_bad, raw.risk_score)
            turn_was_bad = True
        else:
            turn_was_bad = False

        self._note_the_room(tick, cause)
        self._room_modes(tick)
        self._line_modes(tick, cause)
        if turn_was_bad:
            # what hit this second, not the average: one dropout is enough to lose a word
            hit = strongest_cause(raw)
            if not (self._profile == "patient" and not self._line_bad and hit and hit["key"] in NOISY_KEYS):
                self._turn_cleaned = False
        self._ask(tick, raw, caller_spoke)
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
                self._room_key, self._room = key, room_state_summary(scores)
                if key not in self._noted:
                    self._noted.add(key)
                    tick.notes.append(self._room)
        tick.room = self._room

    def _room_modes(self, tick: Tick) -> None:
        # Busy room: at once. Quiet again: after a calm stretch.
        scores = tick.scores
        first = len(tick.decisions)
        wanted = pick_vad_profile(scores)
        calm = all(getattr(scores, k) < PATIENT_CLEAR for k in NOISY_KEYS)
        self._calm = self._calm + 1 if calm else 0
        if wanted == "patient" and self._profile == "eager":
            self._profile, tick.profile_changed = "patient", True
            tick.notes.append(PATIENT_NOTE)
            top = max(NOISY_KEYS, key=lambda k: getattr(scores, k))
            what = f"{ROOM_WORDS[top]} around you ({getattr(scores, top):.2f})"
            tick.decisions += [
                Decision("clean", "Clean your audio", f"{what}: {self._hears} now hears your voice only.", on=True),
                Decision("barge_in", "Ignore background speech", f"{what}: a few words behind you no longer stop the agent.", on=True),
            ]
        elif self._profile == "patient" and self._calm >= PATIENT_RELEASE:
            self._profile, tick.profile_changed = "eager", True
            tick.decisions += [
                Decision("clean", "Back to your raw audio", "The room is quiet again.", on=False),
                Decision("barge_in", "Any speech interrupts again", "The room is quiet again.", on=False),
            ]
        tick.profile = self._profile
        # Other voices keep a turn open after the caller has stopped: Flux hears
        # speech and waits. So the turn ends when the caller's own voice stops (VAD
        # Voice Focus). Not on a line that drops out, where a gap is not an end.
        voices = scores.interfering_speech >= NOISY_TRIP
        if self._turn_knobs and self._profile == "patient" and voices and not self._line_bad and not self._fast_end:
            self._fast_end = True
            # Listed before the two above, so the barge-in gate stays the headline.
            tick.decisions.insert(
                first,
                Decision("turn_end", "End your turn on your voice", f"Other voices around you ({scores.interfering_speech:.2f}): your turn ends when you stop, not when they do.", on=True),
            )
        elif self._fast_end and (self._profile == "eager" or self._line_bad):
            self._fast_end = False
            why = "The line is dropping out: a gap is not the end of your turn." if self._line_bad else "The room is quiet again."
            tick.decisions.append(Decision("turn_end", "Normal end of turn", why, on=False))

    def _line_modes(self, tick: Tick, cause: dict | None) -> None:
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
        if self._line_hot >= LINE_PERSIST and not self._line_bad:
            self._line_bad = True
            tick.notes.append(BRIEF_NOTE)
            what = f"The line is dropping out ({scores.packet_loss:.2f})"
            tick.decisions += [
                Decision("brief", "Speak slower and shorter", f"{what}: less is lost when a word goes missing.", on=True),
                Decision("wait", "Wait longer for you", f"{what}: a gap is not taken as the end of your turn.", on=True),
            ]
        elif self._line_bad and self._line_calm >= LINE_RELEASE:
            self._line_bad = False
            tick.notes.append(STABLE_NOTE)
            tick.decisions += [
                Decision("brief", "Normal speaking pace", "The line is stable again.", on=False),
                Decision("wait", "Normal reply timing", "The line is stable again.", on=False),
            ]

    def _ask(self, tick: Tick, raw: Scores, caller_spoke: bool) -> None:
        scores = tick.scores
        if scores.risk_score < COMPOSITE_CLEAR:
            self._cleared_since_nudge = True
        if self._channel_offered:
            return
        # The gate is decision.py's, the pacing is ours.
        nudge = self._monitor.evaluate(scores)
        if nudge and self._may_ask():
            if self._asks >= MAX_ASKS:
                self._channel_offered = True
                tick.notes.append(CHANNEL_NOTE)
                tick.decisions.append(
                    Decision("channel", "Offer another channel", f"Asking {self._asks} times did not help: a text link or a callback instead.", say=CHANNEL_LINE)
                )
            else:
                tick.nudge = nudge
                tick.decisions.append(
                    Decision("ask", "Ask you to fix it", f"{nudge.label} is {nudge.value:.2f}: the one thing you can change.", say=nudge.text)
                )
            self._asked()
            if nudge.key == "speaker_reverb":
                self._asked_voice.add("closer")
            return
        # How the caller's own voice arrives does not move the risk score much,
        # so it has its own rule: a run of windows in which they spoke.
        if caller_spoke and raw.speaker_loudness > QUIET_FLOOR:
            self._voice.append((raw.speaker_loudness, raw.speaker_reverb))
        if len(self._voice) < QUIET_WINDOWS or not self._may_ask():
            return
        loud = statistics.median(v[0] for v in self._voice)
        reverb = statistics.median(v[1] for v in self._voice)
        if reverb >= FAR_ABOVE and "closer" not in self._asked_voice:
            decision = Decision("closer", "Ask you to come closer", f"You sound far from the microphone (reverb {reverb:.2f}).", say=COME_CLOSER_LINE)
        elif loud < QUIET_BELOW and "speak_up" not in self._asked_voice:
            decision = Decision("speak_up", "Ask you to speak up", f"Your voice is very quiet on the line ({loud:.2f}).", say=SPEAK_UP_LINE)
        else:
            return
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
        self._turn_open, self._turn_bad, self._turn_cleaned = True, 0.0, True

    def turn_stopped(self) -> Decision | None:
        """How far to trust what the caller just said: None means as heard.

        ``repeat``: the transcript is not used, the agent asks again. Never twice
        in a row and at most MAX_REPEATS times a call, so a room that stays bad
        does not trap the caller. After that, ``confirm``: the transcript is used,
        but only after the agent has read it back.
        """
        risk, self._turn_open, self._turn_bad = self._turn_bad, False, 0.0
        cleaned, self._turn_cleaned = self._turn_cleaned, True
        if not risk:
            self._last_turn = "trust"
            return None
        self._tainted = True
        if cleaned:
            self._last_turn = "confirm"
            decision = Decision("confirm", "Read it back first", f"Risk was {risk:.2f} while you spoke, on cleaned audio: the agent confirms before acting.")
        elif self._last_turn != "repeat" and self._repeats < MAX_REPEATS:
            self._repeats += 1
            self._last_turn = "repeat"
            decision = Decision("repeat", "Ask you to repeat", f"Risk was {risk:.2f} while you spoke: the transcript is not used.")
        else:
            self._last_turn = "confirm"
            decision = Decision("confirm", "Read it back first", f"Risk was {risk:.2f} while you spoke: the agent confirms before acting.")
        self._record(decision)
        return decision

    def commit_check(self) -> tuple[str, Decision | None]:
        """May the agent commit what it collected (the card update)?

        ``ok``; ``hold``: read the details back and try again; ``link``: stop
        trying by voice and finish over another channel.
        """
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
