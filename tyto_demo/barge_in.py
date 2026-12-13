"""Barge-in sensitivity: does this speech stop the agent mid-reply?

Deepgram Flux proposes a user turn whenever it hears speech on the caller's
line. By default every proposal interrupts the agent, so a voice behind the
caller cuts it off: a false barge-in. This strategy resolves the proposals
itself, with one knob, ``min_words``:

    0   any speech stops the agent (eager, high sensitivity)
    n   while the agent is speaking, the caller has to say n words in one go
        (patient, low sensitivity); a shorter burst is ignored and dropped

Tyto moves the knob (``decision.BARGE_IN_WORDS``). The strategy reports what it
did through ``on_barge_in(strategy, outcome, text)``, where outcome is
"interrupted" (speech stopped the agent) or "ignored" (speech was held back and
the agent kept talking). Both are real events of this pipeline, not guesses.
``on_caller_text(strategy, text)`` carries the words of speech that has the
floor, for the screen; held speech is never shown.

``on_floor(strategy, event)`` follows the caller's speech for the turn-taking
strip: "start" (speech that has the floor began), "held" (speech began but has
to earn the floor), "let_in" (held speech earned it), "words" (another word was
heard) and "stop" (the speech ended).

``source`` picks what stops the agent. "flux" is everything above. "ms" or "vf"
hands the decision to an ai-coustics VAD (``voice.py``): while the agent has the
floor, speech stops it the moment that VAD hears a voice, before Flux has a
word, and speech the VAD does not hear is held and dropped whatever its length.
``min_words`` is not used then.

The agent "has the floor" while it speaks and for a few seconds after the
caller's turn ends, while its reply is on the way: a burst in that gap would
otherwise cancel the reply before a word of it is heard. At any other time
nothing is held: any speech opens a turn.
"""

from __future__ import annotations

import time

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
)
from pipecat.turns.user_start import ExternalUserTurnStartStrategy
from pipecat.utils.text.word_count import count_spoken_words

from tyto_demo.voice import VoiceFrame

# A shield that never saw its line start is dropped after this long.
SHIELD_TIMEOUT = 10.0
# How long after the caller's turn the agent's reply may take to become audible.
REPLY_WAIT = 5.0
# A VAD that went quiet this recently still vouches for the words Flux reports now.
VOICE_MEMORY = 1.0


class BargeInStrategy(ExternalUserTurnStartStrategy):
    def __init__(self, *, min_words: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.min_words = min_words
        self.text = ""  # what the current speech says so far
        self._bot_speaking = False
        self._reply_due = 0.0  # until then, a reply to the caller is on its way
        self._held = False  # speech is waiting for enough words
        self._caller_turn = False  # a turn we opened is still open
        # A shielded line (the nudge) cannot be interrupted at all.
        self._shield: str | None = None  # None | "armed" | "speaking"
        self._shield_at = 0.0
        self._register_event_handler("on_barge_in", sync=True)
        self._register_event_handler("on_caller_text", sync=True)
        self._register_event_handler("on_floor", sync=True)
        self._speech = False  # speech we announced with on_floor is still going
        self.source = "flux"  # what stops the agent: "flux" (words), or a VAD: "ms", "vf"
        self._voice = False  # the chosen VAD hears a voice right now
        self._voice_at = 0.0  # when it last did
        self._early = False  # the VAD gave this speech the floor before Flux had a word
        self._pass_next = False  # see let_next_in

    def let_next_in(self) -> None:
        """The next speech proposed is the caller going on: it gets the floor whatever its length."""
        self._pass_next = True

    def shield_next_line(self) -> None:
        """Nothing interrupts the next line the agent speaks."""
        self._shield, self._shield_at = "armed", time.monotonic()

    @property
    def _agent_has_floor(self) -> bool:
        return self._bot_speaking or time.monotonic() < self._reply_due

    @property
    def caller_has_floor(self) -> bool:
        """Speech that was let through is in progress."""
        return self._caller_turn

    @property
    def _must_earn(self) -> bool:
        """Speech that starts now has to earn the floor from the agent."""
        if self.source == "flux":
            return self.min_words > 0
        return not (self._voice or time.monotonic() - self._voice_at < VOICE_MEMORY)

    async def handle_user_turn_stopped(self):
        self._caller_turn = self._early = False
        await self._speech_stopped()
        self._reply_due = time.monotonic() + REPLY_WAIT

    @property
    def _shielded(self) -> bool:
        if self._shield == "armed" and time.monotonic() - self._shield_at > SHIELD_TIMEOUT:
            self._shield = None
        return self._shield is not None

    async def process_frame(self, frame: Frame):
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            self._reply_due = 0.0
            if self._shield == "armed":
                self._shield = "speaking"
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            if self._shield == "speaking":
                self._shield = None
            # The agent is done: whoever is still talking gets the floor.
            if self._held and not self._shielded:
                await self._open_turn(barge_in=False)
        elif isinstance(frame, VoiceFrame):
            if frame.model == self.source:
                await self._voice_changed(frame.on)
        elif isinstance(frame, ProposedUserStartedSpeakingFrame):
            self.text = ""
            passed, self._pass_next = self._pass_next, False
            if self._early and self._caller_turn:
                self._early = False  # Flux caught up with speech the VAD already let in
            elif passed and not self._shielded:
                await self._open_turn(barge_in=self._bot_speaking)
            elif self._shielded or (self._agent_has_floor and self._must_earn):
                self._held = self._speech = True
                await self._call_event_handler("on_floor", "held")
            else:
                await self._open_turn(barge_in=self._bot_speaking)
        elif isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame)):
            if self._speech and frame.text.strip() and frame.text != self.text:
                await self._call_event_handler("on_floor", "words")
            self.text = frame.text
            if self._held and not self._shielded:
                if not self._agent_has_floor:
                    await self._open_turn(barge_in=False)
                elif self.source == "flux" and count_spoken_words(frame.text) >= self.min_words:
                    await self._open_turn(barge_in=self._bot_speaking)
            if not self._held and frame.text.strip():
                await self._call_event_handler("on_caller_text", frame.text)
        elif isinstance(frame, ProposedUserStoppedSpeakingFrame):
            await self._speech_stopped()
            if self._held:
                # The burst ended before it earned the floor. Drop its words so
                # they are not answered as the caller's next turn.
                self._held = False
                await self.trigger_reset_aggregation()
                await self._call_event_handler("on_barge_in", "ignored", self.text)
        else:
            await super().process_frame(frame)  # a turn announced elsewhere

    async def _voice_changed(self, on: bool):
        self._voice = on
        self._voice_at = time.monotonic()
        if not on or self._shielded:
            return
        if self._held:
            await self._open_turn(barge_in=self._bot_speaking)
        elif self._bot_speaking and not self._caller_turn:
            self.text = ""
            self._early = True
            await self._open_turn(barge_in=True)

    async def _speech_stopped(self):
        if self._speech:
            self._speech = False
            await self._call_event_handler("on_floor", "stop")

    async def _open_turn(self, *, barge_in: bool):
        await self._call_event_handler("on_floor", "let_in" if self._held else "start")
        self._held, self._speech = False, True
        if barge_in:
            await self._call_event_handler("on_barge_in", "interrupted", self.text)
        self._caller_turn = True
        await self.report_user_turn_started()
