"""Deepgram Flux with optional turn timing from a voice activity detector.

Flux receives the same incoming audio as Tyto. The ``end_from`` setting lets
Flux or a detector in ``voice.py`` decide when a turn ends. If the detector
ends the turn first, we hand over the words Flux has so far and skip them
when the final transcription arrives. Late words can still complete the turn.

With Flux in charge, ``quiet_cap`` limits how long background speech can hold
the turn open after Voice Focus stops detecting the caller. Zero disables it.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from loguru import logger

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.utils.time import time_now_iso8601

from tyto_demo.voice import VoiceFrame

# After the VAD hears quiet, Flux gets this long to deliver the last word.
QUIET_GRACE = 0.25
# New words this soon after a hand-over, with no new voice, are the turn's last
# word arriving late. Later ones are somebody else talking.
LATE_WORDS = 0.6


def words_after(transcript: str, given: int) -> str:
    """The turn's transcript without the first ``given`` words, already handed over."""
    return " ".join(transcript.split()[given:]) if given else transcript


class DemoFluxSTT(DeepgramFluxSTTService):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._end_from = "flux"  # who ends the caller's turn: "flux", or a VAD: "ms", "vf"
        self.quiet_cap = 1.5  # seconds of quiet from VAD Voice Focus that end any turn
        self._quiet = False  # the VAD in charge hears no voice right now
        self._quiet_timer: asyncio.Task | None = None
        self._given = 0  # words of Flux's current turn already handed over
        self._early = False  # the current Flux turn was ended on the VAD's word
        self._handed_at = 0.0  # when, if a late last word may still follow (0: it may not)
        # More from the caller after their turn was handed over: a late last word, or
        # they were only pausing. Fired just before the new turn is proposed.
        self._register_event_handler("on_caller_continues", sync=True)

    async def stop(self, frame: EndFrame):
        await self._cancel_quiet_timer()
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame):
        await self._cancel_quiet_timer()
        await super().cancel(frame)

    # -- end of turn on a VAD's word ------------------------------------------

    @property
    def end_from(self) -> str:
        return self._end_from

    @end_from.setter
    def end_from(self, source: str) -> None:
        if source == self._end_from:
            return
        # A pause reported by the previous detector cannot end the next turn.
        self._end_from = source
        self._quiet = False
        if self._quiet_timer is not None:
            self._quiet_timer.cancel()
            self._quiet_timer = None

    async def _cancel_quiet_timer(self):
        timer, self._quiet_timer = self._quiet_timer, None
        if timer is not None:
            await self.cancel_task(timer)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        # The VAD in charge: the one picked to end turns, else Voice Focus for the cap.
        if isinstance(frame, VoiceFrame) and frame.model == (self.end_from if self.end_from != "flux" else "vf"):
            source = self.end_from
            await self._cancel_quiet_timer()
            if source == self.end_from:
                self._quiet = not frame.on
                wait = QUIET_GRACE if source != "flux" else self.quiet_cap
                if self._quiet and wait > 0:
                    self._quiet_timer = self.create_task(self._end_turn_on_quiet(wait))
        await super().process_frame(frame, direction)

    async def _end_turn_on_quiet(self, wait: float) -> None:
        await asyncio.sleep(wait)
        self._quiet_timer = None
        transcript = self._turn_transcript
        if not (self._quiet and self._user_is_speaking and transcript):
            return
        logger.debug(f"{self}: the caller has been quiet for {wait:.2f} s, ending the turn before Flux does")
        await self._hand_over(transcript)
        self._handed_at = time.monotonic()

    async def _hand_over(self, transcript: str) -> None:
        """Give these words to the agent as a finished turn. Flux's own turn stays open."""
        self._given += len(transcript.split())
        self._early = True
        self._handed_at = 0.0
        self._user_is_speaking = False
        self._turn_transcript = ""
        self._clear_eager_end_of_turn()
        # Finalized, so the stop strategy does not wait for more text.
        await self.push_frame(
            TranscriptionFrame(transcript, self._user_id, time_now_iso8601(), self._turn_language, finalized=True)
        )
        await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)

    async def _more_words(self) -> bool:
        """Words arrived after a hand-over. True if they are the turn's late last word."""
        # One late word per turn: more words after that are a new turn, not a trickle.
        late = self._quiet and time.monotonic() - self._handed_at < LATE_WORDS
        if late or not self._quiet:  # the VAD vouches for them: the caller, not the room
            await self._call_event_handler("on_caller_continues")
        return late

    async def _handle_start_of_turn(self, transcript: str):
        self._given, self._early = 0, False
        await super()._handle_start_of_turn(transcript)

    async def _handle_update(self, transcript: str, data: dict[str, Any]):
        rest = words_after(transcript, self._given)
        if self._early:
            if not rest:  # nothing new since the turn was handed over
                return
            self._early = False
            late = await self._more_words()
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
            if late:
                # No new voice: Flux was late with the last word. Pass it on at once
                # rather than wait for Flux to end a turn that is already over.
                logger.debug(f"{self}: a late word after the turn was handed over")
                await self._hand_over(rest)
                return
            # The caller was only pausing, or someone else talks: a new turn.
            self._user_is_speaking = True
        await super()._handle_update(rest, data)

    async def _handle_end_of_turn(self, transcript: str, data: dict[str, Any]):
        rest, early = words_after(transcript, self._given), self._early
        self._given, self._early = 0, False
        if early and not rest:  # Flux agrees, late: the turn is already with the agent
            self._user_is_speaking = False
            self._turn_transcript = ""
            self._clear_eager_end_of_turn()
            return
        if early:  # new words arrived only with Flux's end of turn
            await self._more_words()
            self._user_is_speaking = True
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
        await super()._handle_end_of_turn(rest, data)
