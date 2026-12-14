"""Clean the audio the transcriber hears, and nothing else.

``CleanFluxSTT`` is Deepgram Flux with ai-coustics Quail Voice Focus in front of
it. Quail keeps the main speaker and removes noise and other voices, so in a
busy room Flux stops transcribing, and proposing turns for, the people behind
the caller. Tyto turns it on and off (``brain.py``, the ``clean`` decision).

It can also end the caller's turn on a VAD's word instead of Flux's
(``end_from``: "flux", or "ms" / "vf" from ``voice.py``). When that VAD hears
the caller go quiet, the words Flux has so far are handed over as the turn and
the turn stop is proposed, without waiting for Flux's own end of turn. Flux
still finishes its turn later; what it repeats is left out, and anything new,
because the caller was only pausing, becomes the next turn.

Whoever ends the turn, there is a cap (``quiet_cap``, seconds, 0 for none): once
VAD Voice Focus has heard the caller quiet for that long, the turn is handed
over even if Flux still hears speech. Voices behind the caller otherwise keep a
turn open for many seconds after the caller has finished.

The enhancement happens inside the service, on the bytes on their way to
Deepgram. Tyto and the recorder keep the incoming audio, including any
rehearsal effects.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, AsyncGenerator

from loguru import logger

from pipecat.audio.filters.aic_filter import AICFilter
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    FilterEnableFrame,
    Frame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.utils.time import time_now_iso8601

from tyto_demo.voice import VoiceFrame

QUAIL_MODEL = "quail-vf-2.3-l-16khz"
# After the VAD hears quiet, Flux gets this long to deliver the last word.
QUIET_GRACE = 0.25
# New words this soon after a hand-over, with no new voice, are the turn's last
# word arriving late. Later ones are somebody else talking.
LATE_WORDS = 0.6


def words_after(transcript: str, given: int) -> str:
    """The turn's transcript without the first ``given`` words, already handed over."""
    return " ".join(transcript.split()[given:]) if given else transcript


class CleanFluxSTT(DeepgramFluxSTTService):
    def __init__(self, *, license_key: str, model_id: str = QUAIL_MODEL, **kwargs):
        super().__init__(**kwargs)
        self._enhancer = AICFilter(license_key=license_key, model_id=model_id)
        self.cleaning = False
        self.end_from = "flux"  # who ends the caller's turn: "flux", or a VAD: "ms", "vf"
        self.quiet_cap = 1.5  # seconds of quiet from VAD Voice Focus that end any turn
        self._quiet = False  # the VAD in charge hears no voice right now
        self._quiet_timer: asyncio.Task | None = None
        self._given = 0  # words of Flux's current turn already handed over
        self._early = False  # the current Flux turn was ended on the VAD's word
        self._handed_at = 0.0  # when, if a late last word may still follow (0: it may not)
        # More from the caller after their turn was handed over: a late last word, or
        # they were only pausing. Fired just before the new turn is proposed.
        self._register_event_handler("on_caller_continues", sync=True)

    async def start(self, frame: StartFrame):
        await super().start(frame)
        try:
            await self._enhancer.start(self.sample_rate)
            await self._apply()
        except Exception as e:  # the call goes on with raw audio
            logger.error(f"{self}: enhancement is off for this call: {e}")

    async def stop(self, frame: EndFrame):
        await self._cancel_quiet_timer()
        await super().stop(frame)
        await self._enhancer.stop()

    async def cancel(self, frame: CancelFrame):
        await self._cancel_quiet_timer()
        await super().cancel(frame)
        await self._enhancer.stop()

    async def set_cleaning(self, on: bool) -> None:
        """Enhance from now on, or pass the microphone through again."""
        self.cleaning = on
        await self._apply()

    async def _apply(self) -> None:
        # The model keeps running in bypass, so switching it in mid-call is seamless.
        await self._enhancer.process_frame(FilterEnableFrame(enable=self.cleaning))

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        audio = await self._enhancer.filter(audio)
        if not audio:  # the enhancer is still filling a block
            return
        async for frame in super().run_stt(audio):
            yield frame

    # -- end of turn on a VAD's word ------------------------------------------

    async def _cancel_quiet_timer(self):
        timer, self._quiet_timer = self._quiet_timer, None
        if timer is not None:
            await self.cancel_task(timer)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        # The VAD in charge: the one picked to end turns, else Voice Focus for the cap.
        if isinstance(frame, VoiceFrame) and frame.model == (self.end_from if self.end_from != "flux" else "vf"):
            self._quiet = not frame.on
            await self._cancel_quiet_timer()
            wait = QUIET_GRACE if self.end_from != "flux" else self.quiet_cap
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
