"""The speech-to-speech agent: one model that listens and speaks at the same time.

``CleanLiveLLM`` is OpenAI's live model (``gpt-live-1.1``) with ai-coustics Quail
Voice Focus in front of it. The model owns the conversation: it decides when the
caller is done, when to answer and when to stop talking. There is no transcriber,
no turn detector and no barge-in gate for Tyto to move, so what is left is:

    clean      Quail on the audio the model hears: the room never reaches it
    tell       a note appended to the model's instructions mid-call
    speak      a line the model says aloud, in its own words
    the tool   update_card runs here, so the policy can still hold it

The enhancement happens inside the service, on the bytes on their way to OpenAI.
The frames in the pipeline stay raw, so Tyto keeps scoring the real microphone
and the recording keeps what the caller's room sounded like.

The model reports what it heard as timed transcript fragments, a little after the
audio. ``on_caller`` passes them on with how long ago each one was spoken, so the
page can draw the caller's turns where they happened:

    on_caller(service, "start", "", ago)       the caller began to speak
    on_caller(service, "words", text, ago)     the turn so far
    on_caller(service, "stop", text, ago)      the turn is over (0.8 s without a word)

Relies on private names of Pipecat 1.16.0's ``OpenAILiveLLMService``.
"""

from __future__ import annotations

from loguru import logger

from pipecat.audio.filters.aic_filter import AICFilter
from pipecat.frames.frames import CancelFrame, EndFrame, FilterEnableFrame, InputAudioRawFrame, StartFrame
from pipecat.services.openai.live import events
from pipecat.services.openai.live.llm import OpenAILiveLLMService
from pipecat.services.openai.responses.llm import OpenAIResponsesLLMService

from .brain import Decision
from .clean import QUAIL_MODEL

LIVE_MODEL = "gpt-live-1.1"
LIVE_VOICE = "marin"
# The live model cannot call tools itself: it hands the card update to this one.
TOOLS_MODEL = "gpt-5.4-mini"
# The model stamps a fragment about this much later than the speech it covers:
# measured against VAD Voice Focus on clean speech (0.43 to 0.56 s over four turns).
STAMP_LAG = 0.5

# What the model is told when the caller's turn was spoken on bad audio. It has
# heard the audio already, so unlike the cascaded agent's trust gate this cannot
# withhold the words: it can only tell the model not to use them.
TRUST_NOTES = {
    "repeat": (
        "Audio note: the caller's audio was too bad during what they just said. Do not use "
        "what you think you heard. Tell them in one short sentence that you did not catch "
        "that, and ask them to say it again."
    ),
    "confirm": (
        "Audio note: the audio was poor during what the caller just said. Read back what "
        "you understood and get a clear yes before acting on it."
    ),
}


def trust_note(decision: Decision) -> str:
    return TRUST_NOTES["repeat" if decision.key == "repeat" else "confirm"]


class CleanLiveLLM(OpenAILiveLLMService):
    def __init__(self, *, license_key: str, tools_instruction: str, model_id: str = QUAIL_MODEL, **kwargs):
        super().__init__(
            delegation=OpenAILiveLLMService.ResponsesDelegation(
                settings=OpenAIResponsesLLMService.Settings(model=TOOLS_MODEL, system_instruction=tools_instruction),
            ),
            **kwargs,
        )
        self._enhancer = AICFilter(license_key=license_key, model_id=model_id)
        self.cleaning = False
        # Audio sent on this session, in ms: the timeline the transcript fragments are on.
        self._heard_ms = 0.0
        self._fragment: events.TranscriptDeltaEvent | None = None
        self._register_event_handler("on_caller", sync=True)

    async def start(self, frame: StartFrame):
        await super().start(frame)
        try:
            await self._enhancer.start(frame.audio_in_sample_rate)
            await self._apply()
        except Exception as e:  # the call goes on with raw audio
            logger.error(f"{self}: enhancement is off for this call: {e}")

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._enhancer.stop()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._enhancer.stop()

    async def set_cleaning(self, on: bool) -> None:
        """Enhance from now on, or pass the microphone through again."""
        self.cleaning = on
        await self._apply()

    async def _apply(self) -> None:
        # The model keeps running in bypass, so switching it in mid-call is seamless.
        await self._enhancer.process_frame(FilterEnableFrame(enable=self.cleaning))

    async def tell(self, text: str) -> None:
        """Add a note to the model's instructions. It follows it from its next reply."""
        if self._session_started:
            await self.send_client_event(events.SessionInstructionsAppendEvent(delegation_id=None, content=text))

    async def speak(self, text: str) -> None:
        """Have the model say this, in its own words."""
        if self._session_started:
            await self._send_context_append(None, text, spoken=True)

    # -- the audio the model hears ------------------------------------------------ #

    async def _send_user_audio(self, frame: InputAudioRawFrame):
        if not self._session_started:
            return await super()._send_user_audio(frame)
        audio = await self._enhancer.filter(frame.audio)
        if not audio:  # the enhancer is still filling a block
            return
        self._heard_ms += len(audio) / (2 * frame.num_channels * frame.sample_rate) * 1000
        heard = InputAudioRawFrame(audio=audio, sample_rate=frame.sample_rate, num_channels=frame.num_channels)
        await super()._send_user_audio(heard)

    async def _handle_evt_session_started(self, evt: events.SessionStartedEvent):
        self._heard_ms = 0.0
        await super()._handle_evt_session_started(evt)

    # -- what the model heard, and when ------------------------------------------- #

    def _said(self) -> str:
        # A turn that resumes after a pause starts with the pause's punctuation.
        return self._user_turn.text.strip().lstrip(".,;:!? ")

    def _ago(self, ms: int | None) -> float:
        """Seconds since this point of the session's timeline went out as audio."""
        return 0.0 if ms is None else round(max(0.0, self._heard_ms - ms) / 1000 + STAMP_LAG, 2)

    async def _handle_evt_transcript_delta(self, evt: events.TranscriptDeltaEvent):
        if evt.role != "user" or not evt.delta:
            return await super()._handle_evt_transcript_delta(evt)
        self._fragment = evt
        await super()._handle_evt_transcript_delta(evt)
        if self._user_turn.open and self._said():
            await self._call_event_handler("on_caller", "words", self._said(), self._ago(evt.end_ms))

    async def _open_turn(self, role: str):
        if role == "user":
            start = self._fragment.start_ms if self._fragment else None
            await self._call_event_handler("on_caller", "start", "", self._ago(start))
        await super()._open_turn(role)

    async def _end_turn(self, role: str):
        was_open, text = self._user_turn.open, self._said()
        await super()._end_turn(role)
        if role == "user" and was_open:
            end = self._fragment.end_ms if self._fragment else None
            await self._call_event_handler("on_caller", "stop", text, self._ago(end))
