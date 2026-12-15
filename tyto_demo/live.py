"""The speech-to-speech agent listens and speaks at the same time.

OpenAI's live model (``gpt-live-1.1``) receives the same incoming audio as Tyto.
It decides when the caller is done, when to answer and when to stop talking.
Tyto can influence the conversation through three actions.

    tell       a note appended to the model's instructions mid-call
    speak      a line the model says aloud, in its own words
    the tool   update_card runs here, so the policy can still hold it

The model reports what it heard as timed transcript fragments, a little after the
audio. ``on_caller`` passes them on with how long ago each one was spoken, so the
page can draw the caller's turns where they happened:

    on_caller(service, "start", "", ago)       the caller began to speak
    on_caller(service, "words", text, ago)     the turn so far
    on_caller(service, "stop", text, ago)      the turn is over (0.8 s without a word)

Relies on private names of Pipecat 1.16.0's ``OpenAILiveLLMService``.
"""

from __future__ import annotations

from pipecat.frames.frames import InputAudioRawFrame
from pipecat.services.openai.live import events
from pipecat.services.openai.live.llm import OpenAILiveLLMService
from pipecat.services.openai.responses.llm import OpenAIResponsesLLMService

from .brain import Decision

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


class DemoLiveLLM(OpenAILiveLLMService):
    def __init__(self, *, tools_instruction: str, **kwargs):
        super().__init__(
            delegation=OpenAILiveLLMService.ResponsesDelegation(
                settings=OpenAIResponsesLLMService.Settings(model=TOOLS_MODEL, system_instruction=tools_instruction),
            ),
            **kwargs,
        )
        # Audio sent on this session, in ms: the timeline the transcript fragments are on.
        self._heard_ms = 0.0
        self._fragment: events.TranscriptDeltaEvent | None = None
        self._register_event_handler("on_caller", sync=True)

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
        if self._session_started:
            self._heard_ms += frame.num_frames * 1000 / frame.sample_rate
        await super()._send_user_audio(frame)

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
