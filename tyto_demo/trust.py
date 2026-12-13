"""Keep a transcript the agent should not trust from reaching it as fact.

``TrustGate`` sits between the user aggregator and the LLM. When the caller's
turn ends, the aggregator sends the context on; this is the last point before
the LLM reads it. The gate asks the policy (``brain.turn_stopped``) how the
audio was while the caller spoke and, if it was bad, rewrites that one message:

    repeat    the words are withheld and the agent is told to ask again
    confirm   the words stay, with an order to read them back before acting
"""

from __future__ import annotations

from typing import Callable

from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from .brain import Decision


def rewrite(text: str, decision: Decision | None) -> str:
    """The caller's words as the agent is allowed to see them."""
    if decision is None:
        return text
    if decision.key == "repeat":
        # The words are withheld altogether: a model that can see them will use them.
        return (
            "[Audio note: the caller said something, but their audio was too bad to "
            "transcribe reliably, so you did not get the words. Do not guess. Tell them in "
            "one short sentence that you did not catch that, and ask them to say it again.]"
        )
    return (
        f"{text} [Audio note: the audio was poor while they said this. Read back what you "
        "understood and get a clear yes before acting on it.]"
    )


class TrustGate(FrameProcessor):
    def __init__(self, judge: Callable[[], Decision | None], on_decision: Callable[[Decision, str], None], **kwargs):
        super().__init__(**kwargs)
        self._judge = judge
        self._on_decision = on_decision
        self._judged: set[int] = set()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and not frame.speculation and direction is FrameDirection.DOWNSTREAM:
            messages = frame.context.messages
            last = messages[-1] if messages else None
            if last and last.get("role") == "user" and id(last) not in self._judged and isinstance(last.get("content"), str):
                self._judged.add(id(last))
                decision = self._judge()
                if decision:
                    heard = last["content"]
                    last["content"] = rewrite(heard, decision)
                    self._on_decision(decision, heard)
        await self.push_frame(frame, direction)
