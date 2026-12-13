"""Barge-in sensitivity: which speech stops the agent, which is held back."""

import pytest

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
)
from pipecat.utils.asyncio.task_manager import TaskManager

from tyto_demo.barge_in import BargeInStrategy
from tyto_demo.voice import VoiceFrame

pytestmark = pytest.mark.anyio  # anyio ships with FastAPI, so no extra test plugin


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Rig:
    """A strategy with its events recorded, as the user aggregator would wire it."""

    def __init__(self, min_words: int):
        self.strategy = BargeInStrategy(min_words=min_words)
        self.turns = 0
        self.resets = 0
        self.events: list[str] = []
        self.shown: list[str] = []
        self.floor: list[str] = []

        @self.strategy.event_handler("on_floor")
        async def floor(strategy, event):
            self.floor.append(event)

        @self.strategy.event_handler("on_user_turn_started")
        async def started(strategy, params):
            self.turns += 1
            await strategy.handle_user_turn_started()

        @self.strategy.event_handler("on_reset_aggregation")
        async def reset(strategy):
            self.resets += 1

        @self.strategy.event_handler("on_barge_in")
        async def barge_in(strategy, outcome, text):
            self.events.append(outcome)

        @self.strategy.event_handler("on_caller_text")
        async def caller_text(strategy, text):
            self.shown.append(text)

    async def setup(self):
        manager = TaskManager()
        await super(BargeInStrategy, self.strategy).setup(type("Setup", (), {"task_manager": manager})())
        return self

    async def feed(self, *frames):
        for frame in frames:
            await self.strategy.process_frame(frame)

    async def say(self, text: str, *, ends: bool = True):
        """One burst of speech on the caller's line, as Flux reports it."""
        words = text.split()
        await self.feed(ProposedUserStartedSpeakingFrame())
        for i in range(1, len(words) + 1):
            await self.feed(InterimTranscriptionFrame(" ".join(words[:i]), "caller", "now"))
        if ends:
            await self.feed(TranscriptionFrame(text, "caller", "now"), ProposedUserStoppedSpeakingFrame())


@pytest.fixture
def rig():
    async def make(min_words: int) -> Rig:
        return await Rig(min_words).setup()

    return make


async def test_eager_any_speech_stops_the_agent(rig):
    r = await rig(0)
    await r.feed(BotStartedSpeakingFrame())
    await r.say("yeah")
    assert r.turns == 1 and r.events == ["interrupted"]


async def test_patient_ignores_a_short_burst_and_drops_its_words(rig):
    r = await rig(4)
    await r.feed(BotStartedSpeakingFrame())
    await r.say("two coffees please")
    assert r.turns == 0 and r.events == ["ignored"]
    assert r.resets == 1  # the words never reach the agent
    assert r.shown == []  # nor the screen


async def test_patient_lets_the_caller_in_once_they_say_enough(rig):
    r = await rig(4)
    await r.feed(BotStartedSpeakingFrame())
    await r.say("wait I gave you the wrong number")
    assert r.turns == 1 and r.events == ["interrupted"]
    assert r.shown[0] == "wait I gave you"  # shown from the word that earned the floor


async def test_nothing_is_held_while_the_agent_is_quiet(rig):
    r = await rig(4)
    await r.say("hi")
    assert r.turns == 1 and r.events == []  # a normal turn, not a barge-in


async def test_held_speech_gets_the_floor_when_the_agent_finishes(rig):
    r = await rig(4)
    await r.feed(BotStartedSpeakingFrame())
    await r.say("my name", ends=False)
    assert r.turns == 0
    await r.feed(BotStoppedSpeakingFrame())
    assert r.turns == 1 and r.events == []


async def test_patient_also_protects_a_reply_that_is_on_its_way(rig):
    r = await rig(4)
    await r.say("my name is Alex Morgan")  # the caller's turn
    assert r.turns == 1
    await r.strategy.handle_user_turn_stopped()  # the agent is now preparing its reply
    await r.say("and a croissant")  # a voice behind the caller, before the reply is audible
    assert r.turns == 1 and r.events == ["ignored"]
    await r.say("sorry I meant to say Alexander Morgan")  # the caller carries on: not a barge-in
    assert r.turns == 2 and r.events == ["ignored"]


async def test_eager_holds_nothing_while_a_reply_is_on_its_way(rig):
    r = await rig(0)
    await r.say("hi there")
    await r.strategy.handle_user_turn_stopped()
    await r.say("and")
    assert r.turns == 2 and r.events == []


async def test_each_burst_is_judged_on_its_own(rig):
    r = await rig(4)
    await r.feed(BotStartedSpeakingFrame())
    await r.say("two coffees")
    await r.say("and a tea")
    assert r.turns == 0 and r.events == ["ignored", "ignored"]


async def test_nothing_interrupts_a_shielded_line(rig):
    r = await rig(0)
    r.strategy.shield_next_line()
    await r.say("this is the television talking over the nudge", ends=False)  # before the line starts
    await r.feed(BotStartedSpeakingFrame())
    await r.feed(InterimTranscriptionFrame("this is the television talking over the nudge still", "caller", "now"))
    assert r.turns == 0 and r.events == []
    await r.feed(BotStoppedSpeakingFrame())  # the line is over: the speech gets its turn
    assert r.turns == 1 and r.events == []
    # and the shield is gone
    await r.feed(ProposedUserStoppedSpeakingFrame(), BotStartedSpeakingFrame())
    await r.say("stop")
    assert r.events == ["interrupted"]


# -- the floor events behind the turn-taking strip -------------------------------- #


async def test_floor_follows_speech_that_has_the_floor(rig):
    r = await rig(0)
    await r.say("hello there")
    assert r.floor == ["start", "words", "words", "stop"]


async def test_floor_marks_a_held_burst_and_never_lets_it_in(rig):
    r = await rig(4)
    await r.feed(BotStartedSpeakingFrame())
    await r.say("two coffees please")
    assert r.floor == ["held", "words", "words", "words", "stop"] and r.events == ["ignored"]


async def test_floor_shows_held_speech_earning_the_floor(rig):
    r = await rig(4)
    await r.feed(BotStartedSpeakingFrame())
    await r.say("wait I gave you the wrong number")
    assert r.floor[0] == "held" and r.floor[5] == "let_in" and r.floor[-1] == "stop"
    assert r.floor.count("stop") == 1 and r.floor.count("words") == 7


# -- barge-in decided by a VAD (developer panel: "Barge-in from") ---------------


async def vad_rig(source: str = "vf") -> Rig:
    rig = await Rig(min_words=0).setup()
    rig.strategy.source = source
    return rig


async def test_a_voice_the_vad_hears_stops_the_agent_before_flux_has_a_word():
    rig = await vad_rig()
    await rig.strategy.process_frame(BotStartedSpeakingFrame())
    await rig.strategy.process_frame(VoiceFrame(model="vf", on=True))
    assert (rig.turns, rig.events, rig.floor) == (1, ["interrupted"], ["start"])
    # Flux catches up: the same speech, not a second turn
    await rig.strategy.process_frame(ProposedUserStartedSpeakingFrame())
    await rig.strategy.process_frame(InterimTranscriptionFrame("wait", "", ""))
    assert (rig.turns, rig.events, rig.shown) == (1, ["interrupted"], ["wait"])


async def test_speech_the_vad_does_not_hear_is_held_and_dropped_whatever_its_length():
    rig = await vad_rig()
    await rig.strategy.process_frame(BotStartedSpeakingFrame())
    await rig.strategy.process_frame(VoiceFrame(model="ms", on=True))  # the other VAD: not the one asked
    await rig.strategy.process_frame(ProposedUserStartedSpeakingFrame())
    await rig.strategy.process_frame(InterimTranscriptionFrame("two flat whites and a tea please", "", ""))
    await rig.strategy.process_frame(ProposedUserStoppedSpeakingFrame())
    assert (rig.turns, rig.events, rig.resets) == (0, ["ignored"], 1)


async def test_held_speech_gets_the_floor_when_the_vad_hears_the_voice():
    rig = await vad_rig()
    await rig.strategy.process_frame(BotStartedSpeakingFrame())
    await rig.strategy.process_frame(ProposedUserStartedSpeakingFrame())
    assert rig.floor == ["held"]
    await rig.strategy.process_frame(VoiceFrame(model="vf", on=True))
    assert (rig.turns, rig.events, rig.floor) == (1, ["interrupted"], ["held", "let_in"])


async def test_the_vad_does_not_open_turns_while_the_agent_is_quiet_or_shielded():
    rig = await vad_rig()
    await rig.strategy.process_frame(VoiceFrame(model="vf", on=True))  # agent quiet: Flux opens the turn
    assert rig.turns == 0
    rig.strategy.shield_next_line()
    await rig.strategy.process_frame(BotStartedSpeakingFrame())
    await rig.strategy.process_frame(VoiceFrame(model="vf", on=False))
    await rig.strategy.process_frame(VoiceFrame(model="vf", on=True))
    assert (rig.turns, rig.events) == (0, [])


async def test_more_from_the_caller_after_a_handed_over_turn_gets_the_floor_whatever_its_length():
    rig = await Rig(min_words=4).setup()
    await rig.strategy.process_frame(BotStartedSpeakingFrame())
    rig.strategy.let_next_in()
    await rig.strategy.process_frame(ProposedUserStartedSpeakingFrame())
    await rig.strategy.process_frame(TranscriptionFrame("nine.", "", ""))
    assert (rig.turns, rig.shown) == (1, ["nine."])
    # only the next one: later short bursts are held again
    await rig.strategy.handle_user_turn_stopped()
    await rig.strategy.process_frame(ProposedUserStartedSpeakingFrame())
    assert rig.floor[-1] == "held"
