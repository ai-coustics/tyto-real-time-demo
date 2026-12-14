"""Tyto real-time demo: a Pipecat voice agent that adapts to the caller's audio.

The cascaded agent, the default:

    browser mic ─ WebRTC ─> [Quail] Flux (STT, turns) ─> barge-in ─> trust ─> gpt-5.4-mini ─> Aura-2 ─ WebRTC ─> browser
                    │           ▲                           ▲          ▲      ▲  update_card    ▲
                    │           │ clean, wait               │ words    │      │ notes, hold     │ pace, asks
                    └─> Tyto 1.2 scores the input every second ─> TytoBrain (tyto_demo/brain.py)

The speech-to-speech agent, picked per call in the developer panel (the page sends
``agent: "live"`` with its offer). One model listens and speaks, and owns the turns:

    browser mic ─ WebRTC ─> [Quail] gpt-live-1.1 ─ WebRTC ─> browser      (tyto_demo/live.py)
                    │           ▲        ▲    └─ delegates update_card to a text model
                    │           │ clean  │ notes, asks, hold
                    └─> Tyto 1.2 ─> TytoBrain

Tyto scores the incoming microphone audio, including any optional rehearsal effects.
The policy in ``brain.py`` turns each score into decisions. This file carries
them out on the pipeline. The full list is at the top of ``brain.py``.

The browser page (web/) is a thin client. Everything it shows arrives as JSON on
the WebRTC data channel; the message shapes are listed in the README.

Run:  .venv/bin/python bot.py     then open http://localhost:7860
"""

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from openai import NOT_GIVEN

from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    InterruptionFrame,
    LLMRunFrame,
    LLMUpdateSettingsFrame,
    STTUpdateSettingsFrame,
    TTSSpeakFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.observers import aic_tyto_observer
from pipecat.observers.aic_tyto_observer import AICTytoObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.runner.types import RunnerArguments, WebSocketRunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.deepgram.flux.stt_base import DeepgramFluxSTTSettings
from pipecat.services.deepgram.tts import DeepgramTTSService, DeepgramTTSSettings
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import TransportParams
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies, UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from tyto_demo import history
from tyto_demo.barge_in import BargeInStrategy
from tyto_demo.brain import Decision, TytoBrain
from tyto_demo.clean import QUAIL_MODEL, CleanFluxSTT
from tyto_demo.decision import BARGE_IN_WORDS, FIRST_SCORE_SECONDS, HOP_SECONDS, WINDOW_SECONDS, Scores
from tyto_demo.live import LIVE_MODEL, LIVE_VOICE, TOOLS_MODEL, CleanLiveLLM, trust_note
from tyto_demo.prompts import (
    CARD_RESULTS,
    GREETING,
    LIVE_INSTRUCTION,
    LIVE_TOOLS_INSTRUCTION,
    SYSTEM_INSTRUCTION,
    UPDATE_CARD,
)
from tyto_demo.rehearsal import RehearsalInput
from tyto_demo.screen import SECONDS_PER_CHAR, AgentLine, ServiceTimes
from tyto_demo.trust import TrustGate
from tyto_demo.voice import MODELS as VAD_MODELS
from tyto_demo.voice import NAMES as VAD_NAMES
from tyto_demo.voice import VoiceTap

load_dotenv(".env.local")

WEB = Path(__file__).parent / "web"
LLM_MODEL = "gpt-5.4-mini"  # gpt-5-mini and gpt-5-nano were retired by OpenAI (404 since 2026-12-11)
# The models the developer panel can switch between mid-call, with the reasoning
# effort each one is asked for. None: not a reasoning model, the field is not sent.
LLMS = {
    "gpt-5.4-mini": "none",
    "gpt-5.4-nano": "none",
    "gpt-6-luna": "none",
    "gpt-4.1-mini": None,
    "gpt-4o-mini": None,
}
MAX_CALL_SECONDS = float(os.environ.get("MAX_CALL_SECONDS", "600"))

# Flux decides the caller is done at this confidence, or after this much silence.
# On a line that drops out, a gap is not the end of a turn, so both go up.
FLUX_TURNS = {False: dict(eot_threshold=0.7, eot_timeout_ms=5000), True: dict(eot_threshold=0.85, eot_timeout_ms=8000)}
# Aura-2 speech rate: normal, and slower on a line that drops out.
VOICE_SPEED = {False: 1.0, True: 0.9}
# The turn-taking knobs, with the range each service accepts. Tyto's decisions move
# them; the page's developer panel (press D) can move them by hand.
KNOBS = {
    "min_words": (0, 8),  # words in one go that stop the agent; 0 is any speech
    "eot_threshold": (0.5, 0.9),  # Flux: confidence that the caller's turn is over
    "eot_timeout_ms": (500, 10000),  # Flux: silence that ends a turn whatever the confidence
    "speed": (0.7, 1.5),  # Aura-2 speech rate
    "vad_threshold": (0.1, 0.95),  # ai-coustics VADs: speech probability that counts as speech
    "vad_start": (0.05, 1.0),  # seconds of speech before a VAD says "speaking"
    "vad_stop": (0.1, 1.5),  # seconds of quiet before a VAD says "quiet"
    "quiet_cap": (0, 4),  # seconds of quiet from VAD Voice Focus that end any turn; 0 is no cap
}
# Who decides that speech stops the agent, and that the caller's turn is over:
# Flux (the default for both), or one of the two ai-coustics VADs.
SOURCES = {"flux": "Flux", **VAD_NAMES}

# Pipecat 1.16.0 scores every 5 s and has no option to change that, so this overrides
# the observer's private interval. Tyto still scores the latest 5 s, just every second.
aic_tyto_observer._TYTO_WINDOW_SECS = HOP_SECONDS


def llm_note(model: str) -> str:
    effort = LLMS[model]
    return "no reasoning" if effort is None else "reasoning off" if effort == "none" else f"reasoning {effort}"


def stack(model: str) -> list[list[str]]:
    """What runs in this pipeline, for the developer panel."""
    return [
        ["Framework", "Pipecat 1.16, SmallWebRTC"],
        ["STT + turns", "Deepgram Flux, flux-general-en"],
        ["VAD", f"{VAD_MODELS['ms']} and {VAD_MODELS['vf']} on the raw mic, acting only if picked"],
        ["LLM", f"{model}, {llm_note(model)}"],
        ["TTS", "Aura-2, aura-2-helena-en"],
        ["Tyto", f"tyto-1.2-l-16khz, {WINDOW_SECONDS:g} s window per {HOP_SECONDS:g} s"],
        ["Cleaning", f"{QUAIL_MODEL}, STT path only"],
    ]


def live_stack() -> list[list[str]]:
    """The same, for the speech-to-speech agent."""
    return [
        ["Framework", "Pipecat 1.16, SmallWebRTC"],
        ["Speech to speech", f"OpenAI {LIVE_MODEL}, voice {LIVE_VOICE}: hears, speaks and takes turns by itself"],
        ["Tools", f"{TOOLS_MODEL}, delegated to by the live model, calls update_card"],
        ["VAD", f"{VAD_MODELS['ms']} and {VAD_MODELS['vf']} on the raw mic, watching only"],
        ["Tyto", f"tyto-1.2-l-16khz, {WINDOW_SECONDS:g} s window per {HOP_SECONDS:g} s"],
        ["Cleaning", f"{QUAIL_MODEL}, on the audio the model hears"],
    ]


class RollingTytoObserver(AICTytoObserver):
    """AICTytoObserver that takes its first score 8 s into the call.

    The stock observer first scores at its interval, which the override above makes
    1 s. Tyto pads a shorter window with silence and reads that as packet loss, and
    the first seconds of a call read the same way (see FIRST_SCORE_SECONDS). Relies
    on private names of Pipecat 1.16.0.
    """

    def _reset_session(self):
        super()._reset_session()
        self._next_analysis_secs = FIRST_SCORE_SECONDS


async def bot(runner_args: RunnerArguments, *, recordings: Path = history.RECORDINGS):
    key = os.environ.get("AIC_SDK_LICENSE", "").strip()
    if not key:
        raise RuntimeError("Set AIC_SDK_LICENSE in .env.local and restart the bot")

    rehearsal = RehearsalInput()
    audio = dict(audio_in_enabled=True, audio_out_enabled=True, audio_in_filter=rehearsal)
    hosted = isinstance(runner_args, WebSocketRunnerArguments)
    if hosted:
        from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
        from tyto_demo.socket_audio import BrowserAudio

        serializer = BrowserAudio(lambda message: on_app_message(transport, message, None))
        params = {"websocket": lambda: FastAPIWebsocketParams(**audio, serializer=serializer)}
        events = asyncio.Queue(maxsize=256)
        send = events.put_nowait

        async def write_events():
            while True:
                await runner_args.websocket.send_json(await events.get())
    else:
        params = {"webrtc": lambda: TransportParams(**audio)}
        send = runner_args.webrtc_connection.send_app_message
    transport = await create_transport(runner_args, params)
    # Which agent takes the call: the page sends it with the offer.
    asked = runner_args.body if isinstance(runner_args.body, dict) else {}
    live = asked.get("agent") == "live"

    # Both ai-coustics VADs listen to the raw microphone. They act on the call only
    # when the developer panel picks one for barge-in or for the end of a turn.
    voice = VoiceTap(send, license_key=key)
    stt = tts = barge_in = None
    if live:
        # One model hears and speaks, and takes its own turns. Quail sits in front
        # of it, off until Tyto hears noise or other voices.
        llm = CleanLiveLLM(
            license_key=key,
            api_key=os.environ["OPENAI_API_KEY"],
            tools_instruction=LIVE_TOOLS_INSTRUCTION,
            settings=CleanLiveLLM.Settings(model=LIVE_MODEL, voice=LIVE_VOICE, system_instruction=LIVE_INSTRUCTION),
        )
        turns = ExternalUserTurnStrategies(enable_interruptions=False)
    else:
        # Flux transcribes and proposes where the caller's turns start and end. Quail
        # sits in front of it, off until Tyto hears noise or other voices.
        stt = CleanFluxSTT(license_key=key, api_key=os.environ["DEEPGRAM_API_KEY"])
        llm = OpenAILLMService(
            api_key=os.environ["OPENAI_API_KEY"],
            settings=OpenAILLMService.Settings(
                model=LLM_MODEL,
                system_instruction=SYSTEM_INSTRUCTION,
                # A reasoning model: without this the caller waits 5 s or more for each reply.
                extra={"reasoning_effort": LLMS[LLM_MODEL]},
            ),
        )
        tts = DeepgramTTSService(api_key=os.environ["DEEPGRAM_API_KEY"])
        # Whether a proposed turn may stop the agent is our call: Tyto sets how much
        # speech it takes.
        barge_in = BargeInStrategy(min_words=BARGE_IN_WORDS["eager"])
        turns = UserTurnStrategies(start=[barge_in], stop=[ExternalUserTurnStopStrategy()])

    tyto = RollingTytoObserver(license_key=key)
    brain = TytoBrain(speech_to_speech=live)
    brain.acting = bool(asked.get("tyto_acts", True))

    context = LLMContext(tools=ToolsSchema(standard_tools=[UPDATE_CARD]))
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(user_turn_strategies=turns)
    )
    agent_line = AgentLine(send, timed=live)

    def on_untrusted_turn(decision: Decision, heard: str) -> None:
        logger.info(f"Tyto {decision.key}: {decision.why} Heard: {heard!r}")
        send(decision.message())

    # The last stop before the LLM: a turn spoken on bad audio is not passed on as fact.
    trust = TrustGate(brain.turn_stopped, on_untrusted_turn)
    # The call in stereo: what Tyto scores (including any rehearsal effect) left, agent right.
    recorder = AudioBufferProcessor(num_channels=2, auto_start_recording=True)

    if live:  # no trust gate: the model has heard the caller before anything can be withheld
        steps = [transport.input(), voice, user_aggregator, llm]
        observers = [tyto]
    else:
        steps = [transport.input(), voice, stt, user_aggregator, trust, llm, tts]
        observers = [tyto, ServiceTimes(send, {llm.name: "llm", tts.name: "tts"})]
    pipeline = Pipeline([*steps, transport.output(), agent_line, recorder, assistant_aggregator])
    worker = PipelineWorker(
        pipeline,
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        params=PipelineParams(enable_metrics=True),  # time to first byte per service, for the developer panel
        observers=observers,
        enable_rtvi=False,  # the page speaks the demo's own small JSON protocol
    )
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    call_id = history.new_call_id()
    score_times: list[float] = []
    saved_audio = asyncio.Event()
    duration = 0.0
    ended = False
    caller_spoke = False  # the caller had the floor since the last score
    caller_floor = False  # live agent: the model is hearing the caller right now

    async def say(text: str) -> None:
        """Cut off any reply in progress and speak. Nothing interrupts this line."""
        if live:  # the model says it, in its own words and in its own time
            return await llm.speak(text)
        line = TTSSpeakFrame(text)
        line.interruptible = False
        barge_in.shield_next_line()
        send({"type": "floor", "who": "agent", "ev": "shield"})  # the strip marks this line
        await worker.queue_frames([InterruptionFrame(), line])

    # What the knobs are set to right now. Flux and Aura start on their own defaults.
    # The live model has no turn-taking knobs: only cleaning, and the VADs that watch.
    tuning = {"clean": False, "llm": LIVE_MODEL, "vad_threshold": voice.threshold, "vad_start": voice.start, "vad_stop": voice.stop}
    if not live:
        tuning.update(min_words=0, **FLUX_TURNS[False], speed=VOICE_SPEED[False], llm=LLM_MODEL)
        tuning.update(barge_from="flux", end_from="flux", quiet_cap=stt.quiet_cap)

    def config() -> dict:
        model = tuning["llm"]
        rows = live_stack() if live else stack(model)
        if hosted:
            rows[0][1] = "Pipecat 1.16, WebSocket audio"
        return {
            "type": "config",
            "agent": "live" if live else "cascade",
            "backend": f"{model} · speech to speech" if live else f"flux · {model} · aura-2",
            "stack": rows,
            "knobs": KNOBS,
            "controls": sorted(k for k in tuning if not (live and k == "llm")),  # what the developer panel can move on this call
            "llms": [[model, "speech to speech"]] if live else [[m, llm_note(m)] for m in LLMS],
            "sources": [[k, v] for k, v in SOURCES.items()],
        }

    async def tune(by: str, **changes) -> None:
        """Move turn-taking knobs mid-call and tell the page. ``by`` is "tyto" or "you"."""
        wanted = {}
        for knob, value in changes.items():
            if knob not in tuning:  # not a knob of this agent
                continue
            if knob == "clean":
                wanted[knob] = bool(value)
            elif knob == "llm":
                if value in LLMS:
                    wanted[knob] = value
            elif knob in ("barge_from", "end_from"):
                if value in SOURCES:
                    wanted[knob] = value
            elif knob in KNOBS:
                low, high = KNOBS[knob]
                value = min(high, max(low, float(value)))
                wanted[knob] = int(value) if knob in ("min_words", "eot_timeout_ms") else round(value, 2)
        changed = {k for k, v in wanted.items() if tuning[k] != v}
        tuning.update(wanted)
        if changed & {"min_words", "barge_from"}:
            barge_in.min_words = tuning["min_words"]
            barge_in.source = tuning["barge_from"]
            send({"type": "floor", "who": "user", "ev": "rule", "words": tuning["min_words"]})
        if changed & {"end_from", "quiet_cap"}:
            stt.end_from, stt.quiet_cap = tuning["end_from"], tuning["quiet_cap"]
        if changed & {"vad_threshold", "vad_start", "vad_stop"}:
            voice.threshold, voice.start, voice.stop = tuning["vad_threshold"], tuning["vad_start"], tuning["vad_stop"]
        if "clean" in changed:
            await (llm if live else stt).set_cleaning(tuning["clean"])
        if changed & {"eot_threshold", "eot_timeout_ms"}:
            turns = DeepgramFluxSTTSettings(eot_threshold=tuning["eot_threshold"], eot_timeout_ms=tuning["eot_timeout_ms"])
            await worker.queue_frames([STTUpdateSettingsFrame(delta=turns, service=stt)])
        if "speed" in changed:
            agent_line.pace = SECONDS_PER_CHAR / tuning["speed"]
            speed = DeepgramTTSSettings(speed=tuning["speed"])
            await worker.queue_frames([TTSUpdateSettingsFrame(delta=speed, service=tts)])
        if "llm" in changed:  # takes effect on the agent's next reply
            effort = LLMS[tuning["llm"]]
            # A settings delta merges ``extra``, so the old model's effort has to be
            # overwritten: NOT_GIVEN makes the OpenAI client leave the field out.
            model = OpenAILLMService.Settings(model=tuning["llm"], extra={"reasoning_effort": effort or NOT_GIVEN})
            await worker.queue_frames([LLMUpdateSettingsFrame(delta=model, service=llm)])
            send(config())
        if changed:
            logger.info(f"Tuning by {by}: " + ", ".join(f"{k}={tuning[k]}" for k in sorted(changed)))
        send({"type": "tuning", **tuning, "by": by, "changed": sorted(changed)})

    async def carry_out(decision: Decision) -> None:
        """One decision from the policy, applied to the pipeline and shown on the page."""
        logger.info(f"Tyto decision: {decision.key} on={decision.on} | {decision.why}")
        send(decision.message())
        if decision.key == "clean":
            await tune("tyto", clean=bool(decision.on))
        elif decision.key == "barge_in":
            await tune("tyto", min_words=BARGE_IN_WORDS["patient" if decision.on else "eager"])
        elif decision.key == "wait":
            await tune("tyto", **FLUX_TURNS[bool(decision.on)])
        elif decision.key == "turn_end":
            await tune("tyto", end_from="vf" if decision.on else "flux")
        elif decision.key == "brief":
            await tune("tyto", speed=VOICE_SPEED[bool(decision.on)])
        if decision.say:
            await say(decision.say)

    async def update_card(params: FunctionCallParams):
        """The agent's only way to commit the card. Tyto can hold it."""
        status, decision = brain.commit_check()
        logger.info(f"update_card -> {status}")  # the caller's details stay out of the log
        if decision:
            send(decision.message())
        send({"type": "card", "status": CARD_RESULTS[status]["status"]})
        await params.result_callback(CARD_RESULTS[status])

    llm.register_function("update_card", update_card)

    # -- Tyto: one score a second, from 8 s into the call ------------------------- #

    @tyto.event_handler("on_analysis_result")
    async def on_analysis_result(observer, result, audio_secs):
        nonlocal caller_spoke
        share = agent_line.speaking_share(WINDOW_SECONDS)
        # VAD Voice Focus hears the caller at once and is deaf to the agent's echo, so
        # it also says whether this window has the caller in it.
        spoke = voice.take("vf") or caller_spoke
        tick = brain.on_scores(Scores.from_result(result), agent_share=share, caller_spoke=spoke)
        caller_spoke = caller_floor if live else barge_in.caller_has_floor
        s = tick.scores
        logger.info(
            f"Tyto {audio_secs:.0f}s risk={result.risk_score:.2f} smoothed={s.risk_score:.2f} "
            f"noise={s.noise:.2f} interfering_speech={s.interfering_speech:.2f} "
            f"packet_loss={s.packet_loss:.2f} codec={s.codec_degradation:.2f} reverb={s.speaker_reverb:.2f} "
            f"loudness={result.speaker_loudness:.2f} agent_share={share:.1f}{' (echo, skipped)' if tick.skipped else ''}"
        )
        if tick.skipped:
            return
        score_times.append(audio_secs)
        send({"type": "scores", "scores": s.as_dict(), "room": tick.room, "vad": tick.profile})

        # The agent reads these before its next reply.
        for note in tick.notes:
            logger.info(f"Tyto note for the agent: {note}")
            if live:
                await llm.tell(note)
            else:
                context.add_message({"role": "developer", "content": note})
        for decision in tick.decisions:
            await carry_out(decision)

    def cascaded_events():
        @stt.event_handler("on_caller_continues")
        async def on_caller_continues(stt):
            # Their turn was ended on the VAD's word and they said more: it is theirs.
            barge_in.let_next_in()

        # -- what the barge-in strategy did ------------------------------------------- #

        @barge_in.event_handler("on_barge_in")
        async def on_barge_in(strategy, outcome, text):
            logger.info(f"Barge-in {outcome} (needs {strategy.min_words} words): {text!r}")
            background = False
            if outcome == "interrupted":
                background = brain.interruption(background_only=voice.background_only())
                await agent_line.close()  # the cut line first, then the event that marks it
            send({"type": "barge_in", "outcome": outcome, "background": background})

        @barge_in.event_handler("on_floor")
        async def on_floor(strategy, event):
            send({"type": "floor", "who": "user", "ev": event})

        # -- the caller's line -------------------------------------------------------- #

        @barge_in.event_handler("on_caller_text")
        async def on_caller_text(strategy, text):
            nonlocal caller_spoke
            caller_spoke = True
            # Flux sends the whole turn so far each time, so the page replaces its line.
            send({"type": "transcript", "who": "user", "text": text, "final": False, "replace": True})

        @user_aggregator.event_handler("on_user_turn_started")
        async def on_user_turn_started(aggregator, strategy):
            nonlocal caller_spoke
            caller_spoke = True
            brain.turn_started()

        @user_aggregator.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(aggregator, strategy, message):
            if message.content:
                send({"type": "transcript", "who": "user", "text": message.content, "final": True})

    def live_events():
        talked_over = reported = False  # the caller began while the agent spoke; the page knows how it ended

        def barge(outcome: str) -> None:
            nonlocal reported
            reported = True
            logger.info(f"Barge-in {outcome} (the model's own call)")
            send({"type": "barge_in", "outcome": outcome})

        @llm.event_handler("on_caller")
        async def on_caller(service, event, text, ago):
            """What the model heard from the caller, ``ago`` seconds after it was said."""
            nonlocal caller_spoke, caller_floor, talked_over, reported
            caller_spoke = True
            if event == "start":
                caller_floor, reported = True, False
                talked_over = agent_line.was_speaking(ago)
                brain.turn_started()
                send({"type": "floor", "who": "user", "ev": "start", "ago": ago})
            elif event == "words":
                send({"type": "floor", "who": "user", "ev": "words", "ago": ago})
                send({"type": "transcript", "who": "user", "text": text, "final": False, "replace": True})
                if talked_over and not reported and not agent_line.speaking:
                    barge("interrupted")  # the model stopped for them
            else:
                caller_floor = False
                send({"type": "floor", "who": "user", "ev": "stop", "ago": ago})
                if text:
                    send({"type": "transcript", "who": "user", "text": text, "final": True})
                if talked_over and not reported:
                    barge("ignored" if agent_line.speaking else "interrupted")
                # The model has heard the turn already, so all Tyto can do is tell it.
                decision = brain.turn_stopped()
                if decision:
                    on_untrusted_turn(decision, text)
                    await llm.tell(trust_note(decision))

    live_events() if live else cascaded_events()

    # -- call start and end ------------------------------------------------------- #

    @recorder.event_handler("on_audio_data")
    async def on_audio_data(buffer, audio, sample_rate, num_channels):
        nonlocal duration
        if audio:
            duration = len(audio) / (2 * num_channels * sample_rate)
            path = history.save_audio(call_id, audio, sample_rate, num_channels, directory=recordings)
            logger.info(f"Saved recording: {path}")
        saved_audio.set()

    async def end_call(text: str = "Call ended"):
        nonlocal ended
        if ended:
            return
        ended = True
        await recorder.stop_recording()  # writes the recording before the pipeline stops
        try:
            await asyncio.wait_for(saved_audio.wait(), timeout=3)
        except asyncio.TimeoutError:
            logger.warning("Recording was not saved in time")
        summary = brain.summary()
        if rehearsal.used:
            summary["rehearsal"] = rehearsal.used
        if brain.risks:
            history.save_call(
                call_id, directory=recordings, times=score_times, risks=brain.risks, summary=summary,
                duration=duration or (score_times[-1] if score_times else 0.0),
            )
            logger.info(
                f"Tyto call summary: {summary['windows']} scores, mean risk {summary['mean_risk']:.2f}, "
                f"{summary['degraded_fraction']:.0%} degraded, mostly {summary['dominant']}, "
                f"flagged={summary['flagged']}"
            )
        send({"type": "summary", **summary})
        send({"type": "ended", "text": text, "call": call_id if brain.risks else None})
        await asyncio.sleep(0.3)  # let the data channel deliver it
        await runner.cancel()

    async def on_app_message(transport, message, sender):
        if not isinstance(message, dict):
            return
        if message.get("type") == "hangup":
            await end_call()
        elif message.get("type") == "settings":
            if "rehearsal" in message:
                try:
                    rehearsal.select(message["rehearsal"])
                except (OSError, ValueError) as exc:
                    logger.warning(f"Rehearsal audio unavailable: {exc}")
                    rehearsal.select("mic")
                send({"type": "rehearsal", "mode": rehearsal.mode})
            if "nudge_threshold" in message:
                try:
                    brain.nudge_threshold = float(message["nudge_threshold"])
                except (TypeError, ValueError, OverflowError):
                    return
            if "tyto_acts" in message and bool(message["tyto_acts"]) != brain.acting:
                brain.acting = bool(message["tyto_acts"])
                if not brain.acting:  # back to the plain agent
                    await tune("you", min_words=BARGE_IN_WORDS["eager"], clean=False, **FLUX_TURNS[False], speed=VOICE_SPEED[False], end_from="flux")
            logger.info(f"Settings: ask at {brain.nudge_threshold:.2f}, Tyto acts: {brain.acting}")
        elif message.get("type") == "tune":  # the developer panel
            try:
                await tune("you", **{k: v for k, v in message.items() if k in tuning})
            except (TypeError, ValueError):
                logger.warning("Ignored an invalid tuning message")

    if not hosted:
        transport.event_handler("on_app_message")(on_app_message)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        send({"type": "status", "state": "live", "label": "Live"})
        send(config())
        send({"type": "tuning", **tuning, "by": "start", "changed": []})
        context.add_message({"role": "developer", "content": GREETING})
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await end_call()

    async def time_cap():
        await asyncio.sleep(MAX_CALL_SECONDS)
        await end_call(f"Demo calls end after {MAX_CALL_SECONDS / 60:g} minutes.")

    cap = asyncio.create_task(time_cap())
    writer = asyncio.create_task(write_events()) if hosted else None
    try:
        await runner.run()
    finally:
        cap.cancel()
        if writer:
            writer.cancel()
            await asyncio.gather(writer, return_exceptions=True)


def add_routes():
    """Serve the page, the call history and the recordings from the runner's own app."""
    from fastapi import HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    from pipecat.runner.run import app

    # Registered before the runner adds its own "/", so this page wins.
    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/calls")
    async def calls():
        return history.list_calls()

    @app.get("/recordings/{call_id}.wav")
    async def recording(call_id: str):
        path = history.audio_path(call_id)
        if path is None:
            raise HTTPException(status_code=404)
        return FileResponse(path, media_type="audio/wav")

    app.mount("/web", StaticFiles(directory=WEB), name="web")


if __name__ == "__main__":
    from pipecat.runner.run import main

    add_routes()
    main()
