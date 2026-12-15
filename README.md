# Tyto real-time demo

A voice agent you talk to in the browser while Tyto 1.2 scores your audio every second, and the agent visibly acts on it. Every decision on screen comes from a real pipeline event:

| Decision | When | What actually changes |
| --- | --- | --- |
| Listen for your pause | other voices keep talking | Voice Focus detects when the caller stops speaking |
| Wait for four words | sustained noise or other voices | it takes four words in one go to stop the agent |
| Wait longer for you | line dropping out | Flux end-of-turn threshold 0.7 to 0.85, timeout 5 s to 8 s |
| Speak slower and shorter | line dropping out | Aura-2 speed 1.0 to 0.9, and the agent is told to use one short sentence |
| Ask you to fix it | risk over 0.40 with a cause | one spoken line nothing can interrupt |
| Ask you to speak up, or come closer | quiet speech, or reverb | the same, once per call each |
| Offer another channel | two asks did not help | text link or callback offered, no more asks |
| Ask you to repeat | speech at high risk or sustained dropouts | the cascaded agent withholds the words from the LLM and asks again |
| Read it back first | another risky turn after a repeat, or two repeats already used | the agent is asked to confirm what it heard |
| Hold the card update | risk over 0.40, or a detail taken on bad audio | the `update_card` tool refuses; second refusal moves to a text link |
| Route the call | 20% of seconds degraded | QA review, kept out of training and evaluation sets |

After the call, the recording is ranked by audio risk, with the risk over time, what the agent did and where the call goes.

The look follows the Tyto 1.2 film (1920 x 1080 stage scaled to fit, phone layout under a 4:5 aspect ratio).

## Demo script and developer panel

[Open the staging demo](https://ai-coustics-tyto-demo--tyto-demo-stg.modal.run/). Allow microphone access and use fictional details. Live calls use paid services and are temporarily recorded for playback in the same browser.

[DEMO.md](DEMO.md) has a presenter script. Use **Settings > Rehearsal input** to practice with your live mic and controlled conditions, or leave it on **Mic only** to use the actual room. The cascaded stack shows all the decisions.

| Key during a live call | Incoming audio |
| --- | --- |
| **0** | Mic only, also available by clicking the rehearsal badge |
| **1** | Two overlapping voices mixed into the mic |
| **2** | A dense crowd for testing noise, spoken requests and risky answers |
| **3** | 180 ms gaps in each 300 ms of mic audio. Speak continuously to expose the gaps |
| **4** | Mic at 4% amplitude |
| **5** | Steady fan noise |
| **6** | Room reflections added to your voice |

The selection resets on hangup. The mixer runs after the mic audio arrives and before Tyto, both voice detectors, the agent and the recording. Voices come from the tracked synthetic TV clips in `tools/clips/`. They are audible in the recording, with no local speaker playback. Effects change samples only. The policy receives no effect names or forced scores. The badge and saved detail mark rehearsal calls. **Most recent** in the history list brings back the previous comparison call even when it had low risk.

Select a rehearsal effect in **Settings** or hover over the supporting metric for a short explanation. The 0 to 1 readings measure different things.

| Reading | What to listen for |
| --- | --- |
| Interfering speech | Someone else talking over you, including voices from a TV |
| Reverb | Room reflections make words linger. Strong reverb can mean the speaker is far from the mic. |
| Noise | Other sounds that can mask words, like traffic or a fan |

Risk estimates how hard the caller is to understand. A room can sound echoey while speech remains clear. The risk score stays centered until risk reaches the ask threshold and the policy has a credible cause. The supporting metric hides when that cause clears or risk falls more than 0.03 below the threshold. Settings retains the calibration values for voices, noise, packet loss and loudness.

Press **D** or [open debug mode](https://ai-coustics-tyto-demo--tyto-demo-stg.modal.run/?dev). Choose the agent under **Stack**. Tune supported settings before you start or during the call. **Turns** includes the ask threshold and action switch. Cascaded also has the LLM, interruption length, Flux timing and Aura speed. The speech-to-speech model controls its own timing and voice. The scripted sample is read-only.

Manual tuning lasts across calls in the current tab until reset or reload. Each agent keeps separate values. Changing agents during a call selects the next call. Tyto can borrow controls temporarily and restores your settings when the mode clears. The action switch, ask threshold and agent selection are saved in the browser.

Both ai-coustics VADs (`vad-ms-2.1-xxs-16khz`, `vad-vf-2.1-s-16khz`) run on the incoming audio in `tyto_demo/voice.py`. The panel shows them as two lanes in the turn-taking strip. Flux handles transcription and starts out deciding turns. The VAD tab can hand either detector control over interruptions (`barge_from`) and turn endings (`end_from`).

Even with the panel closed, Voice Focus helps identify caller speech and both detectors help estimate who interrupted. On cascaded calls Tyto switches turn endings to Voice Focus in competing speech. By default, 1.5 seconds of quiet from Voice Focus also caps the wait for Flux (`quiet_cap`).

Measured with the scripted caller (one run each, so indicative): ending turns on VAD Voice Focus put the agent's reply 0.4 to 2.3 s earlier per turn on a clean card-update call. With five bursts of a second voice, all five got through with Flux or VAD Multi Speaker, two with VAD Voice Focus. Not tested: laptop speakers with a real microphone, where the agent's own voice can leak back into the VADs.

## Architecture

```mermaid
flowchart LR
  mic([Browser mic]) -->|WebRTC| input[Optional rehearsal effects]
  input --> stt
  subgraph pipeline [Pipecat pipeline]
    stt["DemoFluxSTT<br/>Deepgram Flux"] --> turns["User aggregator<br/>BargeInStrategy"]
    turns --> trust[TrustGate] --> llm["gpt-5.4-mini<br/>update_card tool"] --> tts[Deepgram Aura-2]
  end
  tts -->|WebRTC| spk([Browser speaker])
  input -. scored every second .-> tyto[Tyto 1.2 observer]
  tyto --> brain["TytoBrain<br/>the policy, pure Python"]
  brain -. wait .-> stt
  brain -. barge-in .-> turns
  brain -. repeat, confirm .-> trust
  brain -. notes, hold .-> llm
  brain -. pace, asks .-> tts
  brain -. scores, decisions .-> page([Page])
```

Tyto, the agent and the recording all receive the same incoming audio. Quail audio cleaning is disabled. The two speech detectors still support turn timing, interruption attribution and echo rejection. `TytoBrain` makes decisions and `bot.py` applies them.

Two agents are available per call.

- **Cascaded** is the default pipeline shown above.
- **Speech to speech** uses OpenAI `gpt-live-1.1` in `tyto_demo/live.py`. Tyto can supply room notes, ask for help, request a repeat or confirmation, and hold `update_card`. A back-office text model calls the tool. The speech model owns turn-taking, interruption handling and speed.

Cascaded, on Pipecat 1.16.0: Deepgram Flux (STT and turn detection), OpenAI `gpt-5.4-mini`, Deepgram Aura-2 (TTS), SmallWebRTC, `AICTytoObserver` with `tyto-1.2-l-16khz`, and the two speech detectors. The web client is plain HTML, CSS and JS, no build step.

## Requirements

- Python 3.11
- An ai-coustics SDK key from https://developers.ai-coustics.com/
- A Deepgram API key (STT and TTS)
- An OpenAI API key with access to `gpt-5.4-mini` (and `gpt-live-1.1` for the speech-to-speech agent)

## Setup

```sh
python3.11 -m venv .venv
.venv/bin/pip install "pipecat-ai[aic,deepgram,openai,webrtc,runner]==1.16.0" pytest
```

For live calls, run this from the repository root. It copies [`.env.example`](.env.example) only if `.env.local` does not already exist.

```sh
test -e .env.local || cp .env.example .env.local
```

Fill in `AIC_SDK_LICENSE`, `OPENAI_API_KEY` and `DEEPGRAM_API_KEY` in `.env.local`. Git ignores this file. Restart the bot after changing it. You can skip the credentials for the scripted sample.

Tyto and the two speech detectors download on first run to `~/.cache/pipecat/aic-models`.

Fonts: Departure Mono ships in `web/fonts`. Milling is licensed and gitignored; copy `Milling-Duplex1mm.woff2` into `web/fonts` to get the film's typeface. Without it the page falls back to Hanken Grotesk.

## Run

```sh
.venv/bin/python bot.py
```

Open http://localhost:7860 and press Start call, or "watch a sample call" for a scripted run with no mic and no keys in use (`?t=17` jumps into it).

```sh
.venv/bin/python -m pytest
```

## Where things are

| File | What it holds |
| --- | --- |
| `bot.py` | The pipeline, `carry_out()` for each decision, the `update_card` tool, the web routes |
| `deploy/modal_app.py`, `deploy/staging.py` | Staging image, web routes, session limits and temporary recordings |
| `web/mic.js`, `tyto_demo/socket_audio.py` | WebSocket microphone packets, playback and controls |
| `tyto_demo/rehearsal.py` | Per-call input effects, with byte-for-byte passthrough by default |
| `tyto_demo/decision.py` | Thresholds, causes, the ask gate, `BARGE_IN_WORDS` |
| `tyto_demo/brain.py` | The policy: every decision in the table above, with its constants |
| `tyto_demo/barge_in.py` | The turn start strategy that decides whether speech stops the agent |
| `tyto_demo/clean.py` | `DemoFluxSTT` handles end-of-turn detection and the quiet timer |
| `tyto_demo/live.py` | `DemoLiveLLM` reports caller turns for the speech-to-speech agent |
| `tyto_demo/voice.py` | Both ai-coustics VADs on the incoming audio |
| `tyto_demo/trust.py` | `TrustGate`: rewrites a turn spoken on bad audio before the LLM reads it |
| `tyto_demo/prompts.py` | The agent's instructions, the `update_card` schema and its three results |
| `tyto_demo/screen.py` | The agent's line on screen, paced to the audio |
| `tyto_demo/history.py` | Saved calls for the After the call view |
| `web/` | The client. `tokens.css` and `components.css` are the design handoff, untouched; app additions live in `app.css` and `app.js` |

## Modal staging

The `tyto-demo-proposal` branch deploys to [tyto-demo-stg](https://modal.com/apps/ai-coustics/tyto-demo/deployed/tyto-demo-stg) in the ai-coustics workspace, environment `tyto-demo`. The app and endpoint label are both pinned to `tyto-demo-stg`. The existing `tyto-demo` app runs independently.

Use an authenticated Modal CLI and the environment's `tyto-demo-keys` secret with `AIC_SDK_LICENSE`, `OPENAI_API_KEY` and `DEEPGRAM_API_KEY`. Deploy from the repository root. Each optional check makes a short, paid call with synthetic speech, verifies audio and scores, then checks browser isolation.

```sh
modal deploy -e tyto-demo deploy/modal_app.py
.venv/bin/python tools/check_staging.py https://ai-coustics-tyto-demo--tyto-demo-stg.modal.run
.venv/bin/python tools/check_staging.py https://ai-coustics-tyto-demo--tyto-demo-stg.modal.run --live
```

The local runner uses WebRTC. On Modal, a secure WebSocket carries 16 kHz microphone audio, 24 kHz replies and JSON controls through the same Pipecat pipeline. The image includes the three models, synthetic rehearsal clips and web assets. Local credentials, recordings and the licensed Milling font stay out of the image.

Anyone with the URL can call. Staging allows up to three simultaneous calls, one per browser session, for ten minutes each. Each browser has a separate history identified by an HTTP-only cookie. The latest 40 recordings across sessions live on one temporary container. They disappear on replacement or scale-down. Use the same browser and hostname for comparison calls. Open the page before presenting to warm the container.

## How it decides

Scores cover the latest 5 s, arrive every second from 8 s into the call, and are smoothed (moving average, starting from silence so one bad second cannot act alone): alpha 0.3 on the dimensions, 0.2 on the risk score (`RISK_EMA_ALPHA`). A few words in a silent room read raw risk 0.45 to 0.60 for 3 to 5 windows, which showed as a burst to 0.46 at 0.3. Lowering the dimensions too would delay the busy-room modes by 15 s or more.

- **Call start.** No score before 8 s (`FIRST_SCORE_SECONDS`). Windows that reach into the first 3 s read packet loss 0.6 to 0.9 on a clean call: the stream is starting and the echo canceller has not settled on the greeting.

- **Memory.** Each call keeps up to five raw readings from the last five seconds, with their timestamps and whether the caller spoke with little agent overlap. The average still drives the score. This short history supports decisions across brief dips and expires by time even when some readings were skipped. In watch-only mode scoring and history continue. No actions, prompts or tool holds are generated. Switching back on lets the next reading reapply the modes without consuming a cooldown for a request that was never spoken.
- **Echo guard.** Skip windows with at least 30% agent speech and no caller turn or Voice Focus activity. Still score other voices at 0.45 or above, or noise at 0.45 or above with packet loss under 0.45. Strong apparent loss during agent speech can be echo.
- **Busy room.** Smoothed interfering speech at 0.45 activates interruption protection on Cascaded. Above 0.35 also qualifies with smoothed risk at least 0.30, or noise at least 0.35 and two recent raw risk readings at least 0.20. A cut-off reply with Multi Speaker activity and no recent Voice Focus activity can also corroborate voices above 0.35, with two raw voice readings above 0.35 within the memory window. This supports a delayed score after the interruption. Attribution is an estimate. Noise alone requires smoothed noise at least 0.45 and risk at least 0.20, with both also true in the current and another recent raw reading. The modes release after five readings with both dimensions below 0.30 smoothed and 0.45 raw.
- **Interruptions.** Cascaded calls also require four words to interrupt in a busy room and use Voice Focus to end turns with competing voices unless the line is dropping out. The strip marks actual cuts and ignored proposals. A separate speech overlap label means a detector heard speech during a finished reply without a corresponding turn. Speech-to-speech calls keep model-owned turns and pace.
- **Line modes.** After the caller speaks, require two leading smoothed loss readings at 0.45 or codec at 0.70, with risk at least 0.30 and less than 30% agent speech. Release after five readings under 0.30 loss and 0.60 codec. A second path catches sustained packet loss before average risk rises. Loss must lead, and three caller readings in 2.5 seconds must each have under 30% agent speech, raw loss at least 0.60, median loss at least 0.70 and at least one raw risk at 0.30 or higher.
- **Voices and reverb.** The model can score both highly. Before attributing reverb to the caller, require a fresh caller reading and at least three in the five-second memory with little agent overlap, audible speech, reverb at least 0.60 and competing voices at most 0.35. Suppress reverb if smoothed voices exceed 0.35, if two recent voice readings exceed 0.35, or if one does so at raw risk of at least 0.30. The same evidence guides the displayed cause, room notes, spoken request and summary. Codec readings below 0.70 are excluded before ranking. The individual measurements stay unchanged.
- **Asks.** Smoothed risk at the threshold (0.40 by default, adjustable from 0.30 to 0.50) with an actionable cause over its own red line. Wait 40 s between asks, or 20 s if risk cleared. Separate quiet and reverb prompts use the median of five caller readings with little agent overlap and no competing voices. They require fresh speech and loudness below 0.32 or sustained reverb at 0.60 or above, respectively. After two asks of any kind the next becomes a channel offer.
- **Trust.** A turn is risky when a reading during speech has raw risk at least 0.50 and smoothed risk at least 0.40, or the sustained packet loss test passes. Request a repeat at most twice per call and never twice in succession. Otherwise ask for confirmation.
- **Hold.** `update_card` is the only way to commit. It answers `held` when smoothed risk is 0.40 or more, when the last answer was not trusted, or when any detail came in on an untrusted turn. Held once, then `use_link`.
- **Notes.** Each cause is described to the agent once per rough patch as a developer message, and once more when the audio is clean again.
- **Flag and route.** A call is flagged when 20% or more of its seconds had a risk of 0.30 or more. Flagged calls are marked for QA review and excluded from training.

The constants are at the top of `tyto_demo/brain.py` and `tyto_demo/decision.py`, and every rule has a test in `tests/`. The page only draws what the bot sends.

## Messages

Before a call, `GET /api/controls` returns the supported controls, defaults, models, sources and stack for each agent. WebRTC sends the selected values in `request_data.tuning`. Hosted calls send them as WebSocket query parameters. During calls the page sends `{"type":"tune", ...}`. Both paths validate model and source choices, clamp numeric values and ignore unsupported keys.

The bot sends these messages over the WebRTC data channel or the hosted WebSocket.

| `type` | Fields |
| --- | --- |
| `status` | `state`, `label` |
| `config` | `backend`, `agent` (`cascade` or `live`), `controls` (the tuning knobs this agent has) |
| `scores` | `scores` (smoothed), `cause` (supported cause or null), `room` (the note in force), `vad` (`eager` or `patient`) |
| `transcript` | `who`, `text`, `final`; agent deltas append, user interims carry `replace: true` and the whole line |
| `barge_in` | `outcome` is `interrupted` or `ignored`. Cascaded `background` marks a likely background interruption |
| `rehearsal` | Bot acknowledges `mode` as `mic`, `voices`, `crowd`, `dropouts`, `quiet`, `noise` or `reverb`. If used, the summary includes `rehearsal` listing the effects |
| `floor` | Who is speaking, for the turn-taking strip. `who: user` with `ev`: `start`, `held` (speech that has to earn the floor), `let_in`, `words`, `stop`, or `rule` with `words` (how many words stop the agent). `ago`: seconds since it happened, on the speech-to-speech agent, whose model reports turns late. `who: agent` with `ev`: `start`, `stop`, or `shield` (the next line cannot be interrupted) |
| `tuning` | The turn-taking knobs as they are now: `min_words`, `eot_threshold`, `eot_timeout_ms`, `speed`, `llm`, `vad_threshold`, `vad_start`, `vad_stop`, `barge_from`, `end_from`, `quiet_cap`, plus `by` (`tyto`, `you` or `start`) and `changed`. Sent on every change |
| `ttfb` | Time to first byte of one service for the reply being made: `svc` (`llm` or `tts`) and `s` in seconds |
| `vad` | One ai-coustics VAD changed state: `model` (`ms` Multi Speaker, `vf` Voice Focus) and `on` |
| `vadp` | Ten times a second: the highest speech probability of each VAD since the last one, `ms` and `vf` |
| `decision` | `key`, `title`, `why`, `on` (true or false for a mode, null for a one-off), `say` |
| `card` | `status`: `updated`, `held` or `use_link` |
| `summary` | `windows`, `mean_risk`, `degraded_fraction`, `dominant`, `flagged`, `route`, `training`, `decisions` |
| `ended` | `text`, `call` (id for the After the call view) |

Page to bot: `{type: "hangup"}` and `{type: "settings", nudge_threshold, tyto_acts, rehearsal}`. Each settings field is optional. The browser sends the initial `tyto_acts` with the offer or WebSocket URL too. With `tyto_acts` off the plain agent runs and Tyto only scores.

## Good to know

- Calls end after 10 minutes (`MAX_CALL_SECONDS`).
- Reply latency in the developer panel counts from the moment VAD Voice Focus hears the caller stop, for both agents.
- Speech to speech: the greeting is lost if the caller speaks in the first second, and `tyto_demo/live.py` relies on private names of Pipecat 1.16.0.
- Recordings in `recordings/` (gitignored) have incoming audio, including any rehearsal effects, on the left and the agent on the right. The JSON contains risk over time. Replay with `.venv/bin/python tools/replay.py --vf recordings/<id>.wav` to use Voice Focus or omit `--vf` for an energy estimate. Both lack the live turn events, tool calls and interruptions.
- The mic runs with echo cancellation on and noise suppression and gain control off. **Mic only** passes the decoded audio straight through.
- The text link and callback are spoken offers only: nothing is sent, and `update_card` updates nothing.
- Codec degradation is not a trigger below 0.70: an ordinary WebRTC call already reads 0.45 to 0.60.
- The policy decides when to speak without a second model.

## Coding agents

`SKILL.md` adds the basic Tyto observer and nudge to an existing Pipecat project. It does not cover the other decisions or the web client.
