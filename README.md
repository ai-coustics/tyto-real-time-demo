# Tyto real-time demo

A voice agent you talk to in the browser while Tyto 1.2 scores your audio every second, and the agent visibly acts on it. Every decision on screen comes from a real pipeline event:

| Decision | When | What actually changes |
| --- | --- | --- |
| Clean your audio | noise or other voices | Quail Voice Focus runs on the audio Deepgram Flux hears. Tyto and the recording keep the raw mic |
| Ignore background speech | noise or other voices | speech needs 4 words in one go to stop the agent |
| Wait longer for you | line dropping out | Flux end-of-turn threshold 0.7 to 0.85, timeout 5 s to 8 s |
| Speak slower and shorter | line dropping out | Aura-2 speed 1.0 to 0.9, and the agent is told to use one short sentence |
| Ask you to fix it | risk over 0.40 with a cause | one spoken line nothing can interrupt |
| Ask you to speak up, or come closer | quiet speech, or reverb | the same, once per call each |
| Offer another channel | two asks did not help | text link or callback offered, no more asks |
| Ask you to repeat | bad audio while you spoke that cleaning cannot fix (dropouts) | the words never reach the LLM |
| Read it back first | bad audio in a room that is being cleaned, or right after a repeat | the words reach the LLM with an order to confirm them |
| Hold the card update | risk over 0.40, or a detail taken on bad audio | the `update_card` tool refuses; second refusal moves to a text link |
| Route the call | 20% of seconds degraded | QA review, kept out of training and evaluation sets |

After the call, the recording is ranked by audio risk, with the risk over time, what the agent did and where the call goes.

The look follows the Tyto 1.2 film (1920 x 1080 stage scaled to fit, phone layout under a 4:5 aspect ratio).

## Demo script and developer panel

[DEMO.md](DEMO.md) has four scenes to present, each easy to reproduce with a phone playing a podcast.

Press **D** on the page (or open it with `?dev`) for the developer panel: the stack, live sliders for the turn-taking knobs (words to barge in, Flux end-of-turn confidence and timeout, Aura speed, cleaning), an LLM picker (`LLMS` in `bot.py`, applied from the agent's next reply) and the reply latency of the last turns, split into Flux, LLM and TTS, with an average per model. The page sends `{"type": "tune", ...}` with any of those keys; the bot clamps them to `KNOBS` in `bot.py`, applies them mid-call and answers with `tuning`. Tyto's own decisions go through the same function, so the sliders move when Tyto acts.

Both ai-coustics VADs (`vad-ms-2.1-xxs-16khz`, `vad-vf-2.1-s-16khz`) run on the raw microphone in `tyto_demo/voice.py` and are drawn as two lanes in the turn-taking strip while the panel is open. By default they only watch. The panel's VAD tab can hand them two decisions: `barge_from` (what stops the agent, `BargeInStrategy.source`) and `end_from` (what ends the caller's turn, `CleanFluxSTT.end_from`). Flux stays the transcriber either way. Two things use VAD Voice Focus without the panel: a busy room with other voices makes Tyto end turns on it (the `turn_end` decision, "End your turn on your voice"), and any turn is handed over once it has heard the caller quiet for `quiet_cap` seconds (1.5), so voices behind the caller cannot hold a turn open.

Measured with the scripted caller (one run each, so indicative): ending turns on VAD Voice Focus put the agent's reply 0.4 to 2.3 s earlier per turn on a clean card-update call. With five bursts of a second voice, all five got through with Flux or VAD Multi Speaker, two with VAD Voice Focus. Not tested: laptop speakers with a real microphone, where the agent's own voice can leak back into the VADs.

## Architecture

```mermaid
flowchart LR
  mic([Browser mic]) -->|WebRTC| stt
  subgraph pipeline [Pipecat pipeline]
    stt["CleanFluxSTT<br/>Quail VF, then Deepgram Flux"] --> turns["User aggregator<br/>BargeInStrategy"]
    turns --> trust[TrustGate] --> llm["gpt-5.4-mini<br/>update_card tool"] --> tts[Deepgram Aura-2]
  end
  tts -->|WebRTC| spk([Browser speaker])
  mic -. raw mic, scored every second .-> tyto[Tyto 1.2 observer]
  tyto --> brain["TytoBrain<br/>the policy, pure Python"]
  brain -. clean, wait .-> stt
  brain -. barge-in .-> turns
  brain -. repeat, confirm .-> trust
  brain -. notes, hold .-> llm
  brain -. pace, asks .-> tts
  brain -. scores, decisions .-> page([Page])
```

Tyto sits beside the pipeline, not in it: it scores the caller's raw microphone and never touches the audio or the words. `TytoBrain` turns each score into decisions, and `bot.py` carries them out at the five points above.

Two agents, picked per call in the developer panel's Stack tab (the page sends `request_data: {agent}` with the offer):

- **Cascaded** (default): the pipeline above.
- **Speech to speech**: OpenAI `gpt-live-1.1` hears the caller and speaks, in `tyto_demo/live.py`. The model owns turn-taking and barge-in, so Tyto has three levers: Quail on the audio the model hears (clean), text appended to its instructions (notes, repeat and confirm orders), and the held `update_card`, which a back-office text model (`gpt-5.4-mini`) calls for it. Asks are spoken through the model. No wait, pace, barge-in or turn-end decisions. On scripted calls it replies about 1.0 to 1.3 s after the caller's voice stops, cascaded 2.1 to 2.9 s.

Cascaded, on Pipecat 1.16.0: Deepgram Flux (STT and turn detection), OpenAI `gpt-5.4-mini`, Deepgram Aura-2 (TTS), SmallWebRTC, `AICTytoObserver` with `tyto-1.2-l-16khz`, `AICFilter` with `quail-vf-2.3-l-16khz`. The web client is plain HTML, CSS and JS, no build step.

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

Create `.env.local`:

```sh
AIC_SDK_LICENSE=...
DEEPGRAM_API_KEY=...
OPENAI_API_KEY=...
```

The Tyto and Quail models download on first run to `~/.cache/pipecat/aic-models`.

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
| `tyto_demo/decision.py` | Thresholds, causes, the ask gate, `BARGE_IN_WORDS` |
| `tyto_demo/brain.py` | The policy: every decision in the table above, with its constants |
| `tyto_demo/barge_in.py` | The turn start strategy that decides whether speech stops the agent |
| `tyto_demo/clean.py` | `CleanFluxSTT`: Flux with Quail in front of it, switched by Tyto |
| `tyto_demo/live.py` | `CleanLiveLLM`: the speech-to-speech agent, with Quail in front of it and the caller's turns reported |
| `tyto_demo/voice.py` | Both ai-coustics VADs on the raw microphone |
| `tyto_demo/trust.py` | `TrustGate`: rewrites a turn spoken on bad audio before the LLM reads it |
| `tyto_demo/prompts.py` | The agent's instructions, the `update_card` schema and its three results |
| `tyto_demo/screen.py` | The agent's line on screen, paced to the audio |
| `tyto_demo/history.py` | Saved calls for the After the call view |
| `web/` | The client. `tokens.css` and `components.css` are the design handoff, untouched; app additions live in `app.css` and `app.js` |

## How it decides

Scores cover the latest 5 s, arrive every second from 8 s into the call, and are smoothed (moving average, starting from silence so one bad second cannot act alone): alpha 0.3 on the dimensions, 0.2 on the risk score (`RISK_EMA_ALPHA`). A few words in a silent room read raw risk 0.45 to 0.60 for 3 to 5 windows, which showed as a burst to 0.46 at 0.3. Lowering the dimensions too would delay the busy-room modes by 15 s or more.

- **Call start.** No score before 8 s (`FIRST_SCORE_SECONDS`). Windows that reach into the first 3 s read packet loss 0.6 to 0.9 on a clean call: the stream is starting and the echo canceller has not settled on the greeting.

- **Echo guard.** A window the agent talked through for 30% or more (`ECHO_SHARE`), with nothing from the caller, is skipped. The browser's echo canceller leaves a trace of the agent's voice that Tyto reads as risk 0.55 to 0.80 and packet loss up to 0.76 in a silent room. "Nothing from the caller" means no caller turn and no voice on VAD Voice Focus, which does not react to that trace. A window with raw noise or interfering speech at 0.45 or more is scored whoever talks.
- **Room modes** (clean, barge-in). On as soon as smoothed interfering speech reaches 0.45, or noise reaches 0.45 with a risk of 0.20 or more (`NOISE_AGREE`: a quiet room with a fan reads noise up to 0.62 at risk under 0.12), off after both stay under 0.30 for 5 scores. Flux proposes a turn whenever it hears speech; `BargeInStrategy` resolves it with `min_words`: 0 means any speech stops the agent, 4 means four words in one go. Shorter bursts are dropped and reported as `ignored`.
- **Line modes** (wait, brief). On when smoothed packet loss reaches 0.45 (or codec 0.70), leads the causes for 2 scores in a row, the caller has said something on this call, and risk is 0.30 or more, off after 5 scores under 0.30 (0.60). A noisy room reads up to 0.36 packet loss with no loss at all, real dropouts 0.55 to 0.95.
- **Asks.** Smoothed risk above the threshold (0.40 by default, 0.30 to 0.50 in Settings) with a cause over its own red line. Then a 40 s wait, or 20 s if the risk cleared in between. Quiet speech (loudness under 0.32) and distance (reverb 0.60 or more) barely move the risk score, so they are judged on the median of 5 windows in which the caller spoke. The third ask becomes the channel offer.
- **Trust.** A caller turn counts as bad when a window scored during it had raw risk 0.50 or more and the smoothed risk agreed (0.40). If every bad second of the turn was noise or voices with cleaning on, the words are kept and confirmed. Otherwise: repeat, never twice in a row and at most twice a call, then confirm.
- **Hold.** `update_card` is the only way to commit. It answers `held` when smoothed risk is 0.40 or more, when the last answer was not trusted, or when any detail came in on an untrusted turn. Held once, then `use_link`.
- **Notes.** Each cause is described to the agent once per rough patch as a developer message, and once more when the audio is clean again.
- **Flag and route.** A call is flagged when 20% or more of its seconds had a risk of 0.30 or more. Flagged calls are marked for QA review and excluded from training.

The constants are at the top of `tyto_demo/brain.py` and `tyto_demo/decision.py`, and every rule has a test in `tests/`. The page only draws what the bot sends.

## Messages

Bot to page, over the WebRTC data channel:

| `type` | Fields |
| --- | --- |
| `status` | `state`, `label` |
| `config` | `backend`, `agent` (`cascaded` or `live`), `controls` (the tuning knobs this agent has) |
| `scores` | `scores` (smoothed), `room` (the note in force), `vad` (`eager` or `patient`) |
| `transcript` | `who`, `text`, `final`; agent deltas append, user interims carry `replace: true` and the whole line |
| `barge_in` | `outcome`: `interrupted` or `ignored` |
| `floor` | Who is speaking, for the turn-taking strip. `who: user` with `ev`: `start`, `held` (speech that has to earn the floor), `let_in`, `words`, `stop`, or `rule` with `words` (how many words stop the agent). `ago`: seconds since it happened, on the speech-to-speech agent, whose model reports turns late. `who: agent` with `ev`: `start`, `stop`, or `shield` (the next line cannot be interrupted) |
| `tuning` | The turn-taking knobs as they are now: `min_words`, `eot_threshold`, `eot_timeout_ms`, `speed`, `clean`, `llm`, `vad_threshold`, `vad_start`, `vad_stop`, `barge_from`, `end_from`, `quiet_cap`, plus `by` (`tyto`, `you` or `start`) and `changed`. Sent on every change |
| `ttfb` | Time to first byte of one service for the reply being made: `svc` (`llm` or `tts`) and `s` in seconds |
| `vad` | One ai-coustics VAD changed state: `model` (`ms` Multi Speaker, `vf` Voice Focus) and `on` |
| `vadp` | Ten times a second: the highest speech probability of each VAD since the last one, `ms` and `vf` |
| `decision` | `key`, `title`, `why`, `on` (true or false for a mode, null for a one-off), `say` |
| `card` | `status`: `updated`, `held` or `use_link` |
| `summary` | `windows`, `mean_risk`, `degraded_fraction`, `dominant`, `flagged`, `route`, `training`, `decisions` |
| `ended` | `text`, `call` (id for the After the call view) |

Page to bot: `{type: "hangup"}` and `{type: "settings", nudge_threshold, tyto_acts}`. With `tyto_acts` off the plain agent runs and Tyto only scores.

## Good to know

- Calls end after 10 minutes (`MAX_CALL_SECONDS`).
- Reply latency in the developer panel counts from the moment VAD Voice Focus hears the caller stop, for both agents.
- Speech to speech: the greeting is lost if the caller speaks in the first second, and `tyto_demo/live.py` relies on private names of Pipecat 1.16.0.
- Recordings land in `recordings/` (gitignored): caller's raw mic on the left, agent on the right, plus a JSON with the risk over time.
- The mic runs with echo cancellation on and noise suppression and gain control off, so Tyto scores what the room really sounds like.
- Quail keeps the main speaker. A voice louder than the caller is the main speaker, so cleaning helps with a busy room, not with someone talking over the caller.
- The text link and callback are spoken offers only: nothing is sent, and `update_card` updates nothing.
- Codec degradation is not a trigger below 0.70: an ordinary WebRTC call already reads 0.45 to 0.60.
- Not included: a second model judging when to speak, and deployment.

## Coding agents

`SKILL.md` adds the basic Tyto observer and nudge to an existing Pipecat project. It does not cover the other decisions or the web client.
