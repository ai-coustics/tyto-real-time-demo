# Handoff: Tyto real-time demo

Written 2026-12-13 for the next agent picking this up. Read this, then `README.md`
(architecture, how it decides, messages) and `DEMO.md` (the presenter script).

## State

- `tyto-demo-proposal` is the temporary public branch for the rehearsal changes
  and [Modal staging](https://ai-coustics-tyto-demo--tyto-demo-stg.modal.run/).
  The source branch `ver/pipecat-film-demo` stays local.
- `backup/pipecat-film-demo-2026-12-13` is a restore point at commit `98fdce6`. Leave
  it where it is and do not work on it.
- Commit, push or open a PR only when asked. Deploy this version only to
  `tyto-demo-stg` in the `tyto-demo` environment. See README for the checks.
- `.venv/bin/python -m pytest` passed 120 tests.

## Live rehearsal, December 13

- Use Cascaded. In **Settings > Rehearsal input** select the mic or an effect.
  During the call use **1** for voices, **2** for a crowd, **3** for dropouts,
  **4** for quiet and **0** to go back to the mic. The effects change the audio
  before scoring and recording. See `DEMO.md` for timing and recovery.
- Tyto 1.2 is unchanged. The policy keeps up to five seconds of recent readings
  and interruption evidence per call. Watch-only still scores without logging
  decisions. Turning actions back on rechecks the room on the next reading.
- On the regression set below, both replay methods produced no actions in the
  ten quiet calls, including `-172339` and `-180545`. The four busy calls started
  cleaning at 19, 15, 20 and 19 seconds. The previous range was 17 to 44 seconds.
  The supporting metric now hides 0.03 below the ask threshold.
- Scripted WebRTC calls checked both stacks. The clean card update went through,
  the cafe activated cleaning, and the dropout card was held then updated.
  Checked switching effects and turning actions back on in Chrome with a WAV mic.
  Interruption attribution is an estimate. Test with the actual room and speakers.

## Run

```sh
.venv/bin/python bot.py          # http://localhost:7860, no autoreload: restart after Python edits
.venv/bin/python -m pytest
```

Keys in `.env.local` (gitignored): `AIC_SDK_LICENSE`, `DEEPGRAM_API_KEY`, `OPENAI_API_KEY`.
The page is plain HTML, CSS and JS in `web/`, no build step. Press **D** on the page for
the developer panel. The browser caches `app.js` and `app.css`: hard-reload after edits.

## What this is

A voice agent in the browser while Tyto 1.2 (ai-coustics) scores the incoming
audio every second, and the agent visibly acts on the scores. Two agents, picked
per call in the developer panel's Stack tab:

- Cascaded (default): Deepgram Flux, OpenAI `gpt-5.4-mini`, Deepgram Aura-2.
- Speech to speech: OpenAI `gpt-live-1.1` (`tyto_demo/live.py`).

`tyto_demo/brain.py` is the policy (pure Python, fully tested). `bot.py` builds the
pipeline and carries each decision out. `web/app.js` only draws what the bot sends.

## Done in the last two working days

1. Speech-to-speech agent. `CleanLiveLLM` wraps Pipecat's `OpenAILiveLLMService` with
   Quail in front of the audio the model hears and reports the caller's turns
   (`on_caller`). The model owns turns and barge-in, so Tyto has three levers there:
   cleaning, text appended to the instructions (notes, repeat and confirm orders), and
   the held `update_card` (called by a back-office text model through
   `ResponsesDelegation`). The page sends `request_data: {agent}` with the offer;
   `config` carries `agent` and `controls` so the panel greys out knobs the model owns.
2. False decisions on clean, quiet calls. Three causes, each fixed and tested:
   - windows holding only the agent's echo: skipped from `ECHO_SHARE = 0.3` when the
     caller did not speak (VAD Voice Focus is the "caller spoke" signal, it does not
     react to the echo) and the room is not noisy;
   - scores at 5 to 7 s of any call read as packet loss: `FIRST_SCORE_SECONDS = 8`;
   - a quiet room reading noise 0.45 to 0.62 at risk under 0.12: `NOISE_AGREE = 0.20`.
3. Risk score smoothing: `RISK_EMA_ALPHA = 0.2`, the dimensions stay at
   `SCORE_EMA_ALPHA = 0.3`. Do not lower the dimensions: at 0.2 the busy-room modes
   came 15 s or more later on real calls.
4. Page: only the risk score shows. The supporting metric ("What Tyto hears") appears
   while the risk is at or over the Settings threshold; alone, the score sits in the
   centre of its row and slides left when the metric comes in (`.ty-reading.solo` in
   `web/app.css`, toggled in `onScores`).
5. Turn handling: forced turn end 1.5 s after VAD Voice Focus hears the caller stop
   (`quiet_cap` in `tyto_demo/clean.py`), a `turn_end` decision in a busy room,
   "Start a new call" after a call, a recording stops when leaving the After view.
6. `gpt-5-mini` and `gpt-5-nano` were retired by OpenAI on 2026-12-11 (404 on every
   reply, so the agent was silent). Default is now `gpt-5.4-mini`; `LLMS` in `bot.py`
   lists the models the panel can switch to.

## Not verified, and known gaps

- The live room, physical microphone and speakers still need a sound check.
- Speech to speech: the greeting is lost if the caller speaks in the first second.
  The model's transcript stamps run about 0.5 s late (`STAMP_LAG`).
- `tyto_demo/live.py`, `RollingTytoObserver` in `bot.py` and `tyto_demo/clean.py` rely
  on private names of Pipecat 1.16.0. Pin the version.
- Reply latency in the panel now counts from VAD Voice Focus going quiet, so cascaded
  totals read 0.3 to 0.5 s higher than before 2026-12-11.
- The score is centred in the call column, not the whole screen. The owner has not
  said which they meant.
- The sample call (`scenario()` in `web/app.js`) is the launch film replayed with its
  own timing (first score at 5 s). It is not the live policy.

## Test tools (`tools/`)

Copied from a session scratchpad so they survive. All run from the repo root.

| Tool | Use |
| --- | --- |
| `tools/caller.py <scenario> [-q] [--live] [--settings JSON] [--tune JSON]` | A scripted caller over WebRTC against the running bot. Prints the bot's messages with call time. Scenarios: `card`, `cardhold` (line drops while digits are given), `cafe` (voices under the call), `bursts`, `late`, `noise`, `quiet`, `reverb`, `dropouts`, more in the file |
| `tools/replay.py [-v] [--vf] recordings/*.wav` | Replays scores offline from 8 seconds. Caller speech uses an energy estimate or Voice Focus with `--vf`. Replays lack live turn and interruption events |
| `tools/score.py a.wav` | Raw Tyto scores of a wav, per second |
| `tools/vf.py recordings/a.wav` | Whether VAD Voice Focus fires while the agent talks |
| `tools/cdp.py '[steps]'` | Drives the page in headless Chrome over CDP for screenshots |

- Several scenarios need the Tyto demo clips of the post-call analysis repo
  (`TYTO_DEMO_CLIPS`, default `~/code/tyto-post-call-analysis/assets/demo`).
- `recordings/` is gitignored. The left channel holds incoming audio, including any
  effects, and the right holds the agent. The quiet-room calls used as the regression set are
  `20261211-1716*` to `-1723*`, `-174118`, `-180545`; busy-room calls are `-174211`,
  `-174442`, `-180725`, `-180911`.
- Headless Chrome with a wav as the mic: `--headless=new --remote-debugging-port=9333
  --use-fake-device-for-media-stream --use-fake-ui-for-media-stream
  --use-file-for-fake-audio-capture=/abs/file.wav%noloop --disable-features=AudioServiceSandbox`.
  Its echo canceller mutes the fake mic while the agent speaks, so barge-in needs
  `tools/caller.py`.

## How to change the policy safely

1. Run `tools/replay.py` on the clean and busy-room sets before the change.
2. Change the rule, then replay the same files. Expect no decisions on the clean set
   and cleaning and barge-in protection at about 15 to 20 s on the busy-room set.
3. `pytest`, and add a test for the rule.
4. Restart the bot, then `tools/caller.py card -q`, `cafe -q`, `cardhold -q`, and the
   same with `--live`.
5. Update the "How it decides" section of `README.md`.

## Working with the owner

- Answer first in one or two sentences, then only what changes a decision. Short
  bullets. No em dashes anywhere, in chat or in files.
- Say plainly what was tested and what was not.
- Prospect feedback driving the demo: people care about what the agent does about the
  audio, not about the scores.
- UI follows the Tyto 1.2 film handoff: `web/tokens.css` and `web/components.css` are
  the design handoff and stay untouched; additions go in `web/app.css` and `web/app.js`.
  The Milling font is licensed and gitignored.
