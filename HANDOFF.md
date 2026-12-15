# Handoff: Tyto real-time demo

Updated 2026-12-15 for the next agent picking this up. Read this, then `README.md`
(architecture, how it decides, messages) and `DEMO.md` (the presenter script).

## State

- `tyto-demo-proposal` is the temporary public branch for the rehearsal changes
  and [Modal staging](https://ai-coustics-tyto-demo--tyto-demo-stg.modal.run/).
  The source branch `ver/pipecat-film-demo` stays local.
- `backup/pipecat-film-demo-2026-12-13` is a restore point at commit `98fdce6`. Leave
  it where it is and do not work on it.
- Commit, push or open a PR only when asked. Deploy this version only to
  `tyto-demo-stg` in the `tyto-demo` environment. See README for the checks.
- `.venv/bin/python -m pytest` passed 140 tests.

## Live rehearsal, December 15

- Use **D > Stack > Cascaded**. Tuning is available before and during live
  calls. The sample is read-only. See `DEMO.md` for the presenter script.
- The stage and centered score keep the film styling. The rehearsal hints
  explain voices, reflections and noise. Press **1** for voices,
  **6** for reverb, **5** for a fan and **0** to restore the mic. **2**, **3**
  and **4** still provide crowd, dropouts and a quiet mic. Effects change the
  audio upstream of Tyto, both detectors, the agent and the recording.
- Both agents run without Quail audio cleaning. Keep both speech detectors for
  turn tracking and echo rejection. Tyto 1.2 is unchanged. The policy uses
  recent caller and competing speech evidence to avoid attributing background
  voices to the caller's mic distance. The page respects an empty cause.
- Before and after replays with both caller estimates preserved risk scores.
  All ten quiet calls stayed free of actions. The four busy calls activated
  interruption protection at 19, 15, 20 and 19 seconds.
- Scripted WebRTC calls on both stacks reached the card update in quiet
  conditions, identified competing speech in the cafe, and held then updated
  the card in the dropout scenario. Hosted checks covered audio, transcription,
  scores and session isolation. Chrome with a WAV mic checked tuning before
  and during a hosted call. Rehearse again on the actual sound system.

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

## Implementation notes

1. `DemoLiveLLM` wraps Pipecat's `OpenAILiveLLMService` and reports caller
   turns. The model controls timing and interruptions. Tyto can add notes,
   request clarification and hold the simulated card update.
2. False decisions on clean, quiet calls. Three causes, each fixed and tested:
   - windows holding only the agent's echo: skipped from `ECHO_SHARE = 0.3` when the
     caller did not speak (VAD Voice Focus is the "caller spoke" signal, it does not
     react to the echo) and the room is not noisy;
   - scores at 5 to 7 s of any call read as packet loss: `FIRST_SCORE_SECONDS = 8`;
   - a quiet room reading noise 0.45 to 0.62 at risk under 0.12: `NOISE_AGREE = 0.20`.
3. Risk score smoothing: `RISK_EMA_ALPHA = 0.2`, the dimensions stay at
   `SCORE_EMA_ALPHA = 0.3`. Do not lower the dimensions: at 0.2 the busy-room modes
   came 15 s or more later on real calls.
4. The supporting metric appears at the ask threshold with a supported cause.
   It hides when the cause clears or risk drops more than 0.03 below threshold.
   Hover for an explanation. Loss and loudness are also in Settings.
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
- Keep the original style and risk score centered in the call column.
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
   and barge-in protection at about 15 to 20 s on the busy-room set.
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
