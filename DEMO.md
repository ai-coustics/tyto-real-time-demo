# Demo script

Use the **cascaded** agent for the live demo. It shows all three busy-room decisions. Budget about five minutes. Use only fictional details.

## Setup, ten minutes before

1. Open [Modal staging](https://ai-coustics-tyto-demo--tyto-demo-stg.modal.run/) in Chrome, or start `.venv/bin/python bot.py` and open http://localhost:7860. Use the same browser and URL for both calls. Press **D**, choose **Stack > Cascaded**, then close the panel. In **Settings** set the ask threshold to **0.40**.
2. Check **Mic only**, call and wait for Maya to finish her greeting. Ask to update a card. Check the transcript and listen for her reply. The first usable score is at 8 seconds or later if Maya's echo fills the window.
3. Test **1** during the call. In Settings, Voices should rise, even if risk stays low. Test **0**, then hang up. Hangup always clears the effect. **Tyto acts on the call** stays as you left it.
4. Before presenting, tell the audience that you will add controlled background sound or gaps to the live mic. The same incoming audio reaches Tyto, the agent and the recording. The agent's responses are live. You hear the added sound on recording playback only.

| Key | Cue | What to look for |
| --- | --- | --- |
| **0** | Return to mic only, or click the rehearsal badge | The signal changes immediately. Scores and protections take time to settle |
| **1** | Two voices | Cleaning, four words to interrupt, end turns on your voice |
| **2** | Crowd | Pause to let the crowd dominate. Look for risk above 0.40, then a spoken request |
| **3** | Dropouts | Speak for 10 to 15 seconds. Look for slower replies, a longer wait or a request to repeat |
| **4** | Quiet | Speak continuously. If Maya can still detect speech, she may ask you to speak up |

You can also select these in **Settings > Rehearsal input** before starting. Number keys work during a live call with the settings panel closed. The badge identifies when an effect is active. Each switch changes the audio only. A decision depends on the readings.

## Opening, 30 seconds

Press **or watch a sample call**. Say "This is the scripted example from the film. The caller has other voices in the room, then the line drops out. Watch how the agent changes what it does." When the sample ends, switch to **Live call**.

## Part 1. Watch only, 30 seconds

In **Settings**, untick **Tyto acts on the call** and select **1 Voices**. Start a call. Wait for the greeting, then say "Hi, I’d like to update the card on my account."

Pause for 15 seconds. Point to **Watching only**. Open Settings briefly to show the Voices reading, then close it. If background words get through, point to the transcript or a cut-off bar. A careful transcriber may also reject them. The comparison is whether the agent changes its settings.

Hang up. Leave the recording available for Part 4.

## Part 2. Same input, Tyto acts, 1 minute

Tick **Tyto acts on the call** and select **1 Voices** again. Press **Start a new call**. Repeat the opening line, then leave a pause of about ten seconds so Tyto can hear the background voices clearly. Continuous close speech can mask them. Say "My name is Alex Morgan" when asked.

Allow about 10 to 20 seconds. In **In force now**, look for **Clean your audio**, **Ignore background speech** and **End your turn on your voice**. Point to the four-word rule. Say "Tyto heard other voices. The agent is filtering the audio, it takes four words in one go to interrupt, and my voice now decides when I’m done."

While Maya is speaking a normal reply, try a short "wait", then "Wait, I need to correct those digits." A dashed **ignored** mark means an interruption was rejected. **Speech overlap** means a voice detector heard speech without a proposed turn. **Cut off** means the agent stopped. A likely false barge-in is an estimate. Wait until a protected spoken request has finished before trying to interrupt.

## Part 3. Risky details, 1 to 2 minutes

When Maya asks for the digits, press **2**. Let the crowd run for about ten seconds without speaking. Wait for risk to rise and let any spoken request finish. Say "The last four digits are four, seven, two, nine." If Maya asks again, repeat. Give "March twenty twenty-nine" for the expiry.

Point to **Confirm first** or **Not used** if either appears. After a risky answer, press **0**, wait for Maya’s read-back, then say "Yes, that’s correct." **Update held** means the tool refused the first attempt. If she reads all three details back, confirm them once more when risk has fallen under 0.40. **Card updated** and **Moved to a text link** are both valid endings. The card and link are simulated.

For a separate dropout demonstration, start on mic only, wait for the greeting, press **3**, and keep talking for 10 to 15 seconds. For example, explain why you want to change the card and slowly read the fictional digits. Press **0** and repeat clearly when asked. Silence alone cannot demonstrate missing words.

## Part 4. After the call, 1 minute

Hang up. Click a decision in **What the agent did** to play from two seconds before it. The recording includes the effect. Show the actual routing. QA review and exclusion from training require at least 20% of scored windows at risk 0.30 or higher.

Choose **All calls > Most recent**. Open the earlier watch-only call to show its scores and **No agent decisions**.

## If a cue does not land

- If there is no decision, confirm the badge and **Tyto acts on the call**. Look at Voices and Noise in Settings. The ask threshold controls spoken requests. Cleaning can start below it.
- If the crowd is too loud for Maya, press **0** and repeat the last answer. If the update goes through immediately, the guard did not find enough evidence to hold it. Use a previously rehearsed call in **Most recent** to show a hold.
- With a physical podcast instead, leave the input on **Mic only**. Start with the phone about 25 cm from the laptop and slightly quieter than your own voice. Adjust until the Voices reading stays near 0.45. Keep the same position for both calls.
- If there is no connection, check microphone permission and the local bot. The scripted sample remains available without voice API access. Calls end after ten minutes.

## For the developer

Press **D** for the developer panel. It has three tabs, and the reply latency of the last turns (turn end, LLM, TTS, total) under all of them.

- **Turns**: the LLM, words to barge in, Flux end-of-turn confidence and timeout, voice speed, cleaning. Untick **Tyto moves these** to keep your own values.
- **VAD** shows two detectors on the incoming audio. VAD Multi Speaker listens for anyone and VAD Voice Focus tracks the main speaker. The meters show speech probability, and two thin lanes under **You** in the turn-taking strip show when each one hears a voice. Adjust the speech threshold and how long speech or quiet must last.
  - **Barge-in from**: Flux (words, the default) or one of the VADs. With a VAD the agent stops when that VAD hears a voice, before Flux has a word, and speech the VAD does not hear cannot interrupt.
  - **End of turn from**: Flux (the default) or one of the VADs. With a VAD your turn ends once it has heard quiet for the slider's time plus 0.25 s, without waiting for Flux. Tyto sets this to VAD Voice Focus itself when it hears other voices.
  - **Force turn end after quiet**: 1.5 s by default. Whoever ends the turn, it is handed over once VAD Voice Focus has heard you quiet for this long. Without it, voices behind you can keep your turn open for many seconds. 0 turns it off.
- **Stack**: what runs in the pipeline, and the **Agent** picker: cascaded (Flux, LLM, Aura-2) or speech to speech (`gpt-live-1.1`). It applies from the next call. With speech to speech the model decides turns and barge-in itself, so those sliders are greyed out and Tyto acts through cleaning, asks, read-backs and the held card update.

A good experiment: play the podcast, set **Barge-in from** to VAD Multi Speaker, then to VAD Voice Focus, and watch the two lanes and the agent.
