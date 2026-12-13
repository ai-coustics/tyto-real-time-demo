# Demo script

One presenter, about six minutes. The same call is shown twice: first with Tyto only watching, then with Tyto acting. "Say" lines are for the audience, "To Maya" lines are spoken to the agent.

## Setup, ten minutes before

- Laptop on a table, its own speakers and microphone, volume around 60%. No headset: the room has to reach the mic.
- Chrome, the page open, microphone allowed. Run one short call to check Maya answers.
- A phone with a podcast: two people talking, no music, no jingles. Phone volume around 70%.
- Phone placement, as a starting point: 20 to 30 cm from the laptop, to the side of the keyboard, speaker pointing at the screen hinge. You sit about 50 cm from the laptop.
- Calibrate the spot once. **Settings**, untick **Tyto acts on the call**, start a call, play the podcast and say nothing for 15 seconds.
  - Right: the risk score is over 0.40, **What Tyto hears** appears with **Interfering speech** (or **Noise**) at 0.45 or more, and Maya's bars in the strip end with **cut off**.
  - Score under 0.45: move the phone closer or turn it up.
  - Maya cannot understand you over it: move it 10 cm away.
  - Mark the spot. The distance above is a starting guess, the score is what counts.
- Speak a little louder than the podcast, at a normal pace.

What to point at on screen:

- **Tyto risk score**: what the model reads from the caller's microphone, every second. **What Tyto hears**, the one metric behind it, appears only while the score is at or over the threshold in **Settings** (0.40). Alone, the score sits in the centre of the row and slides left when the metric comes in.
- **Agent decision** and **In force now**: what the agent changed because of it.
- **Turn-taking**: white is you, lavender is the agent. The line on the right says what it takes to interrupt her.

## Part 0. The film's call (40 seconds)

Do: press **or watch a sample call**. No microphone, no podcast.

Say, as it starts: "This is the call from our launch film, replayed. Watch three things: the risk score, the agent decision, and who is speaking in the strip."

Say, at about 8 seconds: "Someone is talking behind the caller, so the agent keeps getting cut off. Now Tyto steps in: clean the audio, ignore background speech."

Say, at about 21 seconds: "Now the line starts dropping out. The agent slows down, waits longer, and reads the digits back."

Say, at the end: "That was a recording. Now the same thing live."

## Part 1. Busy room, before: Tyto only watches (1 minute)

Do: **Settings**, untick **Tyto acts on the call**. Start the podcast now and leave it playing. Press **Start call**.

Say: "First the agent without Tyto acting. Tyto still listens, you can see the score, but nothing uses it."

To Maya: "Hi, I'd like to update the card on my account."

Do: stay silent for 15 to 20 seconds. Point at the strip: her bars end with **cut off**, and she may answer the podcast.

Say: "I said one sentence. Everything else she is reacting to is the podcast. The score is red and nothing happens."

Do: **Hang up**. Leave the podcast playing. The after-call view opens: press **Start a new call** there for Part 2, after changing the setting.

## Part 2. Busy room, after: Tyto acts (2 minutes)

Do: **Settings**, tick **Tyto acts on the call**. Press **Start a new call**. The podcast is still on.

Say: "Same room, same models. The only change: the agent now acts on what Tyto hears."

To Maya: "Hi, I'd like to update the card on my account."

To Maya, when she asks: "My name is Alex Morgan."

Do: wait for the decision card. It takes 10 to 20 seconds from the start of the call.

Say, when **Clean your audio**, **Ignore background speech** and **End your turn on your voice** appear: "There. Tyto heard other voices on my side. The agent made three decisions on its own: it cleans the audio going into speech-to-text, it now takes four words in one go to interrupt her, and my turn ends when my own voice stops, not when the podcast does. Nobody touched a setting."

Do: point at the dashed boxes marked **ignored** in your lane, and at the line **Stops the agent: 4 words in one go**.

Say, if Maya asks you to move somewhere quieter: "That is the third thing she can do: ask the caller to fix what only the caller can fix. That one line cannot be interrupted."

To Maya, while she is talking: "Wait, I think I gave you the wrong name."

Say: "A real interruption still gets through. A few words from the podcast do not."

Do not hang up. Part 3 is the same call.

## Part 3. A risky answer is not taken as fact (1.5 minutes)

The podcast is still on.

To Maya, when she asks for the digits: "The last four digits are four, seven, two, nine."

To Maya, when she asks for the expiry: "It expires in March twenty twenty-nine."

Do: point at the tag on your own line. **Confirm first** means she reads it back. **Not used** means she asks again: just repeat the answer.

Say, when **Update held** appears: "She has all three details and the transcript looks right. But the audio behind them was risky, so Tyto holds the update and she reads everything back."

Do: pause the podcast now.

To Maya, after she has read it back: "Yes, that's correct."

Say, when **Card updated** appears: "Clean audio, a clear yes, now it commits. Without Tyto that card would have been saved on the first try."

If she offers to text a secure link instead: "After two tries that were not good enough she moves to another channel instead of guessing." That is also a correct ending.

## Part 4. After the call (1 minute)

Do: **Hang up**. The after-call view opens on this call.

Say: "Every decision is on the timeline, with the risk at that moment."

Do: click **Update held** in the list. The recording plays from there.

Say: "This is the audio the agent refused to trust. And the call is routed: QA review, and kept out of training data."

Do: **All calls**, open the call from Part 1.

Say: "And this is the first call. Same risk, no decisions."

## If something does not happen

- No decision in Part 2 after 30 seconds: move the phone closer or turn it up. **Interfering speech** or **Noise** has to pass 0.45 and stay there. Keep talking to Maya meanwhile.
- The podcast never cuts her off in Part 1: it is too quiet, same fix.
- No **Update held** in Part 3: the risk was under 0.40 when you gave the details. Say "On a clean line she commits at once", and show the held update in the sample call.
- Maya misses your answer: repeat it, a little louder.
- Nothing at all after **Start call**: check the microphone permission, then reload.
- A call ends itself after 10 minutes.

## Not for the live part

- The dropping-line decisions (speak slower, wait longer) need real packet loss. They are only in the sample call.
- Keep the developer panel closed unless someone asks how it works.

## For the developer

Press **D** for the developer panel. It has three tabs, and the reply latency of the last turns (turn end, LLM, TTS, total) under all of them.

- **Turns**: the LLM, words to barge in, Flux end-of-turn confidence and timeout, voice speed, cleaning. Untick **Tyto moves these** to keep your own values.
- **VAD**: both ai-coustics VADs run on your raw microphone, VAD Multi Speaker (anyone) and VAD Voice Focus (the main speaker). The meters show their speech probability, and two thin lanes under **You** in the turn-taking strip show when each one hears a voice. Sliders: speech threshold, how long speech has to last, how long quiet has to last.
  - **Barge-in from**: Flux (words, the default) or one of the VADs. With a VAD the agent stops when that VAD hears a voice, before Flux has a word, and speech the VAD does not hear cannot interrupt.
  - **End of turn from**: Flux (the default) or one of the VADs. With a VAD your turn ends once it has heard quiet for the slider's time plus 0.25 s, without waiting for Flux. Tyto sets this to VAD Voice Focus itself when it hears other voices.
  - **Force turn end after quiet**: 1.5 s by default. Whoever ends the turn, it is handed over once VAD Voice Focus has heard you quiet for this long. Without it, voices behind you can keep your turn open for many seconds. 0 turns it off.
- **Stack**: what runs in the pipeline, and the **Agent** picker: cascaded (Flux, LLM, Aura-2) or speech to speech (`gpt-live-1.1`). It applies from the next call. With speech to speech the model decides turns and barge-in itself, so those sliders are greyed out and Tyto acts through cleaning, asks, read-backs and the held card update.

A good experiment: play the podcast, set **Barge-in from** to VAD Multi Speaker, then to VAD Voice Focus, and watch the two lanes and the agent.
