# Tyto live demo

[Open staging](https://ai-coustics-tyto-demo--tyto-demo-stg.modal.run/). Use Chrome, allow the mic and use fictional details. Calls use paid services and are recorded temporarily in this browser session.

## Sound check

Press **D** and choose **Stack > Cascaded**. Under **Turns**, check that **Tyto acts on the call** is on, the ask threshold is **0.40** and any manual tuning is reset. Close the panel with **D**. Choose **Settings > Rehearsal input > Mic only**. Start a call and wait for Maya to finish her greeting. The first score arrives after at least eight seconds.

Tell the audience, “I’m speaking live. I can mix sounds into my microphone so we can hear the same conditions again. Tyto and the agent get the same audio. The score in the middle shows the risk of the agent mishearing me.”

## Three sounds to demonstrate

Pick one effect at a time. Start on mic only. For the clearest comparison, use a fresh call for each effect. On one call, press **0** between effects and let the readings settle.

| Key | What to say | What to do |
| --- | --- | --- |
| **1** Voices | “Interfering speech is another voice that could be mistaken for my answer.” | Pause for ten seconds so the background voices come through. Look for **Listen for your pause** and **Wait for four words**. |
| **6** Reverb | “Sound bounces off the walls and lingers between words. That can be a clue that I’m far from the mic.” | Speak in full sentences for 10 to 15 seconds. On playback, listen to the end of each phrase. |
| **5** Noise | “A fan or passing traffic can cover up sounds in a word.” | Pause to let the fan come through, then speak normally. |

Select an effect in **Settings** for a short explanation or hover over the metric when it appears. A strong reading can coexist with clear speech and low risk. When risk rises and there is a clear cause, that cause appears beside the score. More than one sound can be present. The agent waits for evidence in the caller's own voice before asking them to move closer.

The added audio is audible on playback. The keys change the sound reaching the agent, and the scores and decisions come from that audio. **0** restores the mic. Hanging up also clears the effect.

## Show what changes

1. In **Settings**, turn off **Tyto acts on the call**, select **1 Voices** and call. After the greeting say “Hi, I’d like to update the card on my account.” Pause for about 15 seconds. Point to **Watching only**, then hang up.
2. Turn actions on, select **1 Voices** again and repeat the opening. Wait for the four-word rule. Say “Wait” during an ordinary reply, then “Wait, I need to correct those digits.” A short interruption can be ignored while a longer one gets through. Wait for any protected spoken request to finish first.
3. Press **0** to return to the mic. Give the name Alex Morgan, digits four seven two nine and expiry March twenty twenty-nine when asked. To demonstrate missing words, press **3** and keep speaking for 10 to 15 seconds. Press **0** and repeat clearly. The agent may request a repeat, read the answer back or hold the update. The card update and text link are simulated.
4. Hang up and click a decision under **What the agent did** to play the lead-up. Compare with the earlier call under **All calls > Most recent**. Stay on the same hostname and browser.

## If a cue does not land

- Check the rehearsal badge, individual readings and the action switch. Give the five-second audio window time to change. The ask threshold governs spoken requests. Changes to interruptions can happen earlier.
- **2** adds a dense crowd. **4** makes your mic very quiet. Press **0** before repeating a detail.
- **Ignored** means the agent rejected an interruption. **Speech overlap** means a detector heard speech without a proposed turn. **Cut off** means the reply stopped. Identifying the speaker is an estimate.
- If a service is unavailable, use the scripted sample. Its settings are read-only. For the live demo, check the physical mic and speakers in the venue.
