# Protocol-model demo dialogues

These dialogues were chosen by scoring against the DKEC-TinyClinicalBERT protocol model. There were 10 candidates per protocol, and the top 3 of each are listed here.
The scoring replicates `protocol_manager.py`: each line is appended to the running narrative, the model re-runs after every line, and speaker labels are not fed to it.
In the per-line numbers, `p` is the target protocol's sigmoid score after that line. ✓/✗ shows whether the target was the top-1 prediction.

Press Stop and then Start between scenarios. Stop discards the running narrative and reloads the protocol model, which takes about 10 seconds.

---

## Chest Pain – Cardiac Suspected (protocol 2-1)

### CP-A
- **EMT:** Ma'am, tell me about your chest pain.
- **Patient:** It's a tingling in my chest going toward my left arm, about a two out of ten.
- **EMT:** Any shortness of breath?
- **Patient:** No, just a cough.

`✓ 0.35 → ✓ 0.86 → ✓ 0.98 → ✓ 0.96` (runner-up 0.002)

### CP-B
- **EMT:** Ma'am, are you having chest pain right now?
- **Patient:** Yes, it feels like squeezing, and my left arm is tingling.
- **EMT:** When did it start?
- **Patient:** About thirty minutes ago. I'm sweating and feel sick to my stomach.

`✓ 0.99 → ✓ 0.90 → ✓ 0.92 → ✓ 0.90`

### CP-C
- **EMT:** Sir, what made you call 911?
- **Patient:** I have this crushing chest pain and I feel sweaty and nauseous.
- **EMT:** Okay, we're going to get a 12-lead ECG and give you aspirin to chew.
- **Patient:** Thank you. The pain is going up into my jaw.

`✗ → ✓ 0.85 → ✓ 0.99 → ✓ 0.99`

---

## Cardiac Arrest (protocol 2-7)

### CA-A
- **EMT:** How long has she been down?
- **Bystander:** About five minutes, I called 911 right away.
- **EMT:** She's in cardiac arrest, no pulse. Starting CPR.
- **EMT:** I'm going to intubate and get IV access for epinephrine.

`✗ → ✗ → ✓ 1.00 → ✓ 1.00`

### CA-B
- **EMT:** What's going on?
- **Bystander:** My husband stopped breathing, he's turning blue!
- **EMT:** He's pulseless. Starting compressions, get the AED.
- **EMT:** Rhythm is v-fib, shocking at 200 joules.

`✗ → ✗ → ✓ 1.00 → ✓ 1.00`

### CA-C
- **EMT:** What happened?
- **Bystander:** He grabbed his chest and fell down, now he's not breathing.
- **EMT:** Checking for a pulse. No pulse. Begin chest compressions.
- **EMT:** I've got the bag valve mask, ventilating after thirty compressions.

`✗ → ✗ → ✓ 0.21 → ✓ 0.98`

---

## Stroke / TIA (protocol 3-5)

### ST-A
- **EMT:** Ma'am, follow my finger with your eyes.
- **Patient:** Everything is blurry and the room is spinning.
- **EMT:** Smile for me. Your face is drooping on the right. Squeeze my hands.
- **EMT:** Weak grip on the right side and trouble speaking. Stroke alert.

`✓ 0.95 → ✓ 0.97 → ✓ 1.00 → ✓ 1.00`

### ST-B
- **EMT:** What happened?
- **Bystander:** He was talking and then his speech got slurred and he dropped his coffee.
- **EMT:** Smile for me. Okay, there's facial droop. Raise both arms.
- **EMT:** Right arm drift. Positive Cincinnati stroke scale, last known well 20 minutes ago.

`✗ → ✓ 0.26 → ✓ 0.93 → ✓ 1.00`

### ST-C
- **EMT:** Sir, what's going on today?
- **Patient:** My words are coming out wrong and my right arm feels weak.
- **EMT:** Can you smile for me and raise both arms?
- **EMT:** His face is drooping on one side and his right arm drifts down.

`✗ → ✓ 0.74 → ✓ 0.93 → ✓ 1.00`

---

## Opioid Overdose (protocol 7-1)

### OD-A
- **EMT:** Sir! Sir! Unresponsive, snoring respirations.
- **Bystander:** We found this syringe and a spoon next to him.
- **EMT:** Pinpoint pupils, suspected opioid overdose. Drawing up naloxone.
- **EMT:** He's breathing better and opening his eyes.

`✓ 1.00 → ✓ 1.00 → ✓ 1.00 → ✓ 1.00`

### OD-B
- **EMT:** What happened?
- **Bystander:** I found my friend on the bathroom floor, I think he used heroin.
- **EMT:** He's unresponsive, breathing slow, and his pupils are pinpoint.
- **EMT:** Giving 4 milligrams of Narcan intranasal.

`✗ → ✓ 0.97 → ✓ 1.00 → ✓ 1.00`

### OD-C
- **EMT:** Ma'am, what happened?
- **Bystander:** I think she overdosed, she's done this before.
- **EMT:** On what?
- **Bystander:** Opioids. She uses heroin and fentanyl.

`✗ → ✓ 1.00 → ✓ 1.00 → ✓ 1.00`
