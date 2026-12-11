# Protocol-model demo dialogues: long version

These are longer, more realistic versions of the dialogues in `demo_dialogues.md`. Each runs 8–9 lines and covers how the symptoms started, history and medications, vitals, assessment findings and treatment.
They were chosen the same way: 10 candidates per protocol were scored against the DKEC-TinyClinicalBERT model, and the top 3 of each are listed here.
Each line is appended to the running narrative, the model re-runs after every line, and speaker labels are not fed to it.
In the per-line trace, each number is the target protocol's score after that line. ✗ marks a line where a different protocol was top-1.

Press Stop and then Start between scenarios. Stop discards the running narrative and reloads the protocol model, which takes about 10 seconds.

---

## Chest Pain – Cardiac Suspected (protocol 2-1)

### CP-A
- **EMT:** Good afternoon sir, what's the problem today?
- **Patient:** My chest hurts and I feel weak.
- **EMT:** When did it start, and what were you doing?
- **Patient:** About an hour ago. I was just sitting at my desk.
- **EMT:** Does the pain radiate anywhere?
- **Patient:** To my left arm and between my shoulder blades.
- **EMT:** Do you smoke or have any heart problems?
- **Patient:** I smoke a pack a day and I have high cholesterol.
- **EMT:** Okay, we'll do a 12-lead now and give you aspirin.

`✗ → 0.99 → 1.00 → 0.99 → 1.00 → 0.79 → 0.99 → 1.00 → 1.00`

### CP-B
- **EMT:** Hello ma'am, what's bothering you today?
- **Patient:** I'm having chest pain and my heart feels like it's racing.
- **EMT:** Can you point to where it hurts?
- **Patient:** Here, in the middle of my chest. It goes up into my neck.
- **EMT:** How long has it been going on?
- **Patient:** Maybe thirty minutes. I took an aspirin before you got here.
- **EMT:** Your pulse is 112, blood pressure 170 over 95. I'm going to do a 12-lead and give you nitroglycerin.
- **Patient:** Okay, thank you. I'm really scared.

`✗ → 1.00 → 1.00 → 1.00 → 1.00 → 1.00 → 1.00 → 1.00`

### CP-C
- **EMT:** Sir, I'm with EMS. What's going on?
- **Patient:** I've had this chest discomfort since I woke up.
- **EMT:** How would you describe it?
- **Patient:** Like a dull ache with some pressure. It goes into my left arm.
- **EMT:** Rate it from one to ten.
- **Patient:** Around a six.
- **EMT:** Any shortness of breath or nausea?
- **Patient:** A little nauseous, but no trouble breathing.
- **EMT:** I'm going to get a 12-lead ECG and have you chew 324 milligrams of aspirin.

`✗ → 1.00 → 1.00 → 1.00 → 1.00 → 1.00 → 1.00 → 0.99 → 0.99`

---

## Cardiac Arrest (protocol 2-7)

### CA-A
- **EMT:** Hello, rescue squad! Where is she?
- **Bystander:** In the living room! She just collapsed and I started CPR.
- **EMT:** Ma'am, can you move aside? Checking for a pulse. No pulse and she isn't breathing. Starting CPR.
- **EMT:** Medic 427 to dispatch, we confirm the code. Patient is pulseless and apneic, CPR in progress.
- **EMT:** Attaching the AED pads now.
- **EMT:** AED is advising a shock. Everyone clear! Shock delivered, resume compressions.
- **EMT:** I'll get the bag valve mask and ventilate between compressions.
- **EMT:** I'm going to establish IV access for epinephrine.

`✗ → ✗ → 0.42 → 0.96 → 0.99 → 1.00 → 1.00 → 1.00`

### CA-B
- **Bystander:** Please hurry, he stopped breathing!
- **EMT:** Sir! Sir! How long has he been down?
- **Bystander:** About five minutes. He grabbed his chest and fell.
- **EMT:** No pulse. He's in cardiac arrest, starting CPR.
- **EMT:** AED is on. Analyzing. Shock advised. Clear!
- **EMT:** Shock delivered. Continue compressions for two minutes.
- **EMT:** Starting an IO line. Give one milligram of epi.
- **EMT:** Let's switch compressors.

`✗ → ✗ → ✗ → 1.00 → 1.00 → 1.00 → 1.00 → 1.00`

### CA-C
- **EMT:** What's going on?
- **Bystander:** My grandmother is 86. I found her on the floor and she's not breathing.
- **EMT:** Ma'am, can you hear me? Checking for breathing and a pulse.
- **EMT:** She's pulseless and apneic. Starting compressions now.
- **Bystander:** I've been doing CPR like the 911 operator told me.
- **EMT:** Good job, we'll take over. Attach the AED pads.
- **EMT:** Firefighter, take over ventilations with the bag valve mask.
- **EMT:** I'm going to intubate her and then start an IV.

`✗ → ✗ → ✗ → 0.51 → 0.99 → 1.00 → 0.99 → 1.00`

---

## Stroke / TIA (protocol 3-5)

### ST-A
- **EMT:** Ma'am, what's going on?
- **Patient:** My left hand and leg feel numb and weak.
- **EMT:** When did this start?
- **Patient:** About twenty minutes ago, while I was cooking.
- **EMT:** Can you squeeze both my hands? Okay, your left grip is weak.
- **EMT:** Smile for me. The left side of your face is drooping a little.
- **EMT:** Any history of stroke or TIA?
- **Patient:** I had a mini stroke two years ago. I take blood thinners.
- **EMT:** We're going to take you to the stroke center right now.

`✗ → 1.00 → 1.00 → 1.00 → 1.00 → 1.00 → 1.00 → 1.00 → 1.00`

### ST-B
- **EMT:** What made you call?
- **Bystander:** My wife suddenly couldn't talk right and her face looks droopy.
- **EMT:** Ma'am, can you smile for me? The left side of her face is drooping.
- **EMT:** Hold both arms out. Her left arm is drifting down.
- **EMT:** When was she last known well?
- **Bystander:** About thirty minutes ago, at breakfast. She was totally fine.
- **EMT:** Does she have a history of stroke?
- **Bystander:** No, but she has atrial fibrillation.
- **EMT:** Stroke alert. We need to get her to a stroke center for a CT scan.

`✗ → 0.98 → 1.00 → 1.00 → 1.00 → 1.00 → 1.00 → 1.00 → 1.00`

### ST-C
- **EMT:** Ma'am, I'm an EMT. Can you tell me what happened?
- **Patient:** I was at the store and my arm went numb and I dropped everything.
- **EMT:** Which arm?
- **Patient:** My left one. And my face feels funny.
- **EMT:** Let me see you smile. Left side droop. Squeeze my hands. Left grip is weak.
- **EMT:** Is this the first time this has happened?
- **Patient:** I had something like this last month, but it went away in a few minutes.
- **EMT:** That sounds like a TIA. With these new stroke symptoms, we're calling a stroke alert.

`✗ → 0.79 → 0.93 → 0.99 → 1.00 → 1.00 → 1.00 → 1.00`

---

## Opioid Overdose (protocol 7-1)

### OD-A
- **EMT:** What happened?
- **Bystander:** I found my friend passed out on the bathroom floor. I think he used heroin.
- **EMT:** Sir, can you hear me? He's unresponsive to pain.
- **EMT:** Breathing is slow and shallow, about six times a minute. Pupils are pinpoint.
- **Bystander:** There was a needle next to him.
- **EMT:** Oxygen saturation is 80 percent. I'm going to ventilate him with the bag valve mask.
- **EMT:** Giving 4 milligrams of Narcan intranasal.
- **EMT:** He's starting to breathe on his own and opening his eyes.

`✗ → 0.98 → 0.99 → 1.00 → 1.00 → 1.00 → 1.00 → 1.00`

### OD-B
- **EMT:** What's going on?
- **Bystander:** My friend took something at the party and passed out.
- **EMT:** Sir, can you hear me? Unresponsive to voice and pain.
- **EMT:** Breathing is slow and shallow. Pupils are pinpoint.
- **Bystander:** I think it was heroin. He shot up about twenty minutes ago.
- **EMT:** Opioid overdose. Ventilating with the bag valve mask.
- **EMT:** Giving 2 milligrams of naloxone intranasal.
- **EMT:** He's waking up. Sir, you overdosed on heroin, we're taking you to the hospital.

`✗ → ✗ → 0.65 → 0.90 → 0.95 → 0.94 → 1.00 → 1.00`

### OD-C
- **EMT:** Sir! Sir! Wake up!
- **Bystander:** He's been like this for ten minutes. He uses opioids.
- **EMT:** Unresponsive, respiratory rate four, lips blue.
- **EMT:** Pinpoint pupils. Suspected opioid overdose.
- **EMT:** Opening the airway and bagging him.
- **EMT:** Administering 4 milligrams of Narcan.
- **Patient:** What's going on?
- **EMT:** You overdosed. Your breathing is better now.

`✗ → ✗ → 0.61 → 1.00 → 1.00 → 1.00 → 1.00 → 1.00`
