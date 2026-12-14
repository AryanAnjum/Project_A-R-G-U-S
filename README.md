<div align="center">

# ❖ A . R . G . U . S

**Egocentric video understanding · speech in, speech out · sign language translation · runs offline on one consumer GPU**

[![Stack](https://img.shields.io/badge/Stack-FastAPI%20%7C%20PyTorch-black?style=flat-square&logo=python)](#setup)
[![Model](https://img.shields.io/badge/Core-Qwen2--VL--2B%20%7C%20Whisper%20%7C%20ARGUS--SLT-black?style=flat-square)](#models)
[![License](https://img.shields.io/badge/License-MIT-white?style=flat-square)](LICENSE)

</div>

A.R.G.U.S. sees what you see and answers out loud. A PC server runs a fine-tuned Qwen2-VL
vision-language model, Whisper speech recognition, a local Piper voice and the ARGUS-SLT
sign language translator. A web dashboard and an Android companion app
([A.R.G.U.S-Android](https://github.com/AryanAnjum/A.R.G.U.S-Android)) talk to it over WebSockets.

Developed and measured on an RTX 5060 Ti (16 GB) under Windows.

## Modes

| Mode | What it looks at | What it does |
| --- | --- | --- |
| **Screen** | This PC's screen (DXCam, MSS fallback). On a phone: that phone's own screen, never its camera | Casual copilot for whatever is on screen |
| **Live** | The chosen camera: PC webcam, head-mount camera or phone camera | Conversational companion. Also does the assistive jobs: reads text, money (Taka) and medicine labels, counts people and fingers, says how far something is |
| **Assistive** (the **Guide** button) | Camera | Acts as the eyes of a blind user: walking guidance with directions and distances, fast obstacle warnings, "where is the door?" finding at home, a hands-free **Guide** mode, medicine label reader (name, strength, dose, expiry), hazard beep, Bangladeshi Taka reader |
| **Sign** | Camera | Translates continuous sign language into text and speech. German Sign Language (DGS) and Bangla Sign Language (BdSL) |

**Questions about what you see (Screen, Live and Assistive).** Every question is answered from a picture taken
when you ask it (the screen as it is now, at up to 1280 px), and the model looks again instead of repeating an
earlier answer. Ask what it is (*"what am I watching?"*), how many (*"how many cats?"*), or ask it to explain
(*"what is Ramayana?"*, *"what breed is this cat?"*, *"analyse this chart"*): after saying what is visible it
explains from what the fine-tuned model knows. *"How many fingers?"* is counted from the hand's joints
(MediaPipe hand landmarks, both hands), not guessed. Questions about the world rather than the picture
(*"what is the meaning of the word doomsday?"*) are answered from the model's knowledge. Asking the same
question again while ARGUS is still answering it doesn't start it over. The app's Info shows which model answers.

**OCR on demand.** Everyday questions use a 1024 px image so they answer quickly. When you
turn on the **OCR** button, or ask something like *"read this"*, *"what does it say"*,
*"read the label"* or *"how much money is this"*, that one question is answered from a full
1920 px image with a reading-focused prompt. The phone takes a sharp still photo for it.

## How a reply flows

```mermaid
flowchart LR
    MIC(PC mic) --> STT[Whisper small.en]
    STT --> ROUTER{Mode router}
    TYPED(Typed / phone prompt) --> ROUTER
    CAM(Screen or camera frame) --> ROUTER
    ROUTER --> VLM[Qwen2-VL-2B + ARGUS LoRA]
    VLM -- streamed sentence by sentence --> TTS[Piper voice]
    VLM --> UI(Dashboard / phone)
    TTS --> SPK(Speaker / phone)
    SIGNCAM(Camera ~12-14 fps) --> MP[MediaPipe Holistic]
    MP --> SLT[ARGUS-SLT]
    SLT --> UI
    SLT --> TTS
```

- **Streaming replies.** The model's answer is spoken one sentence at a time while the rest is
  still being generated, so you hear the start of the reply sooner.
- **Always listening.** The mic stays open while A.R.G.U.S. talks. *"Okay stop"* stops the voice and
  the generation at once, and a new question asked over it interrupts the old answer. It listens
  again the moment it stops talking. An echo filter ignores its own voice if you use loudspeakers.
- **Timing for every reply.** Each reply's stages (speech-to-text, first token, first sentence,
  voice synthesis, first audio, full reply) are shown on the dashboard and appended to
  `logs/latency.csv`, so latency figures come from real measurements.

## Models

- **Vision-language:** `Qwen/Qwen2-VL-2B-Instruct` in bf16 plus the ARGUS phased LoRA fine-tune
  (`argus_phased_adapters/part_5_adapter`, trained in five phases on a 500 GB LLaVA-OneVision
  subset with `train500.py`). The adapter is merged into the backbone at start-up, so every answer in every
  mode comes from the fine-tuned model; the server stops with an error if the adapter folder is missing. The
  start-up log says `Every answer comes from: Qwen2-VL-2B-Instruct + ARGUS fine-tune (part_5_adapter)`, and
  the app shows the same line under Info, Model.
- **Hands:** MediaPipe's hand landmarker (`models/hand_landmarker.task`, downloaded once, 8 MB) counts
  raised fingers.
- **Speech-to-text:** faster-whisper `small.en` on the GPU.
- **Voice:** Bangla: one adult male voice, Coqui TTS's `bn/custom/vits-male` (Mobassir Hossen, Apache 2.0)
  converted to ONNX (`models/voice/bn_male`, run by onnxruntime on the processor, no internet). English and
  German: [Piper](https://github.com/rhasspy/piper) (`en_US-ryan-medium`, `de_DE-thorsten-medium`),
  running locally; edge-tts (online) is the fallback.
- **Sign language:** ARGUS-SLT, see [`sign_language/README.md`](sign_language/README.md).
  On RWTH-PHOENIX-2014T it reaches test BLEU-4 20.54 ± 0.39 (3 seeds), above SignFormer-GCN's 19.75.

## Setup

**Prerequisites:** NVIDIA GPU with 8 GB or more of VRAM (16 GB recommended for sign language mode too), Python 3.10+, Windows for DXCam screen capture.

```bash
python -m venv ARGUS_venv
ARGUS_venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX 50-series needs CUDA 12.8 builds
pip install -r requirements.txt
```

Optional, for fast obstacle warnings while walking guidance runs: `python install_obstacles.py`
(see *Blind guide* below).

**Linux** (Ubuntu and others): `bash setup_linux.sh` once, then `./run_argus.sh`. See [LINUX.md](LINUX.md), which also covers using the phone apps from another network with Tailscale.

Put the fine-tune at `argus_phased_adapters/part_5_adapter` (or set `ARGUS_ADAPTER_PATH`), then:

```bash
cd src
python argus_desktop.py
```

This opens A.R.G.U.S. as a desktop app in its own window (or double-click `ARGUS.bat`). A
launch screen plays while the models load: the ARGUS eye draws itself, the name rises, and
five steps (vision model, hearing, screen and sign language, voice, warm-up) light up as each
one really loads, with a counter. Closing the window stops the backend. It is the same
backend the phone uses, so the desktop app and the Android app can be connected at the same
time. Add `--browser` to use the default browser instead, or run `python allnew.py` and open
`http://localhost:8000` as before.

The app itself is kept simple, in a Swiss poster style (12-column grid, paper or ink, one
orange signal colour):

- the **mode** in large type on the left (Guide, Live, Sign, Screen) with what you said and
  what ARGUS answered under it, in Bangla with the English beneath,
- the **voice blob** in the middle, which moves with your real microphone level while you
  talk and ripples while ARGUS speaks. Tap it to mute or unmute the microphone,
- the **camera** on the right (webcam, head-mount or phone). Click it to open it large,
- four **mode buttons** at the bottom. You can also say "guide me", "live mode", "sign mode"
  or "screen mode",
- **Info** at the top right opens the details: graphics memory, GPU temperature, first audio
  after a question, guidance time, graphics card, phones, camera, timings of the last reply,
  the conversation and the activity log.

The fonts (Inter, SIL Open Font License, `src/assets/fonts/OFL.txt`) are bundled, so the app
looks the same offline. 
### Connect a phone

The Android and iPhone apps are companions: they send your voice and the camera to this PC and
show and speak the answers. Every model runs on the PC, so the phone only needs to be on the
same Wi-Fi (or the PC on the phone's hotspot).

Press **Connect phone** at the top of the PC app. The panel shows:

- a **QR code** the phone app scans to connect,
- this PC's **address** to type in by hand (`<IP>:8000`, the app uses `ws://<IP>:8000/ws`),
- the **phones connected** right now and the mode each one is in.

The PC also announces itself on the network (Bonjour / mDNS, `_argus._tcp`), so the iPhone app
lists it under "PCs on this network" without typing anything. If a phone can't connect, allow
Python / A.R.G.U.S. through Windows Firewall on private networks. The code is in
`src/argus_connect.py`; it needs the small `segno` and `zeroconf` packages from `requirements.txt`,
and without them the panel still shows the address.

### Cameras: webcam, head-mount camera, phone

In Live, Assistive and Sign mode every device picks the camera it looks through:

| Where | Choices |
| --- | --- |
| PC app (dashboard / desktop app) | **Webcam** (the PC's own camera), **Head-mount** (the USB camera worn on the head), **Phone** (the connected phone's camera) |
| Phone app (Android, iPhone) | **Back**, **Front**, **Head-mount** |

The head-mount camera is a USB webcam (for example a Rapoo 1080p on a headband) plugged into the PC.
The server opens it itself (`src/argus_cameras.py`), so the phone can use it while you walk and
the phone shows its picture live. It is only switched on while somebody has Head-mount selected.
When the PC has more than one camera, choose which one is the head-mount camera in the menu under
the camera buttons (camera names need the optional `pygrabber` package; without it they show as
Camera 0, Camera 1). The choice is remembered in `argus_cameras.json`.

With **Phone** chosen on the PC, the PC's questions, walking guidance and sign language use the
phone's camera; the phone app keeps its camera on for that and sends about 8 pictures a second, so
the PC shows it as video. The live views (head-mount on a phone, phone or head-mount in the PC app)
ask the PC for "the next picture after the one I have", so they follow the camera without a timer. A question never silently falls back
to another camera: if the chosen one has no picture, ARGUS says which camera to check.

**Screen mode on a phone** looks at that phone's screen. Tap **Share screen** in the app (Android
asks for permission; on iPhone pick **ARGUS Screen** and press Start Broadcast), then open any app
and ask "Hey Argus, what's on my screen?".

### Language: Bangla by default, English with one button

ARGUS speaks, answers and listens in **Bangla (বাংলা) by default**, in every mode: Screen, Live,
Assistive (walking guidance, medicine and money reading) and Sign, and its own messages too.
Press **English** to switch that device fully to English (speaking, answers and listening).

| Where | How to switch |
| --- | --- |
| PC app | **বাংলা / English** buttons at the top right |
| Phone app (Android, iPhone) | the **বাং / EN** buttons at the top, or Settings → Language |
| By voice or typing | *"Argus, speak English"* / *"বাংলায় বলো"* |

Each phone has its own language, and the PC app has its own, so one can be Bengali while the other
stays English. The choice is remembered.

How it works (`src/argus_language.py`): the vision model and the guidance rules keep working in
English. Just before a sentence is spoken to a Bangla listener it is turned into Bangla:

1. fixed sentences (mode names, guidance instructions such as "move a little to your left", error
   messages) come from a hand-written table, and obstacle warnings ("Careful! There is a car ahead
   of you") are built from a word list, so these need no model and are instant;
2. everything else, mainly the model's own answers, is translated sentence by sentence **online with
   Google Translate** while the PC has internet (about 0.2 s a sentence, and much better Bangla), and
   otherwise by the offline backup below. Set `ARGUS_TRANSLATE=offline` to never send text online.
3. **Offline backup: NLLB-200** (`facebook/nllb-200-distilled-600M`), which runs on this PC. It is
   only downloaded and loaded when online translation does not work (about 2.5 GB, once) and takes
   about 1.3 GB of VRAM. Every minute ARGUS tries online again. Until the backup is ready,
   answers stay in English and the app shows "Downloading Bengali… 40%". On a graphics card with
   less than 1.8 GB free (an 8 GB card with every other model loaded) it runs on the processor
   instead, which is a little slower per sentence and leaves the card to the other models.

**The one-time download** (only for the offline backup). ARGUS fetches the model itself into `models/nllb-200-distilled-600M/`,
so the PC needs internet the first time Bengali is chosen. If the connection drops, press **বাংলা** again and it continues where it stopped.
If the app says *"Bengali couldn't download"*, this PC cannot reach `huggingface.co`: check its
internet (a phone hotspot is fine), then press **বাংলা** again. For a PC without internet, copy that
folder from a PC that has it. This download does not use the Hugging Face cache, so it also
works in the installed desktop app, which keeps the Hugging Face libraries offline. NLLB-200 is
published only as `pytorch_model.bin`, which the Hugging Face library refuses to open with PyTorch
older than 2.6, so after the download ARGUS rewrites it once as `model.safetensors` (same numbers,
about a minute). Nothing has to be upgraded.

The chat shows the Bangla sentence with the English answer below it in smaller text.

**Bangla voice.** ARGUS has exactly one Bangla voice, a calm adult male voice, for answers, guidance,
warnings and the phones' status sentences alike. Before, Bangla used the online Microsoft voice and,
whenever the internet stalled, a second offline voice (MMS), so a walk test heard two different people
taking turns. Now it is Coqui TTS's Bangla male VITS voice (`tts_models/bn/custom/vits-male` by Mobassir
Hossen, [comprehensive-bangla-tts](https://github.com/mobassir94/comprehensive-bangla-tts), Apache 2.0),
converted to ONNX with `tools/make_bangla_voice.py`. It lives in `models/voice/bn_male/` (about 115 MB, in
the ARGUS zip; too big for GitHub) and runs on the processor with onnxruntime (installed with piper-tts):
no internet and no graphics memory, about a third of a second for a short sentence. Digits are read as
Bangla words and Latin capitals letter by letter (*PC* is *পি সি*); other English words are skipped. Every
sentence gets the same loudness. The black window shows `[TTS] Bangla voice: 280 ms`.

If the folder is missing, cut short, or onnxruntime cannot start (on Windows that is usually a missing
Microsoft Visual C++ Redistributable), the PC still shows Bangla but **speaks English**: answers, walking
guidance and warnings alike, never silence. It says so out loud once ("The Bangla voice is not working on
this PC, so I will speak English"), the header shows a red "No Bangla voice on this PC" note, and Info > Bangla
voice says what to copy or install. Copy the folder in and ARGUS speaks Bangla again within 20 seconds.
(Before, such a PC showed every Bangla warning of a walk and said none of them.)

**Check a PC.** Double-click `CHECK_ARGUS.bat` in the ARGUS folder (or run `python tools/check_argus.py` with
the venv on). It changes nothing and lists, with the fix for each: the program files (compared with the
build's file list), the Bangla voice (it plays a test sentence), the English voice, the fine-tune and the other
models, the Python packages, the GPU, the speakers and microphone, the internet that Bangla listening needs,
and the `ARGUS_` settings. The list is saved as `ARGUS_check_<PC name>.txt` and `.json`; copy the `.json` of a
PC where everything works into another PC's ARGUS folder and run the check there: it also lists every item
that works on the first PC and not on this one.

**Sign mode** speaks the listener's language: Bangla signs are spoken as they are, German signs are
translated into Bangla (or English, with English chosen).

**Speaking Bangla.** With Bangla chosen (the default), ARGUS understands spoken Bangla in every mode:

| Say | What happens |
| --- | --- |
| *"Hey Argus"* / *"হেই আর্গাস"* and a question in Bangla | the question is translated to English for the model, the answer is spoken in Bangla |
| *"পথ দেখাও"* / *"আমাকে গাইড করো"* / *"গাইড"* / *"guide me"* | walking guidance starts |
| *"গাইড বন্ধ করো"* / *"আমি পৌঁছে গেছি"* | walking guidance stops |
| *"দরজা কোথায়?"* / *"ফ্যানের সুইচটা কোথায়?"* | finds it and guides the user to it (see *Blind guide*) |
| *"পেয়েছি"* | stops looking for it |
| *"থামো"* / *"চুপ করো"* | ARGUS stops talking |
| *"আবার বলো"* | ARGUS repeats the last thing it said |
| *"বিদায়"* | ARGUS goes to sleep |
| *"ইংরেজিতে কথা বলো"* | back to English |

**"Hey Argus" while listening in Bangla.** A Bangla speech recognizer writes "Hey Argus" in many
ways (হেই আর্গাস, হে আগাস, আরিগাস, agus, augus, agas...). ARGUS writes each word out in Latin
letters and checks whether it *sounds* like "argus" (a/o/e, maybe r, g, a vowel, s), so any of these
wake it: *Hey Argus, Hey Agus, Augus, Arigus, Agas, Argos, Arkus, August*. The wake word has to start
the phrase (after "hey", "hi", "ok", "হেই", "এই"...), so an "Argus" in the middle of a sentence, or
similar Bangla words like আকাশ, do not wake it. The PC and both phone apps use the same rule
(`find_wake` in `src/argus_language.py`, `Commands.findWake` in the apps).

The English commands keep working too. On the PC microphone the Bangla is recognized online with
Google's speech recognition (the same service the SpeechRecognition library already uses), next to
Whisper, which still listens for "Hey Argus" and the English commands. When ARGUS is asleep and
Whisper hears only "Hey ..." it could not place (for example "Hey, I guess" for "হে আগাস"), the
short phrase is also checked with the Bangla recognizer. Without internet the PC
microphone understands English only and says so. The phones use their own Bangla speech recognition
(Android: Google, `bn-BD`; iPhone: Apple's, when the iPhone has Bangla). Set `ARGUS_BANGLA_STT=off`
to keep the PC microphone English-only. Typed Bangla questions work in every mode.

While ARGUS is speaking Bangla on the PC, only stop words (*"থামো"*, *"okay stop"*) and *"goodbye"*
interrupt it, so it does not answer its own voice; wait for it to finish, or use earphones.

**First run needs internet once.** It downloads Qwen2-VL, Whisper, the Piper voices and the
MediaPipe holistic model. After that everything runs offline. The Piper voices go to
`models/piper/`, and you can copy the `.onnx` and `.onnx.json` files there by hand instead.

### Blind guide (Assistive mode)

Made to be used by a blind person with the phone hanging on the chest (back camera looking ahead)
and earphones. Everything works by voice, in Bangla or English.

**Walking guidance** (*"guide me"*, *"guide"*, *"পথ দেখাও"*, *"গাইড"*) has three layers:

1. **Depth warnings** (`src/argus_depth.py`). A small depth model (Depth Anything V2 Small, about 100 MB,
   about 15 ms a picture on the GPU) tells how far every part of the picture is, whatever the thing is.
   A walk-test video showed what the object detector misses: a pole straight ahead, a brick pillar, the
   counter of a food stall, a glass door, a kiosk, a wall. Something upright within about two and a half
   metres in the walker's way, in two of the last three pictures, is one warning, with the more open side:
   *"Careful! Pole ahead. Go right."* (*"সাবধান! সামনে খুঁটি। ডানে এগোন।"*), *"Stop!"* when it is closer
   than about 1.5 m. It is named from the detector's box over it, else the vision model's word for what is
   ahead (pillar, glass door, stall, wall...), else *"pole"* for a thin upright thing and *"obstacle"*. One
   thing in the way is one warning until the way is clear again, and the side does not flip. It downloads
   once into `models/Depth-Anything-V2-Small-hf` the first time guidance starts (internet needed once);
   `ARGUS_DEPTH=0` turns it off. Tuned frame by frame on the walk video: the pole, the pillar, the stall,
   the glass door and people close ahead count; a wall running alongside and the open courtyard do not.
2. **Fast obstacle warnings** (`src/argus_obstacles.py`). A small object detector (YOLO11s, COCO
   classes) checks every camera picture, about 5 times a second, about 10 ms each on the GPU, for
   cars, buses, motorbikes, dogs, chairs, tables and people. A car, bus or motorbike that grows quickly
   in the picture is coming closer: *"Stop! Car coming. Stand still."* **People** are counted and
   followed from picture to picture, so ARGUS says how many there are and what they are doing, like a
   companion: people walking away ahead of the walker get no warning (*"সামনে তিনজন মানুষ, হেঁটে চলে
   যাচ্ছেন।"* in the calm line); people walking toward the walker are told about from about four metres
   with the side to keep to (*"সাবধান! দুইজন মানুষ আপনার দিকে হেঁটে আসছেন। বামে এগোন।"*); someone standing in
   the way about one step ahead gets *"থামুন! ঠিক সামনে একজন মানুষ দাঁড়িয়ে আছেন।"* and, if they are still
   there two seconds later, which way to go. Once the way is free again: *"এখন পথ ফাঁকা। হাঁটতে পারেন।"*
   ("Way clear now. You can walk."). *"How many people are in front of me?"* (*"কয়জন মানুষ আমার সামনে?"*) is
   answered at once from the detector, not from a model look.
3. **The vision-language model** about a second after each look, for a short calm line from a fixed list
   of words, each with its own fixed Bangla: *"Path clear, walk straight."* only when the depth model sees
   nothing in the way for about four metres, *"Two people ahead, walking away."* with people in view,
   *"Ahead, shop."*, *"Ahead, glass door."*, *"On your left, door."*. Roads and vehicles are named only
   when the detector has seen a vehicle in the last few seconds (the walk video heard *"Now by a road"* and
   *"side street ahead"* on a campus). Without the depth model it also warns about walls and closed doors.

**Stairs** have their own check: every guidance look also asks the model about the middle of the picture,
*"Are there stairs or steps in this photo?"* and, every other look, *"Are there stairs going down in front
of me?"* (seen from the top, stairs look like a floor with lines). Up or down is two separate questions,
and the direction is only said when exactly one of them says yes; otherwise just *"Careful! Stairs
ahead."*. The stairs warning comes before any people warning (a walk test went down a staircase while
*"Stop! Person ahead."* kept the stairs unsaid). Stairs seen in two looks running are said once per
staircase, as a warning without a side, because the walker decides whether to take them:
*"Careful! Stairs ahead, going up."* (*"সাবধান! সামনে উপরে ওঠার সিঁড়ি।"*), *"...going down."* (*"নিচে
নামার সিঁড়ি"*). On the stairs, the walls and railings next to the walker are not warned about.

ARGUS does not say where the walker is while guiding (*"Now in the classroom"* was often wrong and not
wanted); ask *"where am I?"* for that.

Everything is said in a few words, because a long sentence is still playing when the walker has
already moved on (a blind tester asked for exactly this). Guidance is spoken sentence by sentence, and
the parts it says again and again are made into sound when guiding starts, so they play at once.

The user can ask anything at the same time, without "Hey Argus" while guiding (*"where am I?"*, *"am I
in the bathroom?"*, *"আমি কি বাথরুমে?"*, *"what colour is the car?"*): questions go first, and calm
guidance keeps quiet while the phone hears the user talking (`user_speaking`) and while it is still
speaking an answer; only warnings interrupt. *"Where am I?"* names the room with one short look.
On the PC microphone, while guiding, a phrase is answered only when it asks something (a question word,
*"tell"*, *"describe"*, *"বলো"*, or *"Argus"*): *"আমি কোথায়?"*, *"what car?"* right after *"Stop! Car
ahead."*, *"কতজন মানুষ?"*, *"which colour?"*. ARGUS is talking nearly all the time while guiding, so a
question spoken over its voice is taken when it has a question word ARGUS did not just say (its own
*"থামুন! সামনে একজন মানুষ।"* heard back is not). The answer comes from the vision model with the newest
picture, and guidance goes on after it. Other talk (*"thank you"*, people nearby) is not answered.
A question about what ARGUS just warned about (*"কি রঙের ট্রাক?"* ten seconds after *"Stop! Truck
coming."*, when the truck has gone by) is asked about the warning's own picture, cut around the truck
(for 30 s, `ARGUS_WARN_MEMORY`), unless the detector still sees it. Questions while guiding use the
guidance look's picture size and a short answer, and an answer whose first word has not come after 12 s
(`ARGUS_FIRST_WORD_LIMIT`; a full graphics card on Windows gets very slow instead of failing) is stopped
with *"Sorry, I could not answer in time. Please ask me again."*, so guidance never stops for it.
Colour and vehicle questions in Bangla (*"কি কালারের গাড়ি?"*, *"ট্রাকটা কোন রঙের?"*, *"কোন গাড়ি?"*) have a fixed
English form, and right after a warning they are about the warned vehicle even when another one is in view.
Count questions (*"কয়জন মানুষ আমার সামনে?"*, *"সামনে কয়টা গাড়ি?"*) have one too (*"How many people are in front
of me?"*), so they need no online translation. A question waiting for the vision model stops a guidance
look that is still running (the look is only a few seconds old and is made again after the answer), so
the answer starts within about a second instead of after the look and its side checks.

**The PC microphone at normal loudness** (`src/argus_mic.py`). speech_recognition's own listener raises
its "is this speech?" level whenever it hears a steady sound below it. While guiding, ARGUS talks every few
seconds through the loudspeakers, and that level climbed until only a shout started a phrase. ARGUS now
keeps one microphone stream open all the time and decides for itself: the room level is measured only
while ARGUS is quiet (a low percentile of the last few seconds, so speech does not raise it); while ARGUS's
voice plays, a phrase must be louder than ARGUS's own voice as the microphone hears it (learned from the
playback); the moment ARGUS stops, the room level counts again. Half a second before the start is kept (the
first syllable is often quiet), and a quiet phrase is made louder before Whisper and Google hear it. While
guiding, a phrase is at most 10 s. The log shows `[AUDIO] Microphone calibrated: room level 80, speech
starts above 160.` at start and `[AUDIO] Phrase 1.6 s, loudest 300` for each phrase; speech just under the
start level for a while is logged once a minute with a hint. Earphones are still best: over the loudspeaker,
a question spoken while ARGUS is talking must be louder than ARGUS. `ARGUS_MIC_LISTENER=sr` goes back to the
old listener.

On a street (the detector saw a vehicle or a traffic light lately) each guidance look also asks *"Is there a
zebra crossing in this photo?"* about the lower middle of the picture; two yeses running give *"Careful!
Zebra crossing ahead."* once per crossing (`ARGUS_CROSSING_CHECK=0` turns the check off). A traffic light
the detector sees, street lights, construction (cones, road work) and parked scooters are named in the calm
lines. *"Path clear, walk straight."* is said once, and again only after something else was said; any
other calm line at most every 20 s (`ARGUS_GUIDE_REPEAT`). Whatever the model calls the middle part
(*"Ave:"*, *"Alden:"*, *"Amenities:"*, *"Straight Ahead:"*), it is read as ahead.
*"Am I through the door?"* (*"আমি কি দরজা পার হয়েছি?"*) looks for the door: *"Not yet. Door a little to
your left, three steps."*, *"You are at the door."* or *"No door in front of you. You are in the
kitchen."*

The small model mixes up left and right, so a side is never taken from its answer alone: for a door or
a door handle at the side, and for things the finder looks for, each half of the picture is
asked *"Is there a door handle in this photo?"* and the side is said only when one half says yes
(*"Stop! Closed door ahead. Handle on your right."*). A new calm line comes at most 3 s after the last
one (`ARGUS_GUIDE_CALM_GAP`), the same one at most every 6 s, which leaves quiet gaps for questions.

**Where the user is** (`src/argus_scene.py`). ARGUS keeps track of the place the camera shows: a short
look (*"Which room or place is this?"*) before a walking or crossing question when the last look is old, checked against the detector (a bed, sofa, TV or toilet means inside; a car,
bus, truck, motorbike or traffic light means a road may be near, and that always wins). Indoors there is
no road, car or crossing talk: *"Is it safe to cross?"* in a bedroom gets *"You are indoors, in the
bedroom. There is no road here."*, answers leave out sentences about roads and traffic, guidance leaves
out roads and cars the model imagined, and the detector's *"Car coming"* is not said when both the model
and the detector see a room (a car on a TV). A new room needs two of the last three looks, and while the
newest look sees another room (walking from one room into the next) answers say just *"You are indoors."*

**How fast guidance is.** ARGUS looks again about a second after each look (`ARGUS_GUIDE_INTERVAL`,
was 2.5 s), at 768 px (`ARGUS_GUIDE_LOOK_PX`), without waiting for its own voice to finish, stops the model
as soon as the three parts are written (also when it names the middle *"Aisle:"*, *"Avenue:"* or *"Path:"*,
at most 32 words), checks which side is open at 448 px (`ARGUS_SIDE_LOOK_PX`), says stairs as soon as the
stairs check sees them (before the main look), speaks guidance 30% faster (`ARGUS_GUIDE_TTS_RATE`), and drops a calm line whose picture is more than 3 s old when it
is ready, or 4.5 s old when its voice is ready (`ARGUS_GUIDE_STALE`, `ARGUS_GUIDE_LATE`). A warning whose
picture is more than 2.5 s old by the time it would play is dropped too (the walker has passed it), and
the next picture that still shows the thing warns again at once. In a walk test the lines came later and
later until the walker was long gone from the place they were about. Each line's time from the camera picture to its voice is in
the PC's log as `[GUIDE TIMING]`, and the phone and the dashboard show it as **Guide** while guiding.
Calm lines wait until ARGUS stops talking, so the whole how-to (*"Hold the camera at chest height..."*,
about 7 s in Bangla) is said only the first time (again after half an hour); after that guiding starts
with just *"Guiding you."*

On the phone, a phrase that starts while ARGUS's own voice is playing on the loudspeaker is taken as
ARGUS's echo and dropped, unless it has *"Hey Argus"* in it, or is the user's own *"stop"* or *"torch
on"*. With earphones nothing is dropped. So: ask in ARGUS's pauses, or say *"Hey Argus"* first. The PC
checks again: a question heard without *"Hey Argus"* that is made of what ARGUS sent that phone to say in
the last 12 s, in ARGUS's word order (a sound off counts: *"সামনে মেশিন"* for *"সামনে বেসিন"*), is not
taken, and ARGUS keeps talking (the phone shows why). A question word ARGUS didn't say (*"কি"*, *"কে"*,
*"কোথায়"*, *"what"*, *"is"*) means it is the user's, so *"সামনে কে?"* right after *"সামনে টেবিল।"* and
*"দরজা খোলা না বন্ধ?"* after *"সামনে খোলা দরজা।"* go through. Typed questions, questions after *"Hey
Argus"* and the question right after a bare *"Hey Argus"* are never dropped.

**The voice.** Every guidance sentence is made into sound in the background when ARGUS starts and when
guiding starts, and kept in memory, so it plays at once. There is one Bangla voice, so a line is never said
by someone else. The phone apps say their own status sentences (*"connected"*, *"going to sleep"*, *"torch
on"*) as recordings in the same voice (made with `tools/make_status_voice.py`), not with the phone's
Google or Apple voice.

Without the detector (not installed,
or `ARGUS_OBSTACLES=0`) guidance still works with the depth model and the vision model, just slower to
warn about cars.
Install it once: on Linux `setup_linux.sh` does it; on Windows run `python install_obstacles.py`
(a plain `pip install ultralytics` can replace the CUDA PyTorch with a slow CPU one). The weights
(`yolo11s.pt`, about 20 MB) download into `models/` the first time guidance starts.

**Finding things at home.** *"Where is the door?"*, *"where is the fan switch?"*, *"find my glass of
water"*, *"take me to the window"*, or in Bangla *"দরজা কোথায়?"*, *"ফ্যানের সুইচটা কোথায়?"*, *"আমার চশমা
খুঁজে দাও"*, *"আমাকে জানলার কাছে নিয়ে চলো"*. ARGUS answers with the direction, the height, the distance
in steps and what it is next to, in a few words: *"Fan switch a little to your right, three steps. Next
to the door. Turn a little right."* (*"ফ্যানের সুইচ একটু ডানে, তিন কদম। দরজার পাশে। একটু ডানে ঘুরুন।"*).
If it is not in view: *"Can't see the fan switch yet. Turn slowly right."* Then it keeps
telling the user every 2 seconds while they turn or walk, until the thing is within reach
(*"Reach out, it is right there."*), the user says *"found it"* / *"পেয়েছি"* or
*"stop guiding"*, or a minute passes. Started during walking guidance, guidance carries on afterwards.
Chairs, cups, bottles, phones, beds, sofas, tables, TVs, laptops, sinks and fridges are located by
the detector (fast and exact); doors, windows, switches and everything else by the vision model.
Common household things in Bangla work offline; anything else is translated online.

**How far is it?** *"How far is the PC?"*, *"how much distance to the PC from me?"*, *"পিসিটা আমার থেকে কত
দূরে?"*, *"আমি দরজা থেকে কত দূরে?"*: one look, no finding mode: *"PC about two meters away, three steps, a
little to your left."* (*"পিসি প্রায় দুই মিটার দূরে, তিন কদম, একটু বামে।"*). For things the detector knows,
the distance comes from the thing's usual size (a monitor is about 0.4 m tall) and its size in the
picture; for the rest, from the vision model's guess in steps.

**Lights off.** Blind users often leave the lights off. When the picture is nearly black, ARGUS says
*"It is too dark for me to see. Turn on the room light, or say torch on."* instead of guessing, and
the phone apps turn on the phone's torch with *"torch on"* / *"টর্চ জ্বালাও"*.

Also in Assistive mode: medicine labels (*"what is this medicine?"*, *"এটা কী ওষুধ?"*), money
(*"how much money is this?"*, *"এটা কত টাকা?"*) and reading (*"read this"*, *"এটা পড়ো"*).

### Share it as a Windows installer

`installer/build_installer.ps1` turns your setup into an installer a friend can run on their
own PC, with no Python, internet or setup on their side. It bundles a private Python,
PyTorch (CUDA 12.8), the app and every model (your fine-tune, the sign language checkpoints,
Qwen2-VL-2B, Whisper, the Piper voices and MediaPipe), so every mode works offline.

Build it once on your Windows PC (needs internet, about 25 GB of free disk, 30 to 90 minutes):

```powershell
winget install JRSoftware.InnoSetup
powershell -ExecutionPolicy Bypass -File installer\build_installer.ps1 -AdapterDir D:\path\to\part_5_adapter
```

It writes `installer\dist\ARGUS-Setup.exe` plus several `ARGUS-Setup-*.bin` files (about
9 GB in total). Copy all of them into one folder on a USB drive or shared drive. Your friend
runs `ARGUS-Setup.exe`, which installs to their user folder without admin rights, adds a
Start menu and desktop icon, and installs the Visual C++ runtime and WebView2 if they are missing.

Your friend's PC needs Windows 10 or 11, an NVIDIA GPU with 8 GB or more of VRAM and a recent
driver (570 or newer), and about 15 GB of free disk. Their phone connects to
`ws://<their PC's IP>:8000/ws`, and Windows asks once to allow A.R.G.U.S. through the firewall.
Logs are written to `data\logs\argus.log` inside the install folder.

### Sign language mode

Two sign languages are supported: **German (DGS)** and **Bangla (BdSL)**. Pick one in the
language menu of Sign mode.

1. Keep the trained `best/` folders (each holds `model.pt` and `vocab.json`) under `runs/`.
   ARGUS uses the first one it finds for each language, preferring the pose-only models
   because they are the fastest live and work from the phone's keypoints too:

   | Language | Checkpoints tried, in order | Override |
   | --- | --- | --- |
   | German | `runs/ablation_pose_only/best`, `runs/ablation_small_decoder_s1/best` | `ARGUS_SLT_DE_CKPT` |
   | Bangla | `runs/bansign_signer_pose_s0/best`, `runs/bansign_signer_s0/best`, `runs/bansign_sentence_pose_s0/best`, `runs/bansign_sentence_s0/best` | `ARGUS_SLT_BN_CKPT` |

2. The RGB + pose models (`ablation_small_decoder_*`, `bansign_signer_s0`, `bansign_sentence_s0`)
   also need the BSL-1K I3D checkpoint at `models/bsl1k.pth.tar` (download link in
   `sign_language/README.md`, step 2b). The pose-only models don't.
3. Choose **Sign**, pick the language, sign in front of the camera, then lower your hands. The
   sentence is translated after about a second without hands, or straight away with **Translate now**.
   The caption shows the German or Bangla sentence with an English translation underneath, and
   the English is spoken (set `ARGUS_SLT_SPEAK=source` to speak the original language instead).

The German model was trained on PHOENIX-2014T (TV weather forecasts), so it translates
weather-style German signing best. The Bangla model was trained on Ban-Sign-Sent-9K and scores
52.1 BLEU-4 on signers it never saw in training (see `runs/bansign_results.md`). Bangla speech
uses ARGUS's Bangla voice (`models/voice/bn_male`).

### Settings (environment variables)

| Variable | Default | Meaning |
| --- | --- | --- |
| `ARGUS_ADAPTER_PATH` | `argus_phased_adapters/part_5_adapter` | LoRA fine-tune folder |
| `ARGUS_MAX_IMAGE_PX` | `1024` | Longest image side for normal questions |
| `ARGUS_OCR_MAX_PX` | `1920` | Longest image side for OCR questions |
| `ARGUS_CURRENCY_PX` / `ARGUS_CURRENCY_MAX_NEW_TOKENS` | `1024` / `40` | Picture size and answer length for "how much money is this?" (a note held up fills the picture; the 1920 px reading picture was too slow) |
| `ARGUS_SCREEN_IMAGE_PX` | `1280` | Longest image side for Screen mode questions (small text on a monitor) |
| `ARGUS_HAND_MODEL` | `models/hand_landmarker.task` | MediaPipe hand model for finger counting (downloaded on first use) |
| `ARGUS_PAUSE_THRESHOLD` | `1.0` | Seconds of silence that end a spoken question. Lower answers sooner but can cut you off mid-sentence |
| `ARGUS_MAX_NEW_TOKENS` | `384` | Longest reply (`ARGUS_OCR_MAX_NEW_TOKENS` = 448 for reading) |
| `ARGUS_TTS_RATE` / `ARGUS_ASSIST_TTS_RATE` | `+0%` / `+10%` | Voice speed (Live and Screen / Assistive answers), e.g. `-10%` slower, `+10%` faster |
| `ARGUS_GUIDE_INTERVAL` | `2.5` | Seconds between walking-guidance updates |
| `ARGUS_GUIDE_REPEAT` | `20` | The same calm guidance line again at most this often ("Path clear" only once) |
| `ARGUS_CROSSING_CHECK` | `1` | On streets, the zebra crossing check each guidance look; `0` = off |
| `ARGUS_OBSTACLES` | `1` | Fast obstacle warnings while guiding (needs ultralytics, see *Blind guide*); `0` = off |
| `ARGUS_DEPTH` | `1` | Depth warnings for poles, pillars, walls, glass doors while guiding (see *Blind guide*); `0` = off |
| `ARGUS_GUIDE_LOOK_PX` | `768` | Picture size for the guidance look (smaller is faster) |
| `ARGUS_WARN_MEMORY` | `30` | Seconds a warning's picture is kept for questions about it ("what colour is the truck?") |
| `ARGUS_FIRST_WORD_LIMIT` / `ARGUS_GUIDE_FIRST_WORD_LIMIT` | `12` / `6` | Seconds without a first word before an answer / a guidance look is stopped |
| `ARGUS_SIDE_LOOK_PX` | `448` | Picture size for the "which side is open" check while guiding |
| `ARGUS_GUIDE_TTS_RATE` | `+30%` | Voice speed of guidance lines and warnings |
| `ARGUS_CONVO_HOLD` | `4` | Seconds calm guidance waits after an answer while guiding, for a follow-up question |
| `ARGUS_OBSTACLE_UNLIKELY_CONF` | `0.75` | How sure the detector must be of a bed, toilet, sofa, fridge or oven to name it (a campus bench is not a bed) |
| `ARGUS_OBSTACLE_MODEL` / `ARGUS_OBSTACLE_CONF` | `yolo11s.pt` / `0.45` | Detector weights (downloaded into `models/`) and minimum confidence |
| `ARGUS_DARK_LEVEL` | `25` | Average picture brightness (0-255) below which ARGUS says it is too dark to see instead of guessing; `0` = off |
| `ARGUS_FIND_INTERVAL` / `ARGUS_FIND_TIMEOUT` | `2.0` / `60` | Seconds between "where is the..." updates, and how long ARGUS keeps looking |
| `ARGUS_BARGE_IN` | `all` | While ARGUS talks: `all` = a new question interrupts it, `stop` = only "stop" / "goodbye" do |
| `ARGUS_MIC_SENSITIVITY` | `2.0` | PC mic: speech starts at the room level times this. Lower (e.g. `1.6`) hears a quieter voice, higher ignores more noise |
| `ARGUS_MIC_THRESHOLD` | `0` | PC mic: a fixed start level instead of the measured one (the numbers in the `[AUDIO]` log lines); `0` = measured |
| `ARGUS_MIC_LISTENER` | `argus` | `argus` = the always-open microphone above; `sr` = speech_recognition's own listener (old behaviour) |
| `ARGUS_ECHO_GUARD` | `0` | Seconds to wait after ARGUS stops before listening. Keep 0 with earphones; try 0.5-0.8 with loudspeakers |
| `ARGUS_TTS` | `piper` | `piper` (offline) or `edge` (online Microsoft voices) |
| `ARGUS_WHISPER_MODEL` | `small.en` | faster-whisper model |
| `ARGUS_SLT_DE_CKPT` / `ARGUS_SLT_BN_CKPT` | see above | Sign language checkpoints |
| `ARGUS_SLT_ENGLISH` | `1` | Also translate sign captions into English with Qwen |
| `ARGUS_SLT_SPEAK` | `en` | Speak captions translated into the listener's language (`en`), as signed (`source`), or not at all (`off`) |
| `ARGUS_SLT_MIN_CONF` | `35` | Sign captions below this confidence (%) say "I'm not sure, please sign again". 0 = off. Calibrate with `src/slt_test_video.py` |
| `ARGUS_SLT_END_GAP` | `1.0` | Seconds without hands that end a signed sentence |
| `ARGUS_LATENCY_LOG` | `logs/latency.csv` | Where per-reply timings are written |
| `ARGUS_HEAD_CAMERA` | `auto` | Which PC camera is the head-mount camera: `auto`, a number (`0`, `1`) or part of its name (`rapoo`). The PC app's menu overrides it |
| `ARGUS_HEAD_FPS` | `15` | Head-mount pictures per second handed to ARGUS |
| `ARGUS_HEAD_WIDTH` / `ARGUS_HEAD_HEIGHT` | `1920` / `1080` | Head-mount capture size (1080p keeps reading sharp) |
| `ARGUS_LANGUAGE` | `bn` | Language a device starts with: `bn` (Bangla) or `en`. The English / বাংলা buttons override it |
| `ARGUS_TRANSLATE` | `auto` | `auto` (Google Translate online, NLLB on this PC when offline), `online`, or `offline` (never send text online) |
| `ARGUS_BANGLA_STT` | `bn-BD` | Language the PC microphone recognizes with Bangla chosen (Google, online); `off` keeps it English-only |
| `ARGUS_TRANSLATE_MODEL` | `facebook/nllb-200-distilled-600M` | Offline translation model for Bengali: a Hugging Face id (downloaded into `models/`) or a folder that already holds the model. `facebook/nllb-200-distilled-1.3B` translates better and needs about twice the VRAM |
| `ARGUS_TRANSLATE_DEVICE` | `auto` | `auto` (GPU when it has 1.8 GB free, else the processor), `cuda` or `cpu` (slower, frees VRAM) |
| `ARGUS_TRANSLATE_BEAMS` | `2` | Translation beam size; `1` is fastest |
| `ARGUS_BN_VOICE_DIR` | `models/voice/bn_male` | Folder of the Bangla voice (`model.onnx`, `tokens.txt`, `voice.json`) |
| `ARGUS_BN_VOICE_THREADS` | `4` | Processor threads for the Bangla voice |

## Voice commands (PC mic)

- *"Hey Argus"*, optionally followed by a question, wakes it up. Said again while awake it answers
  *"Yes, I'm listening."* The **Wake ARGUS** button under the blob (or the Space key) does the same without
  a voice, for a loud hall or a visitor ARGUS doesn't hear; pressed again (**Sleep**) it goes back to sleep.
- *"Go to live"*, *"go to screen"*, *"use blind"* switch mode; *"guide me"*, *"help me"* or *"go to guide"*
  start walking guidance; *"now talk in Bangla"* / *"talk in English"* switch the language. An "uh" or "so"
  before the command is fine, and so is *"Hey Argus"* in front.
- *"Read this"*, *"what does it say"* and *"how much money is this"* answer from the full-resolution image.
- *"Guide me"* (or *"help me walk"*) turns on walking guidance in Assistive mode: every few seconds it says
  what matters for your next steps, and stays quiet while the path is clear. *"Stop guiding"* or
  *"I have arrived"* ends it.
- In Assistive mode, questions about a medicine (*"what is this medicine"*, *"when does it expire"*)
  read the label from the full-resolution image and never guess a name or dose.
- *"Switch to assistive / live / screen / sign mode"* changes mode by voice (or typed), like the buttons.
  Add *"and turn on guide mode"* for walking guidance, or say *"Bangla sign mode"* / *"German sign mode"*.
- *"Speak Bengali"* / *"speak English"* (also *"switch language to Bengali"*) changes the language ARGUS speaks.
- *"Say that again"* (or *"repeat that"*, *"what did you say"*) repeats the last reply.
- *"Where is the door?"*, *"find my cup"*, *"take me to the window"* finds it and guides you to it;
  *"found it"* stops looking.
- *"Okay stop"* interrupts (and ends guidance). *"Goodbye"* puts it back to sleep.

## Repository layout

```
src/allnew.py        server: models, mic, WebSocket API, modes
src/argus_slt.py     live sign language sessions (MediaPipe -> ARGUS-SLT)
src/argus_tts.py     voices: the Bangla voice (models/voice/bn_male), Piper / edge-tts for English and German
tools/make_bangla_voice.py   makes models/voice/bn_male from Coqui's Bangla male voice
tools/check_argus.py   checks a PC for everything ARGUS needs (CHECK_ARGUS.bat); argus_manifest.json = file list
tools/make_status_voice.py   records the phone apps' status sentences in ARGUS's voices
src/argus_language.py  English / Bengali: fixed Bangla sentences, online and NLLB translation, Bangla commands
src/argus_obstacles.py fast obstacle warnings and object locations for the blind guide (YOLO)
src/argus_depth.py     depth warnings for the blind guide (Depth Anything V2 Small)
src/argus_connect.py Connect phone: PC address, QR code, network discovery
src/argus_cameras.py head-mount camera (USB webcam on the PC) shared with the phones
src/slt_test_video.py  run sign videos through the live pipeline, prints captions + confidence
src/new.html         dashboard (offline: no CDN fonts or icons)
src/assets/fonts/    Inter fonts for the dashboard and launch screen (OFL)
sign_language/       ARGUS-SLT training and evaluation code
train500.py          phased LoRA training on the 500 GB dataset
a.py                 VLM benchmark
archive/             older server and dashboard versions, not used
```

---
<div align="center">
  <sub>MIT Licensed. Built by Anik and Aryan.</sub>
</div>
