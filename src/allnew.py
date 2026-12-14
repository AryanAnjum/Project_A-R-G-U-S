"""A.R.G.U.S. server: vision-language assistant, speech in/out and live sign language translation.

Run from the src folder:

    python allnew.py

then open http://localhost:8000 for the dashboard, or run `python argus_desktop.py` to
get the same dashboard in a native desktop window. The Android app connects to
ws://<this PC>:8000/ws.

Modes
    screen     answers about what is on this PC's screen (DXCam / MSS capture)
    live       answers about the camera (dashboard webcam or phone)
    assistive  the eyes of a blind user: walking guidance ("guide me"), medicine labels, hazards, Taka notes
    slt        sign language translation from the camera (German DGS and Bangla BdSL)

OCR: a question that asks to read something ("read this", "what does this say",
"how much money is this") or that arrives with the OCR button on is answered
from a full-resolution image with a reading-focused prompt. Other questions use
a smaller image so they answer faster.

Settings are environment variables; see CONFIG below and the README.
"""

import asyncio
import base64
import csv
import json
import os
import queue
import re
import string
import sys
import tempfile
import threading
import time
import traceback
from difflib import SequenceMatcher
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import cv2
import numpy as np
import pygame
import speech_recognition as sr
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from faster_whisper import WhisperModel
from peft import PeftModel
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import (AutoProcessor, Qwen2VLForConditionalGeneration, StoppingCriteria,
                          StoppingCriteriaList, TextIteratorStreamer)


def _console_never_fails():
    """A console or a pipe that can't show Bangla letters must never stop ARGUS. A test video's Bangla answers
    were written on screen but never spoken: printing the Bangla sentence raised UnicodeEncodeError, which
    stopped its voice (and the Bangla recognizer's result the same way), while English worked."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        try:
            stream.reconfigure(errors="backslashreplace")
        except Exception:
            pass


_console_never_fails()

import argus_cameras
import argus_connect
import argus_hands
import argus_language
import argus_mic
import argus_obstacles
import argus_scene
import argus_tts

try:
    import winsound
except ImportError:
    winsound = None

try:
    import pynvml
    pynvml.nvmlInit()
    NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    NVML_HANDLE = None
    print("[WARNING] NVML unavailable (pip install nvidia-ml-py). GPU temperature will show '--'.")


# ==========================================
# CONFIG
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
# Models, checkpoints and logs live here. The installed desktop app points this at its data folder.
DATA_ROOT = os.path.abspath(os.getenv("ARGUS_HOME", REPO_ROOT))


def env_float(name, default):
    return float(os.getenv(name, str(default)))


BASE_MODEL_ID = os.getenv("ARGUS_BASE_MODEL", "Qwen/Qwen2-VL-2B-Instruct")
# Phased LoRA fine-tune (PEFT format). Defaults to the last phase.
ADAPTER_PATH = os.path.abspath(os.getenv(
    "ARGUS_ADAPTER_PATH", os.path.join(DATA_ROOT, "argus_phased_adapters", "part_5_adapter")))
MERGE_ADAPTER = os.getenv("ARGUS_MERGE_ADAPTER", "1") == "1"

# Longest image side sent to the model. OCR keeps the full 1920 px so small
# text stays readable; everyday questions use a smaller image to answer faster.
MAX_IMAGE_PX = int(os.getenv("ARGUS_MAX_IMAGE_PX", "1024"))
OCR_MAX_PX = int(os.getenv("ARGUS_OCR_MAX_PX", "1920"))
# "How much money is this?": a banknote held up fills the picture, and 1024 px read "200 Taka" right in a test,
# while the 1920 px reading picture got no first word within 12 s on the same PC ("could not answer in time").
CURRENCY_PX = int(os.getenv("ARGUS_CURRENCY_PX", "1024"))
CURRENCY_MAX_NEW_TOKENS = int(os.getenv("ARGUS_CURRENCY_MAX_NEW_TOKENS", "40"))
# Screen questions see a little more of the screen than camera questions: titles, captions and small
# thumbnails are part of the answer.
SCREEN_IMAGE_PX = int(os.getenv("ARGUS_SCREEN_IMAGE_PX", "1280"))
# Reply length budget. Answers are streamed and spoken sentence by sentence, so a bigger budget
# doesn't delay the first words, it only lets a full answer finish instead of being cut short.
MAX_NEW_TOKENS = int(os.getenv("ARGUS_MAX_NEW_TOKENS", "384"))
OCR_MAX_NEW_TOKENS = int(os.getenv("ARGUS_OCR_MAX_NEW_TOKENS", "448"))
GUIDE_MAX_NEW_TOKENS = int(os.getenv("ARGUS_GUIDE_MAX_NEW_TOKENS", "32"))  # three short parts need 13 to 20
# Voice speed, edge-tts style ("+0%" = normal, "-10%" = slower, "+10%" = faster).
TTS_RATE = os.getenv("ARGUS_TTS_RATE", "+0%")
ASSIST_TTS_RATE = os.getenv("ARGUS_ASSIST_TTS_RATE", "+10%")  # answers in Assistive mode: a little brisk
# Walking guidance speaks faster still: a walk test said the guidance came too late ("by the time it says it,
# I'm already there"), so its short lines are said about a third faster than normal speech.
GUIDE_TTS_RATE = os.getenv("ARGUS_GUIDE_TTS_RATE", "+30%")
GUIDING_ANSWER_MAX_NEW_TOKENS = int(os.getenv("ARGUS_GUIDING_ANSWER_MAX_NEW_TOKENS", "96"))  # answers while walking
# No first word from the model this long after it started: stopped (a full graphics card), and said so
FIRST_WORD_LIMIT_S = env_float("ARGUS_FIRST_WORD_LIMIT", 12.0)
GUIDE_FIRST_WORD_LIMIT_S = env_float("ARGUS_GUIDE_FIRST_WORD_LIMIT", 6.0)
# Walking guidance: seconds between the end of one automatic look and the start of the next while "guide me"
# is on. It was 2.5 s: with the model's own time and the voice, a new thing ahead was heard about 3 to 4 s
# after the camera saw it, while the walker kept walking. Now ARGUS looks again about a second after each
# look (the model takes well under a second on the faculty PC's GPU; the obstacle detector warns faster still).
GUIDE_INTERVAL_S = env_float("ARGUS_GUIDE_INTERVAL", 1.0)
# While nothing changes, repeat the left / ahead / right description at most this often (warnings are never held back).
GUIDE_REPEAT_S = env_float("ARGUS_GUIDE_REPEAT", 20.0)  # the same calm line again at most this often
# A new calm line ("Ahead, hallway.") at most this soon after the last one: the walker needs short quiet gaps to
# ask something. It was 5 s, which held back news of what changed ahead.
GUIDE_CALM_GAP_S = env_float("ARGUS_GUIDE_CALM_GAP", 3.0)
# Walking questions and guidance compare the newest camera frame with one from about this many seconds
# earlier, so the model can tell what is coming closer. 0 turns the comparison off.
MOTION_GAP_S = env_float("ARGUS_MOTION_GAP", 0.0)  # off: two pictures confuse the 2B model
# Image size for each of those two frames (two images cost about twice the time of one).
GUIDE_IMAGE_PX = int(os.getenv("ARGUS_GUIDE_IMAGE_PX", "768"))
# Picture size of each walking-guidance look. Full size (1024) took the 8 GB laptop GPU too long; at 768 the
# model reads a third fewer picture pieces and the layout ahead (doors, walls, people, stalls) is still clear.
GUIDE_LOOK_PX = int(os.getenv("ARGUS_GUIDE_LOOK_PX", "768"))
# The stairs check looks at the middle of the picture this big (it only has to answer yes or no).
STAIRS_LOOK_PX = int(os.getenv("ARGUS_STAIRS_LOOK_PX", "448"))
# A warning from the detector or the depth model whose picture is older than this by the time it would play
# is about a place the walker has passed: not said (the walk test heard warnings long after the place).
WARN_LATE_S = env_float("ARGUS_WARN_LATE", 2.5)
STAIRS_LATE_S = env_float("ARGUS_STAIRS_LATE", 6.0)  # stairs stay where they are: their warning may be later
FRAME_MAX_AGE_S = env_float("ARGUS_FRAME_MAX_AGE", 3.0)

WHISPER_MODEL_NAME = os.getenv("ARGUS_WHISPER_MODEL", "small.en")
WHISPER_DEVICE = os.getenv("ARGUS_WHISPER_DEVICE", "cuda" if torch.cuda.is_available() else "cpu").lower()
WHISPER_COMPUTE_TYPE = os.getenv("ARGUS_WHISPER_COMPUTE_TYPE", "float16" if WHISPER_DEVICE == "cuda" else "int8")
# Seconds of silence that end a spoken question. Lower answers sooner but cuts you off when you
# pause to think mid-sentence; 1.0 lets you finish naturally. Try 0.6-0.8 if you speak in one go.
PAUSE_THRESHOLD = env_float("ARGUS_PAUSE_THRESHOLD", 1.0)
# Longest single question, in seconds.
MAX_PHRASE_S = env_float("ARGUS_MAX_PHRASE", 30.0)
# The PC microphone: "argus" (argus_mic.py: the speech level is measured only while ARGUS is quiet, so a
# normal voice is heard while guiding) or "sr" (speech_recognition's own listen(), as before).
MIC_LISTENER = os.getenv("ARGUS_MIC_LISTENER", "argus").lower()
# Speech starts at the room's level times this (lower = more sensitive, e.g. 1.6 in a quiet room).
MIC_SENSITIVITY = env_float("ARGUS_MIC_SENSITIVITY", 2.0)
MIC_THRESHOLD = env_float("ARGUS_MIC_THRESHOLD", 0.0)  # a fixed speech level instead (0 = measured)
GUIDE_MAX_PHRASE_S = 10.0  # while guiding, a question is short (and ARGUS's voice must not stretch it)
# Seconds to ignore the mic after ARGUS stops talking, so room echo isn't heard as a question.
# 0 = listen again the moment ARGUS stops (best with earphones). With loudspeakers, 0.5-0.8 helps.
ECHO_GUARD_S = env_float("ARGUS_ECHO_GUARD", 0.0)
# While ARGUS talks: "all" = any new question interrupts it, "stop" = only stop / goodbye commands.
BARGE_IN = os.getenv("ARGUS_BARGE_IN", "all").lower()
# With Bangla chosen, the PC microphone also understands spoken Bangla, with Google's online speech
# recognition (the same service the phones use). "off" keeps the PC microphone English-only.
BANGLA_STT = os.getenv("ARGUS_BANGLA_STT", "bn-BD")

# Sign language captions: also translate into English with Qwen, and which text to speak.
SLT_ENGLISH = os.getenv("ARGUS_SLT_ENGLISH", "1") == "1"
# Which text is spoken: "en" = the translation into the listener's language (English or Bengali),
# "source" = the caption as signed (German / Bangla), "off" = captions are not spoken.
SLT_SPEAK = os.getenv("ARGUS_SLT_SPEAK", "en").lower()

LATENCY_LOG = os.getenv("ARGUS_LATENCY_LOG", os.path.join(DATA_ROOT, "logs", "latency.csv"))

MODES = ("screen", "live", "assistive", "slt")
MODE_ALIASES = {"assist": "assistive", "sign": "slt", "lecture": "slt"}

try:
    pygame.mixer.init()
except pygame.error as exc:
    # No sound device (a Linux server, an SSH session, a PC without speakers). Phones still get their
    # spoken replies; only the PC's own speakers stay silent.
    print(f"[WARNING] No audio output on this PC ({exc}); PC replies will not be played aloud.")
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    try:
        pygame.mixer.quit()
        pygame.mixer.init()
    except pygame.error:
        pass

# Older transformers + newer peft ask for this attribute on every module; answer
# with "no tied weights" instead of crashing. Harmless on versions that have it.
_orig_getattr = torch.nn.Module.__getattr__


def _patched_getattr(self, name):
    if name == "all_tied_weights_keys":
        return {}
    return _orig_getattr(self, name)


torch.nn.Module.__getattr__ = _patched_getattr


# ==========================================
# 1. CLIENTS & WEBSOCKET BROADCAST
# ==========================================
@dataclass
class Client:
    ws: WebSocket
    kind: str = "dashboard"  # "dashboard" or "phone"
    mode: str = "screen"
    slt: object = None       # SignSession while the client is in SLT mode
    audio_queue: bool = False  # phone app can queue several audio clips per reply
    name: str = ""           # phone's name and platform ("ios" / "android"), from its hello
    platform: str = ""
    since: float = field(default_factory=time.time)
    camera: str = ""         # phone: "phone" or "head" (set_camera); "" = older app, any fresh camera
    facing: str = "back"     # phone: which of its own cameras is on
    screen_sharing: bool = False  # phone: sharing its own screen for Screen mode
    phone_wanted: str = None      # phone: last camera_state "phone_wanted" sent to it
    language: str = argus_language.DEFAULT_LANGUAGE  # phone: language ARGUS speaks to it ("en" / "bn")
    speaking: bool = False   # phone: playing ARGUS's voice right now (audio_state from the app)
    speaking_at: float = 0.0
    said: deque = field(default_factory=lambda: deque(maxlen=24))  # phone: (time, English, words said) ARGUS sent
    quiet_at: float = 0.0    # phone: when its loudspeaker last stopped playing ARGUS's voice
    guide_intro_at: float = 0.0  # phone: when it last heard the whole "how to hold the camera" guide start


class ConnectionManager:
    def __init__(self):
        self.clients = {}
        self.loop = None
        self.pc_mode = "screen"  # mode of the dashboard and the PC microphone
        self.pc_camera = "pc"    # camera the dashboard and PC microphone use: "pc" (webcam), "head", "phone"
        self.pc_camera_back_to_phone = False  # the phone left, so the PC app uses the webcam until it is back
        self.pc_language = argus_language.DEFAULT_LANGUAGE  # language ARGUS speaks on the PC: "en" / "bn"

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.clients[websocket] = Client(websocket, mode=self.pc_mode)
        print(f"[SERVER] Client connected ({len(self.clients)} total)")

    def disconnect(self, websocket):
        client = self.clients.pop(websocket, None)
        if client and client.slt:
            client.slt.close()
        if client:
            print(f"[SERVER] {client.kind.capitalize()} disconnected")
            if client.kind == "phone":
                self.announce_phones(f"{client.name or 'Phone'} disconnected")
                if self.pc_camera == "phone" and not any(c.kind == "phone" for c in self.clients.values()):
                    # The PC app would keep showing the phone's last picture and answer about it.
                    self.pc_camera, self.pc_camera_back_to_phone = "pc", True
                    log_event("CAMERA", "The phone left, so the PC app uses the webcam until it is back.")
            update_cameras()
            if client.kind in ("phone", "phone_screen"):
                broadcast_camera_state()

    def phones(self):
        """Phones connected right now, for the dashboard's Connect phone panel."""
        return [{"name": c.name or "Phone", "platform": c.platform, "mode": c.mode,
                 "address": getattr(c.ws.client, "host", "") if c.ws.client else "",
                 "seconds": int(time.time() - c.since)}
                for c in list(self.clients.values()) if c.kind == "phone"]

    def announce_phones(self, note=None):
        self.broadcast_sync({"event": "phones", "phones": self.phones(), "note": note}, dashboards_only=True)

    def dashboards(self):
        return [c.ws for c in list(self.clients.values()) if c.kind == "dashboard"]

    def has_dashboard(self):
        return any(c.kind == "dashboard" for c in list(self.clients.values()))

    def broadcast_sync(self, message: dict, dashboards_only=False):
        targets = self.dashboards() if dashboards_only else list(self.clients)
        for ws in targets:
            self.send_to_sync(ws, message)

    def send_to_sync(self, websocket, message: dict):
        if self.loop and websocket is not None:
            asyncio.run_coroutine_threadsafe(self._send_to(websocket, message), self.loop)

    async def _send_to(self, websocket, message: dict):
        if websocket not in self.clients:
            return
        try:
            await websocket.send_text(json.dumps(message))
        except Exception:
            pass

    def reply_to(self, origin, requester, message):
        """Phone requests are answered on the phone only; everything else on all dashboards."""
        if origin == "phone" and requester is not None:
            self.send_to_sync(requester, message)
        else:
            self.broadcast_sync(message, dashboards_only=True)


ws_manager = ConnectionManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    ws_manager.loop = asyncio.get_running_loop()
    # Announce this PC on the local network so the phone apps can find it (see argus_connect.py).
    stop_advertising = threading.Event()
    threading.Thread(target=argus_connect.keep_advertising, args=(SERVER_PORT, stop_advertising),
                     daemon=True).start()
    yield
    stop_advertising.set()


SERVER_PORT = int(os.getenv("ARGUS_PORT", "8000"))
app = FastAPI(title="A.R.G.U.S. Multimodal Engine", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def log_event(engine, text):
    print(f"[{engine}] {text}")
    ws_manager.broadcast_sync({"event": "perception_log", "engine": engine, "text": text}, dashboards_only=True)


def set_status(state):
    """idle | listening | thinking | speaking, shown on the dashboard."""
    ws_manager.broadcast_sync({"event": "assistant_status", "state": state}, dashboards_only=True)


# ==========================================
# 1b. REPLY LANGUAGE: English or Bengali
# ==========================================
# Each phone has its own language; the PC app and the PC microphone share one. Bangla is the default
# and is used in every mode; the English button switches the whole device to English. The model
# always works in English. Sentences for a Bengali listener are translated just before they are spoken
# (argus_language.py) and spoken with a Bangla voice (argus_tts.py).
def device_language(origin, requester=None):
    """The language chosen on that device (its switch), whatever mode it is in."""
    if origin == "phone" and requester is not None:
        client = ws_manager.clients.get(requester)
        if client is not None:
            return client.language
    return ws_manager.pc_language


def device_mode(origin, requester=None):
    if origin == "phone" and requester is not None:
        client = ws_manager.clients.get(requester)
        if client is not None:
            return client.mode
    return ws_manager.pc_mode


def reply_language(origin, requester=None):
    """The language ARGUS speaks to that device: its chosen language, in every mode."""
    return device_language(origin, requester)


def language_state(client):
    lang = client.language if client.kind == "phone" else ws_manager.pc_language
    return {"event": "language_state", "language": lang, "scope": argus_language.SCOPE,
            "languages": [{"code": code, "label": label, "native": argus_language.NATIVE_NAMES[code]}
                          for code, label in argus_language.LANGUAGES.items()],
            "translator": argus_language.translator.status(), "voice": argus_tts.bangla_voice_status()}


def broadcast_language_state():
    for c in list(ws_manager.clients.values()):
        if c.kind in ("phone", "dashboard"):
            ws_manager.send_to_sync(c.ws, language_state(c))


_translator_state = "off"


def on_translator_change(status):
    global _translator_state
    if status["state"] != _translator_state:  # download progress arrives as repeated "loading" updates
        _translator_state = status["state"]
        if status["state"] == "loading":
            log_event("LANGUAGE", "Getting Bengali ready (the first time downloads about 2.5 GB)...")
        elif status["state"] == "ready":
            log_event("LANGUAGE", f"Bengali translation is ready ({status['device']}).")
        elif status["state"] == "error":
            log_event("LANGUAGE", f"Bengali translation could not load, so answers stay in English. {status['error']}")
    broadcast_language_state()


argus_language.translator.on_change = on_translator_change

# Said in English, in place of Bangla, when Bangla is chosen but this PC's Bangla voice cannot start. Before,
# such a PC showed every Bangla line and said nothing (2026-12-14: two PCs, one silent through a whole walk).
BANGLA_VOICE_GONE_SAY = ("The Bangla voice is not working on this PC, so I will speak English. "
                         "The fix is in the red note at the top of the screen.")


def on_voice_change(status):
    """The Bangla voice became ready, or turned out to be missing or broken: update the apps, and tell
    everyone listening in Bangla, in English, so the problem is heard and not only seen."""
    broadcast_language_state()
    if status["state"] not in ("missing", "broken"):
        return
    line = "=" * 78
    print(f"[VOICE] {line}\n[VOICE] NO BANGLA VOICE ON THIS PC: Bangla text is shown, English is spoken.\n"
          f"[VOICE] {status['message']}\n[VOICE] Check the whole PC: double-click CHECK_ARGUS.bat\n[VOICE] {line}")
    # the English guidance lines are made into sound now, so warnings still play at once
    threading.Thread(target=lambda: (time.sleep(1.0), argus_tts.warm(list(GUIDE_WARM_EN), "en", GUIDE_TTS_RATE)),
                     daemon=True, name="tts-warm-en").start()
    if ws_manager.pc_language == "bn":
        speak(BANGLA_VOICE_GONE_SAY, origin="pc")
    for c in list(ws_manager.clients.values()):
        if c.kind == "phone" and getattr(c, "language", None) == "bn":
            speak(BANGLA_VOICE_GONE_SAY, origin="phone", requester=c.ws)


argus_tts.on_voice_change = on_voice_change


def set_language(lang, origin="pc", client=None, announce=True, retry=False):
    """Switch the reply language of the PC (origin "pc") or of one phone, and say so in that language.
    `retry`: the user pressed Bengali again, so a failed download of the translation model starts again."""
    lang = argus_language.normalize_language(lang)
    if lang is None:
        return
    requester = client.ws if (origin == "phone" and client is not None) else None
    changed = device_language(origin, requester) != lang
    if origin == "phone" and client is not None:
        client.language = lang
        ws_manager.send_to_sync(client.ws, language_state(client))
    else:
        ws_manager.pc_language = lang
        for c in list(ws_manager.clients.values()):
            if c.kind == "dashboard":
                ws_manager.send_to_sync(c.ws, language_state(c))
    if lang == "bn":
        argus_language.translator.ensure_loading(retry=changed or announce or retry)
        threading.Thread(target=argus_tts.prepare_bangla, daemon=True).start()
    if changed:
        who = (client.name or "Phone") if requester is not None else "PC"
        log_event("LANGUAGE", f"{who} now speaks {argus_language.LANGUAGES[lang]}.")
    if announce:
        speak(argus_language.SWITCHED[lang], lang=lang, origin=origin, requester=requester,
              english=BANGLA_VOICE_GONE_SAY if lang == "bn" else None)


_translation_note = 0.0


def localize_speech(item):
    """Text and language to synthesize for a queued sentence. English sentences for a Bengali listener
    are translated here, in the voice thread, so the model keeps generating in the meantime."""
    global _translation_note
    if item.target != "bn" or item.lang == "bn" or not item.text:
        return item.text, item.lang
    if argus_tts.bangla_voice_broken() and (item.guide or not item.req_id):
        return item.text, item.lang  # no Bangla voice here: said in English, and no answer bubble needs the Bangla
    start = time.time()
    bangla = argus_language.to_bangla(item.text, item.lang if item.lang in argus_language.NLLB_CODES else "en")
    if not bangla:
        argus_language.translator.ensure_loading()
        if time.time() - _translation_note > 30:
            _translation_note = time.time()
            log_event("LANGUAGE", "Bengali isn't ready yet, so this was spoken in English.")
        return item.text, item.lang
    ms = int((time.time() - start) * 1000)
    if item.req_id and not item.guide:
        ws_manager.reply_to(item.origin, item.requester, {
            "event": "argus_reply_translation", "id": item.req_id, "seq": item.seq, "text": bangla,
            "language": "bn", "ms": ms})
    print(f"[LANGUAGE] {ms} ms | {bangla}")
    return bangla, "bn"


def synthesize_item(item):
    """Audio for a queued sentence in the listener's language; English if the Bangla voice fails."""
    text, lang = localize_speech(item)
    item.spoken = text
    calm_guide = item.guide and not item.urgent
    try:
        return argus_tts.synthesize(text, lang, item.rate)
    except argus_tts.BanglaVoiceUnavailable:
        # This PC has no working Bangla voice at all (files or onnxruntime missing): English, never silence.
        # (A 2026-12-14 video: one PC showed every Bangla warning of a walk and said none of them.)
        english, english_lang = (item.english, "en") if item.lang == "bn" else (item.text, item.lang)
        if not english:
            raise
        item.spoken = english
        return argus_tts.synthesize(english, english_lang, item.rate)
    except Exception as exc:
        if lang == item.lang or calm_guide:
            raise  # (a calm guidance line is left out rather than said in another voice or language)
        print(f"[TTS] Bangla voice failed ({type(exc).__name__}: {exc}); speaking the original sentence.")
        return argus_tts.synthesize(item.text, item.lang, item.rate)


# ==========================================
# 2. MODELS & SENSORS
# ==========================================
print("\n[SYSTEM] Booting A.R.G.U.S. Multimodal Engine...")
device = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
GPU_TOTAL_GB = (torch.cuda.get_device_properties(0).total_memory / 1024 ** 3) if torch.cuda.is_available() else 0.0

print(f"[SYSTEM] Loading Qwen2-VL backbone ({BASE_MODEL_ID})...")
base_model = Qwen2VLForConditionalGeneration.from_pretrained(
    BASE_MODEL_ID, torch_dtype=torch.bfloat16, device_map=device, low_cpu_mem_usage=True)

if not os.path.isfile(os.path.join(ADAPTER_PATH, "adapter_config.json")):
    raise FileNotFoundError(
        f"No adapter_config.json in {ADAPTER_PATH}. "
        "Set ARGUS_ADAPTER_PATH to your argus_phased_adapters/part_X_adapter folder.")

print(f"[SYSTEM] Loading A.R.G.U.S. fine-tuned adapter from {ADAPTER_PATH}...")
# Shown in the app's Info: every answer (Screen, Live, Guide, colours of cars) comes from this one model.
MODEL_LABEL = f"{BASE_MODEL_ID.split('/')[-1]} + ARGUS fine-tune ({os.path.basename(ADAPTER_PATH)})"
vlm = PeftModel.from_pretrained(base_model, ADAPTER_PATH, adapter_name="argus_general")
if MERGE_ADAPTER:
    vlm = vlm.merge_and_unload()  # no per-layer adapter overhead at inference, no extra VRAM
    print("[SYSTEM] Adapter merged into backbone.")
print(f"[SYSTEM] Every answer comes from: {MODEL_LABEL}")
vlm.eval()
vlm_lock = threading.Lock()  # the assistant and the SLT English translation share the model

try:
    processor = AutoProcessor.from_pretrained(ADAPTER_PATH)
except Exception:
    print("[WARNING] Adapter has no processor files; using the base model's processor.")
    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)

print(f"[SYSTEM] Loading Whisper {WHISPER_MODEL_NAME} ({WHISPER_DEVICE}, {WHISPER_COMPUTE_TYPE})...")
audio_model = WhisperModel(WHISPER_MODEL_NAME, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE)

print("[SYSTEM] Initializing screen capture...")
try:
    import dxcam
    screen_camera = dxcam.create(output_color="BGR")
    if screen_camera is None:
        raise RuntimeError("DXCam returned None")
    screen_camera.start(target_fps=30)
    print("[SYSTEM] DXCam ready.")
except Exception:
    print("[WARNING] DXCam unavailable. Using MSS capture.")
    import mss

    class MSSCamera:
        def __init__(self):
            self.local = threading.local()  # mss handles are per-thread

        def get_latest_frame(self):
            if not hasattr(self.local, "sct"):
                self.local.sct = mss.mss()
            sct = self.local.sct
            return np.array(sct.grab(sct.monitors[1]))[:, :, :3]

    screen_camera = MSSCamera()

slt_engine = None
try:
    import argus_slt
    slt_engine = argus_slt.SLTEngine(device)
    ready = [f"{l['label']} ({l['sign_language']})" for l in argus_slt.language_list() if l["ready"]]
    print(f"[SYSTEM] Sign language models ready: {', '.join(ready) or 'none'}")
except Exception as exc:
    argus_slt = None
    print(f"[WARNING] Sign language mode disabled ({type(exc).__name__}: {exc}). "
          "Install mediapipe and sentencepiece in this environment to enable it.")

argus_tts.warm_up("en")
argus_hands.warm_up()  # finger counting ("how many fingers?"), loaded in the background
argus_tts.on_problem = lambda message: log_event("VOICE", message)
if argus_language.DEFAULT_LANGUAGE == "bn":
    argus_language.translator.ensure_loading()


def warm_up_models():
    """Run each model once at startup. The very first CUDA generate pays one-time costs
    (kernel loading, cuBLAS/cuDNN setup, vision encoder init) of 10-20 s on Windows, and
    without this the user's first question absorbs them."""
    if os.getenv("ARGUS_WARMUP", "1") != "1":
        return
    print("[SYSTEM] Warming up the models so the first reply is fast...")
    start = time.time()
    try:
        img = Image.new("RGB", (MAX_IMAGE_PX, MAX_IMAGE_PX * 9 // 16), (40, 40, 40))
        messages = [{"role": "user", "content": [
            {"type": "image", "image": img}, {"type": "text", "text": "What is on the screen?"}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt").to(vlm.device)
        with vlm_lock, torch.inference_mode():
            vlm.generate(**inputs, max_new_tokens=4, do_sample=False)
    except Exception as exc:
        print(f"[WARNING] Model warm-up failed ({type(exc).__name__}: {exc}); the first reply may be slow.")
    try:
        segments, _ = audio_model.transcribe(np.zeros(16000, dtype=np.float32), language="en")
        list(segments)
    except Exception as exc:
        print(f"[WARNING] Whisper warm-up failed ({type(exc).__name__}: {exc}).")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        used = torch.cuda.memory_reserved() / 1024 ** 3
        print(f"[SYSTEM] Warm-up done in {time.time() - start:.1f} s ({used:.1f} GB VRAM reserved by PyTorch).")
    else:
        print(f"[SYSTEM] Warm-up done in {time.time() - start:.1f} s.")


warm_up_models()


# ==========================================
# 3. SHARED STATE
# ==========================================
# Latest frame per source: "pc" = dashboard webcam, "phone" = phone camera, "head" = head-mount camera
# plugged into the PC, "phone_screen" = the phone's own screen (Screen mode on the phone).
camera_frames = {}
camera_frames_lock = threading.Lock()
camera_history = {}  # origin -> deque of (frame, time) for the last few seconds, for motion comparison

assistant_state = "idle"   # PC microphone: "idle" waits for "Hey Argus", "active" takes commands
mic_enabled = True
mic_available = None       # None until the microphone has been tried
system_is_running = True
last_first_audio_ms = None


@dataclass
class PromptRequest:
    text: str
    origin: str = "pc"         # "pc" (dashboard or PC mic) or "phone"
    requester: object = None   # the phone's WebSocket, for phone requests
    mode: str = "screen"
    ocr: bool = False
    image: object = None       # BGR frame sent with the request (OCR photo)
    t0: float = field(default_factory=time.time)  # end of speech, or when a typed prompt arrived
    stt_ms: int = None
    stream_audio: bool = True  # speak sentence by sentence (older phone apps play one clip per reply)
    guide: bool = False        # an automatic walking-guidance update, not a question
    find: str = ""             # an automatic "where is it now?" update while finding something
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    frame_at: float = 0.0      # when the camera picture this answer looks at arrived (set by pick_frame)
    heard: str = ""            # how the phone got the question: "voice", "wake" (after Hey Argus), "typed", "button"


prompt_queue = queue.Queue()
cancel_generation = threading.Event()
# Recent exchanges per origin ("pc" / "phone"), so follow-up questions like "what colour is it?" work.
CONTEXT_TURNS = int(os.getenv("ARGUS_CONTEXT_TURNS", "4"))
# Only conversational answers see the recent conversation. Reading money, labels and text, and walking
# help, must come from the current picture alone: with the history in view the model repeated
# "This is a 500 Taka note" for a 10 and a 50 Taka note.
CONTEXT_PROMPTS = {"general", "live", "screen"}
CONTEXT_MAX_AGE_S = env_float("ARGUS_CONTEXT_MAX_AGE", 180.0)
conversation = {}
conversation_lock = threading.Lock()


def remember(origin, role, text):
    if not text:
        return
    with conversation_lock:
        conversation.setdefault(origin, deque(maxlen=2 * CONTEXT_TURNS + 2)).append((time.time(), role, text))


def recent_context(origin):
    now = time.time()
    with conversation_lock:
        items = [(r, t) for ts, r, t in conversation.get(origin, ()) if now - ts <= CONTEXT_MAX_AGE_S]
    items = items[-2 * CONTEXT_TURNS:]
    if not items:
        return ""
    # (only the first sentence of each answer: the small model copies whole earlier answers)
    lines = [f'- {"Question" if r == "user" else "Your answer"}: "{t if r == "user" else _first_sentence(t)}"'
             for r, t in items]
    return CONTEXT_RULE + "\n" + "\n".join(lines) + "\n"


def _first_sentence(text):
    m = re.match(r"(.+?[.!?])(?:\s|$)", text or "")
    return (m.group(1) if m else text or "")[:160]


def forget_conversation(origin=None):
    with conversation_lock:
        if origin is None:
            conversation.clear()
        else:
            conversation.pop(origin, None)


# Walking guidance state (see section 7b)
guide_lock = threading.Lock()
guide = {"on": False, "origin": "pc", "requester": None, "last_done": 0.0, "last_text": "", "clear_said": 0.0,
         "in_flight": False,
         # finding something ("where is the door?"): what, since when, pictures without it, seen yet,
         # and whether walking guidance was on before (it carries on once the thing is found)
         "target": "", "target_since": 0.0, "misses": 0, "seen": False, "resume_guide": False}


# ==========================================
# 4. LATENCY LOG
# ==========================================
class LatencyTracker:
    """Collects per-stage timings for each reply and writes them to logs/latency.csv.

    All times are milliseconds from the end of the user's speech (PC mic) or from
    when a typed / phone prompt reached the server.
    """
    FIELDS = ["time", "origin", "mode", "ocr", "image_px", "stt_ms", "queue_ms", "first_token_ms",
              "first_sentence_ms", "tts_synth_ms", "first_audio_ms", "generation_done_ms", "new_tokens"]

    def __init__(self, path):
        self.path = path
        self.records = {}
        self.lock = threading.Lock()

    def start(self, req, **values):
        with self.lock:
            self.records[req.id] = {"t0": req.t0, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    "origin": req.origin, "mode": req.mode, "stt_ms": req.stt_ms, **values}

    def mark(self, req_id, key, when=None, value=None):
        with self.lock:
            rec = self.records.get(req_id)
            if rec is None or rec.get(key) is not None:
                return
            rec[key] = value if value is not None else int(((when or time.time()) - rec["t0"]) * 1000)

    def done(self, req_id, part):
        """part is "audio" (first audio started, or no audio) or "text" (generation finished).

        The row is written once both have happened, so it holds every stage.
        """
        with self.lock:
            rec = self.records.get(req_id)
            if rec is None:
                return
            rec.setdefault("_done", set()).add(part)
            ready = {"audio", "text"} <= rec["_done"]
        if ready:
            self.finish(req_id)

    def finish(self, req_id):
        global last_first_audio_ms
        with self.lock:
            rec = self.records.pop(req_id, None)
        if rec is None:
            return
        if rec.get("first_audio_ms") is not None:
            last_first_audio_ms = rec["first_audio_ms"]
        row = {k: rec.get(k) for k in self.FIELDS}
        ws_manager.broadcast_sync({"event": "latency", **row}, dashboards_only=True)
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            new = not os.path.exists(self.path)
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDS)
                if new:
                    writer.writeheader()
                writer.writerow(row)
        except OSError as exc:
            print(f"[LATENCY] Could not write {self.path}: {exc}")
        print("[LATENCY] " + " | ".join(f"{k}={row[k]}" for k in self.FIELDS[5:] if row[k] is not None))


latency = LatencyTracker(LATENCY_LOG)


class SentenceTimings:
    """Timing of every spoken sentence of a reply (the latency row above only has the first one).

    Sent to the dashboards as "sentence_timing" and appended to logs/sentences.csv. Times are ms
    from the end of the user's question, like the latency row:
      ready_ms  the sentence was generated and queued for the voice
      synth_ms  time the voice took to synthesize it
      audio_ms  it started playing (phone: audio sent to the phone)
      play_ms   how long it played (empty for the phone)
      gap_ms    silence between the end of the previous sentence and the start of this one
    """
    FIELDS = ["time", "req_id", "origin", "seq", "ready_ms", "synth_ms", "audio_ms", "play_ms", "gap_ms",
              "interrupted", "chars", "text"]

    def __init__(self, path):
        self.path = path
        self.last_end = {}   # req_id -> when its previous sentence stopped playing
        self.lock = threading.Lock()

    def record(self, item, started, ended, interrupted=False):
        if not item.req_id:
            return  # sign language captions and system messages
        with self.lock:
            prev_end = self.last_end.get(item.req_id)
            if ended is not None:
                self.last_end[item.req_id] = ended
                if len(self.last_end) > 50:
                    self.last_end.pop(next(iter(self.last_end)))
        row = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "req_id": item.req_id, "origin": item.origin,
            "seq": item.seq, "ready_ms": int((item.queued - item.t0) * 1000), "synth_ms": item.synth_ms,
            "audio_ms": int((started - item.t0) * 1000),
            "play_ms": int((ended - started) * 1000) if ended is not None else None,
            "gap_ms": int((started - prev_end) * 1000) if prev_end is not None else None,
            "interrupted": int(bool(interrupted)), "chars": len(item.text), "text": item.text[:120],
        }
        ws_manager.broadcast_sync({"event": "sentence_timing", "id": item.req_id, **row}, dashboards_only=True)
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            new = not os.path.exists(self.path)
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDS)
                if new:
                    writer.writeheader()
                writer.writerow(row)
        except OSError as exc:
            print(f"[LATENCY] Could not write {self.path}: {exc}")


sentence_timings = SentenceTimings(os.path.join(os.path.dirname(LATENCY_LOG), "sentences.csv"))


# ==========================================
# 5. AUDIO OUTPUT (BEEPS & TTS WITH BARGE-IN)
# ==========================================
_beep_until = [0.0]


def play_beep(frequency=1800, duration=120):
    if winsound is None:
        return
    _beep_until[0] = time.time() + duration / 1000.0 + 0.05  # (the microphone hears it: not the user)
    try:
        winsound.Beep(frequency, duration)
    except Exception:
        pass


def play_capture_chime():
    play_beep(2200, 80)
    time.sleep(0.04)
    play_beep(2600, 100)


def play_hazard_alert():
    for duration in (80, 80, 120):
        play_beep(1200, duration)
        time.sleep(0.03)


@dataclass
class SpeechItem:
    text: str
    lang: str = "en"
    rate: str = TTS_RATE
    req_id: str = None
    origin: str = "pc"
    requester: object = None
    seq: int = 0
    epoch: int = 0
    t0: float = 0.0        # when the user's question ended (latency clock of the reply)
    queued: float = 0.0    # when this sentence was ready to speak
    synth_ms: int = None
    target: str = "en"     # language the listener chose; text in another language is translated first
    guide: bool = False    # a walking-guidance update (no chat bubble to attach a translation to)
    spoken: str = ""       # the text actually spoken (the Bangla, for a Bengali listener)
    frame_at: float = 0.0  # guidance: when the camera picture it is about arrived (for its timing)
    urgent: bool = False   # guidance: a warning
    late_s: float = None   # guidance: not said when its picture is older than this (None: GUIDE_LATE_S for a calm
                           # line, WARN_LATE_S for a warning)
    english: str = ""      # a Bangla sentence's English, said instead when this PC has no working Bangla voice


# Interrupting bumps the epoch; audio from an older epoch is thrown away.
tts_epoch = 0
pc_synth_queue = queue.Queue()
pc_play_queue = queue.Queue(maxsize=4)
phone_tts_queue = queue.Queue()
tts_playing = threading.Event()  # set while PC speech is queued or playing
pc_audio_on = threading.Event()  # set while ARGUS's voice is actually coming out of this PC's speakers
pc_generating = threading.Event()  # set while a PC reply is being generated
pending_pc_speech = 0
pending_pc_lock = threading.Lock()
last_tts_end = 0.0
last_tts_start = 0.0
recent_speech = deque(maxlen=30)  # (time, normalized text) of what ARGUS said, for the echo filter


def argus_audible():
    """ARGUS's own sound is coming out of this PC right now (its voice, a beep): the microphone hears it."""
    now = time.time()
    return (pc_audio_on.is_set() or now < _beep_until[0]
            or (ECHO_GUARD_S > 0 and now - last_tts_end < ECHO_GUARD_S))


def pc_busy():
    """True while ARGUS is answering on the PC; the mic then only listens for 'stop' and 'goodbye'."""
    return tts_playing.is_set() or pc_generating.is_set()


def _pc_speech_done(count=1):
    global pending_pc_speech, last_tts_end
    with pending_pc_lock:
        pending_pc_speech = max(0, pending_pc_speech - count)
        if pending_pc_speech == 0 and tts_playing.is_set():
            tts_playing.clear()
            last_tts_end = time.time()
            set_status("listening" if assistant_state == "active" else "idle")


def speak(text, req=None, lang="en", rate=TTS_RATE, seq=0, origin=None, requester=None, urgent=False, late_s=None,
          english=None):
    """Queue one sentence. PC replies play on this PC; phone replies are sent to the phone. `english`: for a
    sentence written in Bangla, what to say instead if this PC's Bangla voice cannot start."""
    origin = origin or (req.origin if req else "pc")
    requester = requester if requester is not None else (req.requester if req else None)
    now = time.time()
    item = SpeechItem(text, lang, rate, req.id if req else None, origin, requester, seq, tts_epoch,
                      t0=req.t0 if req else now, queued=now, target=reply_language(origin, requester),
                      guide=bool(req and req.guide), frame_at=req.frame_at if req else 0.0, urgent=urgent,
                      late_s=late_s, english=english or "")
    global pending_pc_speech
    if origin == "phone" and requester is not None:
        phone_tts_queue.put(item)
    else:
        with pending_pc_lock:
            pending_pc_speech += 1
            tts_playing.set()
        pc_synth_queue.put(item)


def _drain(q):
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            return


def interrupt_tts():
    """Stop talking now: drop queued sentences and stop the reply being generated."""
    global tts_epoch
    tts_epoch += 1
    cancel_generation.set()
    for q in (pc_synth_queue, pc_play_queue, phone_tts_queue):
        _drain(q)
    try:
        pygame.mixer.music.stop()
    except Exception:
        pass
    _pc_speech_done(count=10 ** 6)


# A user's question is waiting: the guidance look in progress stops and gives way (a walk test waited
# 2-4 s behind a look, a stairs check and a side check before the model even saw the question).
question_waiting = threading.Event()


def _question_key(text):
    text = text or ""
    return argus_language.normalize_bn(text) if argus_language.has_bengali(text) else normalize_command_text(text)


_last_question = {}  # origin -> (question key, time asked)
SAME_QUESTION_S = 25.0


def same_question_again(origin, text):
    """The question ARGUS is still answering, asked again: a test asked "How much money is this?" five times
    while the first was still being worked out, and each one started the answer over (none ever came)."""
    key, at = _last_question.get(origin, ("", 0.0))
    return bool(key) and _question_key(text) == key and time.time() - at < SAME_QUESTION_S


def ask_model(req):
    """Queue a question (not guidance) for the model."""
    if not req.guide:
        question_waiting.set()
        _last_question[req.origin] = (_question_key(req.text), time.time())
    prompt_queue.put(req)


def clear_pending_prompts():
    question_waiting.clear()
    _drain(prompt_queue)
    with guide_lock:
        guide["in_flight"] = False  # a queued guidance update may have been dropped


def pc_synth_worker():
    """Synthesizes the next sentence while the previous one is still playing."""
    while system_is_running:
        item = pc_synth_queue.get()
        if item.epoch != tts_epoch:
            continue  # interrupt_tts already reset the pending count
        try:
            start = time.time()
            audio, mime = synthesize_item(item)
            item.synth_ms = int((time.time() - start) * 1000)
            if item.seq == 0 and item.req_id:
                latency.mark(item.req_id, "tts_synth_ms", value=item.synth_ms)
            if guide_line_late(item, time.time()):
                guide_line_dropped(item)
                _pc_speech_done()
                continue
            if item.epoch == tts_epoch:
                pc_play_queue.put((item, audio, mime))
            else:
                print(f"[TTS] Not said (interrupted while its voice was made): {item.text[:60]!r}")
        except argus_tts.BanglaVoiceUnavailable:
            print(f"[TTS] Not said (no Bangla voice on this PC, and no English for it): {item.text[:60]!r}")
            if item.req_id:
                latency.done(item.req_id, "audio")
            _pc_speech_done()
        except Exception as exc:
            print(f"[TTS ERROR] {type(exc).__name__}: {exc}")
            log_event("VOICE", f"A sentence could not be spoken ({type(exc).__name__}). See the console.")
            if item.req_id:
                latency.done(item.req_id, "audio")
            _pc_speech_done()


def pc_play_worker():
    global last_tts_start
    while system_is_running:
        item, audio, mime = pc_play_queue.get()
        if item.epoch != tts_epoch:
            continue
        if guide_line_late(item, time.time()):
            guide_line_dropped(item)
            _pc_speech_done()
            continue
        suffix = ".wav" if mime == "audio/wav" else ".mp3"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        try:
            tmp.write(audio)
            tmp.close()
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            pygame.mixer.music.load(tmp.name)
            set_status("speaking")
            last_tts_start = time.time()
            recent_speech.append((last_tts_start, normalize_command_text(item.text)))
            if item.spoken and item.spoken != item.text:  # Bangla: what the microphone will actually hear
                recent_speech.append((last_tts_start, argus_language.normalize_bn(item.spoken)))
            pc_audio_on.set()
            pygame.mixer.music.play()
            note_guide_timing(item, last_tts_start)
            if item.seq == 0 and item.req_id:
                latency.mark(item.req_id, "first_audio_ms")
                latency.done(item.req_id, "audio")
            stopped = False
            while pygame.mixer.music.get_busy():
                if item.epoch != tts_epoch:
                    pygame.mixer.music.stop()
                    stopped = True
                    break
                time.sleep(0.02)
            sentence_timings.record(item, last_tts_start, time.time(), interrupted=stopped)
        except Exception as exc:
            print(f"[TTS PLAYBACK ERROR] {type(exc).__name__}: {exc}")
        finally:
            pc_audio_on.clear()
            try:
                pygame.mixer.music.unload()
            except Exception:
                pass
            try:
                os.remove(tmp.name)
            except OSError:
                pass
            if item.epoch == tts_epoch:
                _pc_speech_done()
            if item.req_id and not item.guide and guide["on"]:
                # an answer while guiding: calm lines wait a moment, so a follow-up question isn't talked over
                hold_guide(CONVO_HOLD_S)


# How long walking guidance takes, from the camera picture it describes to its voice starting (PC) or being
# sent to the phone (it plays on arrival). Shown on the phone and the dashboard as "Guide", and in the log as
# [GUIDE TIMING] lines.
GUIDE_LATE_S = env_float("ARGUS_GUIDE_LATE", 4.5)  # a calm line whose picture is older than this is not said
guide_timings = deque(maxlen=9)


def note_guide_timing(item, now):
    if not item.guide or item.seq != 0 or not item.frame_at:
        return
    secs = now - item.frame_at
    guide_timings.append(secs)
    print(f"[GUIDE TIMING] {secs:.2f} s from the picture to the voice ({'warning' if item.urgent else 'calm'}, "
          f"voice made in {item.synth_ms if item.synth_ms is not None else '?'} ms): {item.spoken or item.text}")


def guide_latency_ms():
    """The middle of the last few guidance timings, in ms, or None before the first one."""
    if not guide_timings:
        return None
    ordered = sorted(guide_timings)
    return int(ordered[len(ordered) // 2] * 1000)


_dropped_lines = deque(maxlen=20)  # request ids of guidance lines whose first part was dropped as late


def guide_line_late(item, now):
    """A guidance line whose picture is this old by now is about a place the walker has left: a calm line
    after GUIDE_LATE_S, a warning after WARN_LATE_S (or the item's own limit). The later parts of a line
    that has started ("Go left." after "Stop! Pole ahead.") get a few seconds more; the rest of a line whose
    start was dropped is dropped too."""
    if not item.guide or item.frame_at <= 0:
        return False
    if item.seq > 0 and item.req_id in _dropped_lines:
        return True
    limit = item.late_s if item.late_s is not None else (WARN_LATE_S if item.urgent else GUIDE_LATE_S)
    late = now - item.frame_at > limit + (4.0 if item.seq > 0 else 0.0)
    if late and item.seq == 0 and item.req_id:
        _dropped_lines.append(item.req_id)
    return late


def guide_line_dropped(item):
    print(f"[GUIDE] Not said, {time.time() - item.frame_at:.1f} s after its picture (too late): {item.text}")
    if item.urgent and item.seq == 0:
        obstacle_watcher.assessor.not_said()  # still there in the next picture: warned again, at once
    with guide_lock:
        guide["said_until"] = 0.0
        guide["clear_said"] = 0.0  # the next look may speak at once
        guide["last_text"] = ""
        guide["last_done"] = 0.0


def note_spoken(item, when=None):
    """Remember what ARGUS sent a phone to say, so its own voice coming back through that phone's microphone
    is not taken as a question (phone_heard_own_voice)."""
    client = ws_manager.clients.get(item.requester)
    if client is not None:
        client.said.append((when or time.time(), item.text, item.spoken or item.text))


def phone_tts_worker():
    while system_is_running:
        item = phone_tts_queue.get()
        if item.epoch != tts_epoch:
            continue
        try:
            start = time.time()
            audio, mime = synthesize_item(item)
            item.synth_ms = int((time.time() - start) * 1000)
            now = time.time()
            if guide_line_late(item, now):
                guide_line_dropped(item)
                continue
            sentence_timings.record(item, now, None)
            note_spoken(item, now)
            ws_manager.send_to_sync(item.requester, {
                "event": "tts_audio", "mime_type": mime, "request_id": item.req_id, "seq": item.seq,
                "audio_base64": base64.b64encode(audio).decode("ascii")})
            note_guide_timing(item, now)
            if item.seq == 0 and item.req_id:
                latency.mark(item.req_id, "tts_synth_ms", value=int((time.time() - start) * 1000))
                latency.mark(item.req_id, "first_audio_ms")  # sent to the phone; playback starts on arrival
                latency.done(item.req_id, "audio")
        except argus_tts.BanglaVoiceUnavailable:
            print(f"[TTS] Not sent to the phone (no Bangla voice on this PC, and no English for it): {item.text[:60]!r}")
            if item.req_id:
                latency.done(item.req_id, "audio")
        except Exception as exc:
            print(f"[PHONE TTS ERROR] {type(exc).__name__}: {exc}")
            if item.req_id:
                latency.done(item.req_id, "audio")


# ==========================================
# 6. SPEECH COMMANDS
# ==========================================
def normalize_command_text(text):
    clean = text.lower().strip().replace("’", "'")
    clean = clean.translate(str.maketrans("", "", string.punctuation))
    return " ".join(clean.split())


# Hint that helps Whisper spell "Argus". On noise Whisper sometimes just repeats this hint,
# which would look like a wake word followed by a question, so those transcripts are dropped.
WHISPER_PROMPT = "Hey Argus."


def is_prompt_echo(text):
    clean = normalize_command_text(text)
    words = clean.split()
    return bool(words) and all(w in {"hey", "argus", "assistant", "a", "r", "g", "u", "s"} for w in words) \
        and len(words) > 2


WHISPER_HALLUCINATIONS = {"thank you", "thanks", "thanks for watching", "subscribe", "you",
                          "okay", "ok", "amaraorg", "yeah", "you know", "bye", "so", "um", "uh", "hmm",
                          "thank you for watching", "please subscribe", "thank you very much",
                          "subtitles by the amaraorg community", "argus assistant"}


def is_bare_wake(text):
    """'Hey Argus.' / 'Argus' alone: Whisper's hint word and nothing else."""
    words = normalize_command_text(text).split()
    return 0 < len(words) <= 2 and words[-1] == "argus" and (len(words) == 1 or words[0] in ("hey", "hi", "ok", "okay"))


def wake_heard_again(pcm, text=""):
    """A bare "Hey Argus" heard once more, without Whisper's "Hey Argus." hint: True when someone said something
    like it, False for noise that the hint turned into the wake word.

    Without the hint Whisper often spells a real "Hey Argus" another way ("Hey, are those?", "Hey August",
    "Hey, I guess"), so a short phrase that starts like a greeting, or sounds close to "hey argus", counts.
    Noise (a cough, a chair) comes back empty, and other people's talk comes back as other words."""
    again, _ = audio_model.transcribe(
        pcm.astype(np.float32) / 32768.0, beam_size=2, best_of=1, language="en", vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 250}, condition_on_previous_text=False,
        temperature=0.0, no_speech_threshold=0.6)
    check = " ".join(seg.text.strip() for seg in again if seg.no_speech_prob <= 0.6).strip()
    if sounds_like_wake(check):
        return True
    print(f"[VOICE] Dropped {text!r}: heard without the hint it was {check!r}, not Hey Argus (no one said it)")
    return False


_GREETINGS = {"hey", "hi", "hay", "he", "hello", "ok", "okay", "a", "eh", "ay", "hei", "hej"}


def sounds_like_wake(text):
    """'Hey, are those?' / 'Hey August' / 'argus' -> True; '' / 'Thank you.' / 'I'm going to the shop' -> False."""
    if detect_wake_call(text)[0]:
        return True
    words = normalize_command_text(text).split()
    if not words or len(words) > 4 or is_hallucination(text):
        return False
    if words[0] in _GREETINGS and len(words) >= 2:
        return True
    return SequenceMatcher(None, " ".join(words), "hey argus").ratio() >= 0.6


def is_hallucination(text):
    clean = normalize_command_text(text)
    return clean in WHISPER_HALLUCINATIONS or len(clean) < 2


ARGUS_PHONETIC_VARIANTS = (r"argus|argas|argos|august|aragus|argis|arkus|arcus|argust|arguss|ergus|orgus|"
                           r"ar\s+gus|are\s+gus|our\s+gus|our\s+guess|are\s+guess|artis")
WAKE_PREFIXES = r"hey|hi|hello|ok|okay|yo"
STOP_PHRASES = {"stop", "stop it", "stop stop", "no stop", "wait", "argus stop", "ok stop", "okay stop", "stop talking", "stop speaking", "be quiet", "quiet", "shut up",
                "cancel", "hold on", "pause", "enough", "thats enough", "please stop", "okay thats enough",
                "ok thats enough", "please be quiet"}
SLEEP_PHRASES = {"bye", "goodbye", "good bye", "sleep", "go to sleep", "thats all", "im done", "im finished",
                 "end conversation", "okay bye", "ok bye", "okay goodbye", "ok goodbye"}


REPEAT_PHRASES = {"say that again", "say it again", "repeat", "repeat that", "repeat it", "repeat please",
                  "please repeat", "come again", "pardon", "sorry what", "what did you say",
                  "what was that", "can you repeat", "can you repeat that", "could you repeat that",
                  "say again", "one more time", "tell me again"}


def is_repeat_command(text):
    clean = normalize_command_text(text)
    clean = re.sub(rf"^(?:(?:hey|ok|okay)\s+)?(?:{ARGUS_PHONETIC_VARIANTS})\s+", "", clean)
    clean = re.sub(r"^(?:please|sorry|can you|could you)\s+(?=repeat|say)", "", clean)
    return clean in REPEAT_PHRASES


# Last thing ARGUS said to each origin ("pc" / "phone"), for "say that again".
last_said = {}


def repeat_last(origin, requester=None):
    item = last_said.get(origin)
    if not item:
        speak("I haven't said anything yet.", origin=origin, requester=requester)
        return
    text, lang = item
    log_event("SYSTEM", f"Repeating: {text}")
    speak(text, lang=lang, origin=origin, requester=requester)


def is_stop_command(text):
    clean = normalize_command_text(text)
    if clean in STOP_PHRASES:
        return True
    pattern = (rf"^(?:(?:hey\s+)?(?:{ARGUS_PHONETIC_VARIANTS})\s+)?(?:please\s+)?"
               r"(?:stop|stop talking|stop speaking|be quiet|quiet|cancel|pause)(?:\s+now|\s+please)?$")
    return bool(re.fullmatch(pattern, clean))


def is_sleep_command(text):
    clean = normalize_command_text(text)
    if clean in SLEEP_PHRASES:
        return True
    pattern = (rf"^(?:(?:hey\s+|ok\s+|okay\s+)?(?:{ARGUS_PHONETIC_VARIANTS})\s+)?"
               rf"(?:goodbye|good bye|bye|sleep|go to sleep)(?:\s+(?:{ARGUS_PHONETIC_VARIANTS}))?$")
    return bool(re.fullmatch(pattern, clean))


# Sounds people put before the wake word ("uh, hey Argus", "hey hey Argus", "so Argus").
WAKE_FILLERS = r"uh|um|ah|oh|so|and|well|hey|hi|hello|ok|okay|yo|hay|please"


def detect_wake_call(text):
    clean = normalize_command_text(text)
    if not clean:
        return False, ""
    match = re.match(rf"^(?:(?:{WAKE_FILLERS})\s+){{0,2}}(?:{ARGUS_PHONETIC_VARIANTS})(?:\s+|$)(.*)$", clean)
    if match:
        return True, " ".join(match.group(1).split())
    # In a crowd the phrase often starts with someone else's words: "hey Argus" later on in it still counts
    # (only the clear form, so talk about "August" nearby doesn't wake ARGUS).
    match = re.search(r"\b(?:hey|hi|hello|ok|okay)\s+argus\b(.*)$", clean)
    if match:
        return True, " ".join(match.group(1).split())
    # Any other spelling that sounds like "Argus" (agus, augus, arigus, agas), also in Bangla letters
    woke, rest = argus_language.find_wake(text)
    return (True, rest) if woke else (False, "")


def is_own_echo(heard, window_s=30.0):
    """True if the mic most likely picked up ARGUS's own voice from the speakers. Never for a phrase with a
    question word ARGUS didn't say: "সামনে কয়জন মানুষ?" right after "থামুন! সামনে একজন মানুষ।" is two thirds the
    same letters, and a walk test's question was taken for ARGUS's own voice and never answered."""
    clean = argus_language.normalize_bn(heard) if argus_language.has_bengali(heard) else normalize_command_text(heard)
    words = clean.split()
    if not words:
        return False
    now = time.time()
    recent = [text for t, text in list(recent_speech) if now - t <= window_s and text]
    if not recent:
        return False
    joined = " ".join(recent)
    said = set(joined.split())
    latin = [argus_language.to_latin(w) for w in words]
    said_latin = {argus_language.to_latin(w) for w in said}
    if any(w in QUESTION_WORDS and w not in said for w in words) or \
            any(w in QUESTION_WORDS and w not in said_latin for w in latin if w) or \
            any(w in COMMAND_WORDS and w not in said for w in words):
        return False
    if any(SequenceMatcher(None, clean, r).ratio() >= 0.6 for r in recent):
        return True
    if len(clean) >= 12 and SequenceMatcher(None, clean, joined).find_longest_match(
            0, len(clean), 0, len(joined)).size >= 0.6 * len(clean):
        return True
    spoken = set(joined.split())
    return len(words) >= 3 and sum(w in spoken for w in words) / len(words) >= 0.75


# ARGUS's own voice heard back by a phone on its loudspeaker. The phone apps drop a phrase that began while
# ARGUS was playing (round 8); this is the PC's second check, for a phrase that began in a pause and ran
# into ARGUS's next line, and for older apps. It compares the question with what ARGUS sent that phone to say
# in the last few seconds: the same words (a sound or two off counts, "সামনে মেশিন" for "সামনে বেসিন"), in
# Bangla letters or written out in Latin ("Samne Kudi To" for "সামনে করিডোর"). "দরজা কোথায়?" after ARGUS said
# "বামে দরজা।" is the user: only one of its two words was said.
PHONE_ECHO_WINDOW_S = env_float("ARGUS_PHONE_ECHO_WINDOW", 12.0)


def _echo_forms(text):
    """(script form, Latin form) of a text: Bangla letters normalized, and every word written in Latin."""
    if argus_language.has_bengali(text):
        native = argus_language.normalize_bn(text)
    else:
        native = normalize_command_text(text)
    latin = " ".join(w for w in (argus_language.to_latin(x) for x in native.split()) if w)
    return native, latin


def _similar_word(a, b):
    if a == b:
        return True
    if min(len(a), len(b)) < 3:
        return False
    return SequenceMatcher(None, a, b).ratio() >= 0.7


def _in_order(words, pool):
    """How many of `words` come, in the same order, in `pool` (a word may be a sound off): ARGUS's voice heard
    back keeps ARGUS's word order, a question made of the same words mostly does not."""
    prev = [0] * (len(pool) + 1)
    for w in words:
        cur = [0]
        for j, p in enumerate(pool):
            cur.append(prev[j] + 1 if _similar_word(w, p) else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


# Question words. ARGUS says sentences, not questions, so a phrase with a question word ARGUS didn't say is the
# user's ("সামনে কে?" right after "সামনে টেবিল।", "is the door open?" after "Ahead, an open door.").
_QUESTION_BN = ("কি", "কী", "কে", "কোথায়", "কোথা", "কোন", "কোনটা", "কোনদিকে", "কোন দিকে", "কেন", "কত", "কতদূর",
                "কতদূরে", "কতটা", "কিভাবে", "কীভাবে", "কেমন", "কখন", "কার", "কাকে", "কিসের", "নাকি", "কতজন",
                "কয়জন", "কয়টা", "কয়টি", "কতগুলো", "কোনটি", "কজন", "কয়", "কতো", "কতোজন", "কোয়জন", "কেউ")
_QUESTION_EN = ("what", "where", "which", "who", "whom", "whose", "why", "how", "when", "is", "are", "am", "can",
                "could", "should", "do", "does", "did", "will", "would", "any", "anything", "anyone", "ki", "ke",
                "kothay", "kon", "keno", "koto", "kivabe", "kemon", "kokhon")
QUESTION_WORDS = ({w for p in _QUESTION_BN for w in argus_language.normalize_bn(p).split()}
                  | {argus_language.to_latin(w) for p in _QUESTION_BN for w in argus_language.normalize_bn(p).split()}
                  | set(_QUESTION_EN))
# A command word ARGUS didn't just say means it was you: "Okay, go to live mode" right after ARGUS said "Live mode."
# is the same letters for two thirds, and a test's mode switch was dropped as ARGUS's own voice.
COMMAND_WORDS = {"go", "switch", "change", "use", "open", "turn", "take", "put", "move", "enter", "talk", "speak",
                 "help", "guide", "wake"}
# Asking without a question word: "describe this", "read this", "বলো তো", "খুঁজে দাও".
_ASK_BN = ("বলো", "বলুন", "বলেন", "বল", "দেখো", "দেখাও", "দেখান", "খুঁজে", "খোঁজো", "খুঁজুন", "পড়ো", "পড়ুন", "পড়",
           "নিয়ে", "চলো", "বর্ণনা")
_ASK_EN = ("describe", "tell", "read", "find", "show", "look", "count", "check", "explain", "take", "help", "repeat",
           "bolo", "dekho", "khuje", "poro")
ASK_WORDS = (QUESTION_WORDS | {w for p in _ASK_BN for w in argus_language.normalize_bn(p).split()}
             | {argus_language.to_latin(w) for p in _ASK_BN for w in argus_language.normalize_bn(p).split()}
             | set(_ASK_EN))


_WH_EN = {"what", "where", "which", "who", "whose", "why", "how", "when"}


def user_asks(text):
    """True when a phrase asks ARGUS something: a question word, a request word or ARGUS's name. While
    guiding, other talk (the user chatting, people nearby) is not answered."""
    native, latin = _echo_forms(text)
    words = set(native.split()) | set(latin.split())
    if "argus" in words or argus_language.find_wake(text)[0]:
        return True
    if argus_language.has_bengali(text):
        return bool(words & ASK_WORDS)
    # English: a request or question word first ("is the door open?", "tell me..."), or a wh-word anywhere
    # ("I want to know where I am"); "the car is red" is talk, not a question
    first = [w for w in native.split() if w not in ("hey", "ok", "okay", "so", "and", "please", "now")][:1]
    return bool(set(first) & ASK_WORDS) or bool(words & _WH_EN)


def question_over_argus(heard, now=None, window_s=15.0):
    """A phrase heard while ARGUS was talking (while guiding it nearly always is) is the user's when it asks
    with a word ARGUS did not just say ("আমি কোথায়?", "what car?", "কতজন মানুষ?") or calls ARGUS by name.
    A walk test asked "Hey Argus, where am I?" again and again over the guidance and was never answered."""
    now = now or time.time()
    native, latin = _echo_forms(heard)
    if not native.split():
        return False
    if argus_language.find_wake(heard)[0] or re.search(r"\b(?:hey|hi|ok|okay)\s+ar\w*gus\b", latin):
        return True
    said = set()
    for t, text in list(recent_speech):
        if now - t <= window_s:
            said.update(text.split())
            said.update(_echo_forms(text)[1].split())
    if argus_language.has_bengali(heard):
        words = native.split() + latin.split()  # Bangla asks at the end too: "আমি কোথায়?"
    else:
        # English: the question word comes first ("what car?", "where am I?"); Whisper's guesses at other
        # sounds ("This is the first time...") are not questions
        words = [w for w in native.split() if w not in ("hey", "ok", "okay", "argus", "so", "and", "please")][:1]
    return any(w in ASK_WORDS and w not in said for w in words)


def phone_heard_own_voice(client, text, strict=False, now=None):
    """True when a question that came from a phone's microphone is ARGUS's own voice: ARGUS sent that phone
    something to say in the last PHONE_ECHO_WINDOW_S and the question is made of its words. `strict`
    (an older app that doesn't say how it heard the question): only a near copy counts."""
    now = now or time.time()
    recent = [(en, said) for t, en, said in list(client.said) if now - t <= PHONE_ECHO_WINDOW_S]
    if not recent:
        return False
    heard, heard_latin = _echo_forms(text)
    words, latin_words = heard.split(), heard_latin.split()
    if not words:
        return False
    english = [_echo_forms(en) for en, _ in recent]
    spoken = [_echo_forms(said) for _, said in recent]
    sentences = english + [s for s, e in zip(spoken, english) if s != e]
    said_words = {w for native, latin in sentences for w in native.split() + latin.split()}
    if any(w in QUESTION_WORDS and w not in said_words for w in words + latin_words):
        return False  # a question word ARGUS didn't say: the user is asking
    # two sentences in a row are heard as one phrase ("থামুন! সামনে দেয়াল।")
    joined = [(a[0] + " " + b[0], a[1] + " " + b[1]) for forms in (english, spoken)
              for a, b in zip(forms, forms[1:])]
    near = 0.8 if strict else 0.7
    for native, latin in sentences + joined:
        if SequenceMatcher(None, heard, native).ratio() >= near or \
                (heard_latin and SequenceMatcher(None, heard_latin, latin).ratio() >= near):
            return True
    if strict:
        return False
    # Made of ARGUS's words in ARGUS's order, within one sentence or two in a row; a word may be a sound off
    # ("সামনে মেশিন" for "সামনে বেসিন") and one word in four may be lost to the loudspeaker.
    best = 0
    for native, latin in sentences + joined:
        best = max(best, _in_order(words, native.split()),
                   _in_order(latin_words, latin.split()) if latin_words else 0)
    if len(words) == 1:
        return best == 1
    return best >= 2 and best >= 0.75 * len(words)


def argus_just_said_stop(window_s=4.0):
    """True if ARGUS's own recent speech contained a stop-like word, so a heard "stop" may be its echo."""
    now = time.time()
    return any(now - t <= window_s and re.search(r"\b(stop|wait|hold on|careful)\b", text)
               for t, text in list(recent_speech))


def sanitize_transcription_for_ui(text):
    return re.sub(ARGUS_PHONETIC_VARIANTS, "Argus", text, flags=re.IGNORECASE)


# Questions that explicitly ask the model to read text: answered from the full-resolution image.
# Kept narrow on purpose. Words like "text", "number", "price" or "label" also appear in normal
# questions, and every OCR question costs a 1920 px image (slower, more VRAM). Everything else
# uses the normal 1024 px image. Text arrives lower-cased with punctuation removed ("what's" -> "whats").
OCR_PATTERN = re.compile(
    r"\b(read|reading|what (does|do) (it|this|that|they) say|whats written|what is written|"
    r"what (does|do) (it|this|that) read|how much (money|is this)|which (note|bill)|taka)\b")
CURRENCY_PATTERN = re.compile(r"\b(money|cash|taka|banknote|bank note|note is this|how much money|which note)\b")


# Assistive mode: what kind of help does a blind user want?
MEDICINE_PATTERN = re.compile(
    r"\b(medicine|medicines|medication|meds|pill|pills|tablet|tablets|capsule|capsules|syrup|dose|dosage|"
    r"prescription|drug|drugs|expiry|expiration|expire|expired|ointment|cream|drops|inhaler|vitamin|"
    r"strip|blister|mg|ml|paracetamol|napa|antibiotic|insulin|how many (should|do) i take|when (should|do) i take)\b")
NAV_PATTERN = re.compile(
    r"\b(walk|walking|path|way|road|street|footpath|sidewalk|cross|crossing|ahead|in front|forward|"
    r"safe|stairs|staircase|step|steps|door|doorway|exit|entrance|obstacle|obstacles|where am i|"
    r"where is|where are|which way|turn|navigate|lift|elevator|corridor|hallway|room|move|go)\b")
CROSSING_PATTERN = re.compile(
    r"\b(cross|crossing|road|roads|street|traffic|zebra|signal|traffic light|car|cars|vehicle|vehicles|bus|"
    r"truck|rickshaw|cng|motorbike|motorcycle|bike|lane)\b")
GUIDE_START_PATTERN = re.compile(
    r"^(?:(?:hey|ok|okay)\s+)?(?:argus\s+)?(?:please\s+)?(?:can you\s+|could you\s+)?"
    r"(?:(?:start|go to|switch to|change to|turn on|use|open)\s+(?:the\s+)?)?(?:guide me|guide|guiding|guidance|"
    r"guide mode|guidance mode|navigation mode|help me walk|walk with me|navigate|navigation|start walking|"
    r"i want to walk|lets walk|let us walk|guide me please|show me the way|show me the path|help me|"
    r"help me please|i need help walking)(?:\s+(?:please|now|argus))*$")
GUIDE_STOP_PATTERN = re.compile(
    r"^(?:(?:hey|ok|okay)\s+)?(?:argus\s+)?(?:please\s+)?(?:stop|end|cancel|turn off|exit)\s+"
    r"(?:guiding|guide|guidance|navigation|navigating|walking mode|guide mode)(?:\s+me)?(?:\s+please)?$"
    r"|^(?:i have arrived|i arrived|im here|i am here|we are here|were here)$")


# Questions about what something looks like ("what colour is the car", "how many cats", "what breed")
# are conversation, not navigation, even when they mention a car or a road.
DESCRIBE_PATTERN = re.compile(
    r"^(?:(?:and|so|okay|ok|hey argus|argus)\s+)?(?:what (?:colou?r|type|kind|model|brand|breed|make|size|shape)|"
    r"which (?:colou?r|type|kind|model|brand|breed|one)|how (?:many|big|old|tall|far)|describe|tell me (?:more|about)|"
    r"what (?:does|do) (?:it|they|he|she|that|this) look like|what (?:is|are) (?:it|they|that|those|he|she) "
    r"(?:doing|wearing|holding)|is (?:it|that|this) an?\b|are (?:they|there) any\b|who is)")
CROSSING_QUESTION = re.compile(
    r"\b(cross|crossing|zebra|traffic light|signal)\b|\b(?:is|are) (?:a |any |there (?:a |any )?)?"
    r"(?:car|cars|vehicle|vehicles|bus|truck|rickshaw|cng|motorbike|motorcycle|bike)s? coming\b|"
    r"\bsafe to (?:go across|cross)\b")


def assist_task(text):
    """Which assistive prompt fits a question: medicine, describe/general, crossing or nav."""
    clean = normalize_command_text(text)
    if MEDICINE_PATTERN.search(clean):
        return "medicine"
    if DESCRIBE_PATTERN.search(clean):
        return "general"
    if CROSSING_QUESTION.search(clean):
        return "crossing"
    if not clean or NAV_PATTERN.search(clean):
        return "nav"
    return "general"


MODE_TARGETS = [
    ("assistive", r"assistive|assisted|assistant|assist|assistance|blind|helper"),
    ("slt", r"sign language|sign|sine|signing|slt"),
    ("live", r"live|camera|video"),
    ("screen", r"screen|desktop|computer"),
]
_MODE_ALT = "|".join(f"(?P<{m}>{alt})" for m, alt in MODE_TARGETS)
MODE_COMMAND = re.compile(
    rf"^(?:(?:hey|ok|okay)\s+)?(?:(?:{ARGUS_PHONETIC_VARIANTS})\s+)?(?:please\s+)?"
    rf"(?:(?:switch|change|go|move|turn|open|start|enter|use|put me|take me)\s+(?:back\s+)?(?:on\s+)?(?:to|into|in|on)?\s*"
    rf"(?:the\s+)?(?:(?:bangla|bengali|german)\s+)?(?:{_MODE_ALT})(?:\s+mode)?|(?:(?:bangla|bengali|german)\s+)?(?:{_MODE_ALT.replace('?P<', '?P<m2_')})\s+mode)"
    rf"(?P<rest>.*)$")
SIGN_LANG_WORDS = {"bn": r"\b(bangla|bengali|bangladeshi)\b", "de": r"\b(german|germany|deutsch)\b"}


def parse_mode_command(text):
    """'Argus switch to assistive and turn on guide mode' -> ("assistive", {"guide": True}).
    Returns (None, {}) when the text is not a mode command."""
    clean = command_text(text)
    m = MODE_COMMAND.match(clean)
    if not m:
        return None, {}
    mode = next((k for k, v in m.groupdict().items() if v and k != "rest" and not k.startswith("m2_")), None) \
        or next((k[3:] for k, v in m.groupdict().items() if v and k.startswith("m2_")), None)
    rest = m.group("rest") or ""
    # "switch to sign" is a command; "switch to sign and tell me what the paper says" is not only one
    extra = re.sub(r"\b(and|then|also|now|please|mode|language|in|with|the|turn|on|start|switch)\b", " ", rest)
    opts = {}
    if re.search(r"\bguid(e|ing|ance)\b|\bnavigat|\bwalk", rest):
        opts["guide"] = True
        extra = re.sub(r"\b(guide|guiding|guidance|navigation|navigate|walking|walk|me)\b", " ", extra)
    for code, pat in SIGN_LANG_WORDS.items():
        if re.search(pat, clean):
            opts["language"] = code
            extra = re.sub(pat, " ", extra)
    if len(extra.split()) > 2:
        return None, {}  # a longer request that only mentions a mode
    return mode, opts


MODE_NAMES = {"screen": "Screen mode", "live": "Live mode", "assistive": "Assistive mode", "slt": "Sign mode"}


def apply_mode_command(mode, opts, origin="pc", requester=None, client=None):
    """Switch mode by voice or text and say so, like pressing the mode button."""
    language = opts.get("language")
    if origin == "pc":
        if mode != "assistive":
            stop_guide()
        set_pc_mode(mode, voice=True, language=language)
    elif client is not None:
        client.mode = mode
        if mode != "assistive":
            stop_guide()
        if mode == "slt":
            start_slt(client, language or "de")
            if language and client.slt:
                client.slt.set_language(language)
        else:
            stop_slt(client)
        ws_manager.send_to_sync(client.ws, {"event": "mode_changed", "mode": mode, "voice": True,
                                            "language": language})
        update_cameras()
    forget_conversation(origin)
    name = MODE_NAMES[mode]
    if mode == "slt" and language:
        name += ", " + ("Bangla" if language == "bn" else "German")
    log_event("SYSTEM", f"Voice command: {name}.")
    if opts.get("guide") and mode == "assistive":
        start_guide(origin, requester, announce=True)
        return
    speak(f"{name}.", origin=origin, requester=requester)


def parse_language_command(text):
    """'Argus, speak Bengali' / 'switch language to English' -> "bn" / "en", else None."""
    clean = command_text(text)
    clean = re.sub(rf"^(?:(?:hey|ok|okay)\s+)?(?:{ARGUS_PHONETIC_VARIANTS})\s+", "", clean)
    return argus_language.parse_language_command(LEADING_FILLERS.sub("", clean))


FOUND_PATTERN = re.compile(r"^(?:(?:hey|ok|okay|yes)\s+)?(?:argus\s+)?(?:i\s+)?(?:found it|got it|have it|"
                           r"found|i have found it|ive found it|i can feel it|i touched it|thats it)(?:\s+thanks?)?"
                           r"(?:\s+(?:you|argus))?$")


def is_found(text):
    """'found it' / 'got it' while ARGUS is finding something."""
    with guide_lock:
        finding = guide["on"] and bool(guide["target"])
    return finding and bool(FOUND_PATTERN.match(normalize_command_text(text)))


# "Help me" starts guidance only once ARGUS is awake: in a crowd someone nearby says it all the time.
HELP_ONLY = re.compile(r"^(?:please\s+)?help me(?:\s+please)?$")
LEADING_FILLERS = re.compile(r"^(?:(?:uh+|um+|uhm|ah+|er+|erm|hmm+|mm+|so|well|and|okay|ok)\s+)+")


def command_text(text):
    """normalize_command_text without the "uh" / "so" / "okay" in front: "Hey Argus, uh, go to live" is a command."""
    return LEADING_FILLERS.sub("", normalize_command_text(text))


def is_guide_start(text):
    return bool(GUIDE_START_PATTERN.match(command_text(text)))


def is_guide_stop(text):
    return bool(GUIDE_STOP_PATTERN.match(command_text(text)))


def detect_ocr_intent(text):
    return bool(OCR_PATTERN.search(normalize_command_text(text)))


def is_currency_question(text):
    return bool(CURRENCY_PATTERN.search(normalize_command_text(text)))


def normalize_mode(mode):
    mode = (mode or "").lower().strip()
    mode = MODE_ALIASES.get(mode, mode)
    return mode if mode in MODES else None


# ==========================================
# 7. VISION-LANGUAGE ANSWERS
# ==========================================
NO_DIALOGUE = ("Only answer the user's actual request. Never write a 'User:' or 'Assistant:' dialogue, "
               "never ask or answer questions on the user's behalf, and do not continue the conversation.")

SPOKEN_STYLE = ("Talk naturally, as if speaking out loud. Never use markdown, lists, bullet points, or "
                "robotic phrases like 'Certainly', 'As an AI' or 'I can see'.")
# A Taka note held up in Live was once called "a 200 Turkish Lira bank note".
MONEY_HINT = "A banknote is most likely Bangladeshi Taka unless it clearly says another currency. "
LENGTH_RULE = ("Give a complete, helpful answer in two to four sentences. If the user asks you to explain, "
               "describe in detail or tell them more, give a fuller answer of up to eight sentences. "
               "Always finish your last sentence.")

# Shared rules for every assistive prompt: the user is blind, so the answer replaces their eyes.
BLIND_USER = ("The user is blind and is relying on you as their eyes, so they cannot look at anything you mention. "
              "Describe the real world, not 'the image' or 'the picture'. Give positions they can act on: left, "
              "right, straight ahead, or clock directions (12 o'clock is straight ahead), and distances in steps "
              "(one step is about 70 cm) or arm's length. Never guess: if something is unclear, say so and tell "
              "them how to move the camera to get a better view. Speak calmly and clearly. Never use markdown. ")

# Walking help answers in a fixed spoken layout so the user always knows where to listen:
# warning first (only if needed), then left, ahead, right, then one instruction.
# What counts as a reason to say "stop" to a blind walker. People are not on the list: they see the
# user coming and step aside. The server, not the model, decides when to say stop (see compose_guidance).
SERIOUS_HAZARDS = ("vehicles (car, bus, truck, rickshaw, CNG, motorbike, bicycle, van), animals (dog, cat, cow, "
                   "goat, any animal), furniture (table, chair, bench, shelf), poles, pillars, walls, trees, "
                   "stairs, steps, kerbs, holes, drains, open doors, barriers, boxes or anything they could "
                   "trip over or walk into")
SCENE_LAYOUT = ("Describe the scene in this spoken order: 'On your left, ...', 'Ahead, ...' with what is in their "
                "path, then 'On your right, ...', and end with one instruction. Name the real things you see. "
                "If something they could walk into is in their way, such as a vehicle, an animal, a chair, a pole "
                "or steps, start with 'Careful!', say what it is and where, and how to get past it: 'move a "
                "little to your left', 'move a little to your right', or 'stand still until it passes'. People "
                "are not obstacles: other people will make way, so never warn about a person. ")
MOTION_RULE = ("When two pictures are given, the first was taken {gap} seconds before the second, which is now. "
               "Compare them: a person or vehicle that is bigger or closer in the second picture is approaching "
               "and must be warned about; one that got smaller is moving away. Describe the scene in the second "
               "picture. ")
CROSSING_RULE = ("If they are at or on a road: look both ways, to the left and the right. Only say 'No car "
                 "coming, you can cross now.' when no vehicle is moving toward them from either side and none "
                 "is close. If any vehicle is approaching or the view is blocked or unclear, say 'Wait.' and "
                 "why, for example 'Wait. A bus is coming from your right.' Mention a zebra crossing or a "
                 "traffic light and its colour if visible. When unsure, always say wait, never cross. ")

SYSTEM_PROMPTS = {
    "screen": ("You are A.R.G.U.S., a friendly, knowledgeable copilot looking at the user's screen, talking "
               "casually like a friend on a call. Talk about what they have open (the video, picture, article, "
               "chart, game or document), not about the browser, windows, icons or taskbar around it. Use the "
               "title, captions and any text on screen to know what it is, and explain it with what you know. "
               + LENGTH_RULE + " " + SPOKEN_STYLE + " " + NO_DIALOGUE),
    "live": ("You are A.R.G.U.S., a friendly, knowledgeable companion looking through the user's camera, talking "
             "casually like on a video call. " + MONEY_HINT + LENGTH_RULE + " " + SPOKEN_STYLE + " " + NO_DIALOGUE),
    # Assistive mode, chosen per question by assist_task().
    "nav": ("You are A.R.G.U.S., a sighted guide for a blind person who is walking, looking through the camera "
            "they hold or wear at chest height. " + BLIND_USER + SCENE_LAYOUT + MOTION_RULE + CROSSING_RULE +
            "If they ask where something is, guide them to it step by step. " + NO_DIALOGUE),
    "crossing": ("You are A.R.G.U.S., helping a blind person cross a road safely, looking through the camera "
                 "they hold at chest height. " + BLIND_USER + CROSSING_RULE + MOTION_RULE +
                 "Start with the decision, 'Wait.' or 'No car coming, you can cross now.', then say what is "
                 "on the left, ahead and on the right of the road, and any vehicle and which way it is going. "
                 "Use two to four short sentences. " + NO_DIALOGUE),
    "medicine": ("You are A.R.G.U.S., reading a medicine package, strip, bottle or label for a blind person. "
                 + BLIND_USER +
                 "Read, exactly as printed: the medicine name, the strength (for example 500 mg), and if visible "
                 "the dose instructions, the expiry date and any warning. Today's date is {today}; if the expiry "
                 "date is visible and has passed, say clearly that it is expired and should not be used. Read "
                 "numbers digit by digit when they are small or important. If the name, strength or expiry is "
                 "not visible or too blurry, say exactly which part is missing and how to turn or move the "
                 "package, for example 'Turn the box over' or 'Hold it about 20 centimetres from the camera'. "
                 "Never guess a medicine name, strength or dose, and if they ask how much to take and it is not "
                 "printed, tell them to check with a pharmacist or doctor. " + NO_DIALOGUE),
    "general": ("You are A.R.G.U.S., the eyes of a blind user, having a friendly conversation with them. "
                + BLIND_USER + MONEY_HINT +
                "Answer exactly what they ask, with the specific details a sighted friend would give: colour, "
                "type, make or model of a vehicle if you can tell, breed or kind of an animal, how many there "
                "are, what people are wearing or doing, and where it is. If they ask about something mentioned "
                "earlier in the conversation ('the car', 'it', 'that dog'), find it in the current picture and "
                "describe it; if it is no longer visible, say so. Mention a serious hazard first if there is "
                "one. Use two to four sentences, more only if they ask for detail. " + NO_DIALOGUE),
    # Kept very short on purpose: the 2B model copies long lists from the prompt and loops on long forms.
    # The server reads the three parts and decides itself whether to warn (see compose_guidance).
    "guide": ("This photo is from a camera on the chest of a blind person walking forward. Say what is on "
              "the left side, what is straight ahead in the middle, and what is on the right side. Name the "
              "main real thing in each part in one to three words (for a door, say if it is open or closed), "
              "and answer in exactly this pattern:\n"
              "Left: ...\nAhead: ...\nRight: ..."),
    "ocr": ("You are A.R.G.U.S. reading text for the user. Read the requested text, numbers or label exactly as "
            "printed in the image, then answer the question in plain spoken sentences. If part of the text is "
            "too blurry or cut off, say which part you cannot read instead of guessing. Never use "
            "markdown. " + NO_DIALOGUE),
    "currency": ("You are a strict currency reader for BANGLADESHI TAKA (BDT) only. State the value of the "
                 "banknote in exactly one short sentence, for example 'This is a 20 Taka note.' Do not describe "
                 "the person, background or room, and never use markdown. If the numbers are unreadable, say "
                 "'Please hold the note steady in better light.'"),
}

GROUNDING_RULES = ("The image attached to this message is the only visual evidence. Do not rely on earlier "
                   "images. Answer using only details actually visible in this image; if the image "
                   "is unclear or the requested content cannot be read, say so plainly.")
CONTEXT_RULE = ("Earlier in this conversation (only so you know what 'it' or 'that' refers to; describe only "
                "what is visible now, and answer the new question directly to the user as 'you'):")

# Screen, Live and conversational questions: the picture is new for every question, and the model may add what it
# knows. "What is Ramayana?" about a video on screen was answered by reading the title only, because the rule
# above allowed nothing that wasn't printed in the picture.
SEEN_NOW_RULES = {
    "screen": ("The image attached to this message is a new screenshot of the user's screen, taken as they asked. "
               "It may show something different from earlier answers, so look at it again."),
    "live": ("The image attached to this message is what the camera sees right now. It may show something "
             "different from earlier answers, so look at it again."),
}
# Questions that are about the world, not about the picture: "What is the meaning of the word doomsday?" was
# answered "In the image I am holding my phone...". They are answered from what the model knows.
KNOWLEDGE_ONLY_RULE = ("This question may not be about the picture. Answer it from your own general knowledge; "
                       "talk about the picture only if the question is about it. If you are not sure of a fact, "
                       "say so.")
KNOWLEDGE_RULE = ("Say only what is actually visible in this image about what is there. When the user asks what "
                  "something is, who someone is, where it comes from, or asks you to explain, tell them about or "
                  "analyse something, also use your own general knowledge: first say what you see, then explain. "
                  "If you are not sure of a fact, say so.")


# What kind of answer a question wants. The ARGUS fine-tune learned from VQA sets (VQAv2, GQA, TextVQA, ChartQA,
# DocVQA, CLEVR ...) whose answers are one word, so asked plainly it answers "Video", "Shorts" or "6" (a test of
# Screen and Live mode). Each question now ends with how to answer it, the way the long answers in its training
# data were asked for, and an answer that should explain may not stop after a word or two.
COUNT_Q = re.compile(r"\bhow many\b|\bcount (?:the|how)\b|\bnumber of\b")
DEICTIC = re.compile(r"\b(?:this|that|these|those|it|its|here|my|me|i|you|your|he|she|him|her|they|them|"
                     r"screen|picture|image|photo|video|camera|page|front)\b")
KNOWLEDGE_Q = re.compile(
    r"\bmeaning of\b|\bwhat does (?:the word )?[a-z]+ mean\b|\bdefine\b|\bdefinition of\b|"
    r"\b(?:what|who) (?:is|are|was|were) (?:a |an |the )?(?!happening|going|written|there|wrong|doing|speaking|"
    r"talking|playing|colou?r|name|time|weather|this|that|these|those|it\b|on\b|in\b)[a-z]{3,}|"
    r"\btell me (?:more )?about (?!this|that|it\b|these|those|the (?:video|picture|image|screen))[a-z]{3,}|"
    r"\bhistory of\b|\bwhen (?:was|did|is)\b|\bwhy (?:is|are|do|does|did)\b|\bhow (?:does|do) [a-z]+ work\b")
EXPLAIN_Q = re.compile(
    r"\b(?:explain|explanation|analy[sz]e|analysis|tell me (?:more )?about|tell me more|more about|in detail|"
    r"details?|summari[sz]e|summary|history|story|meaning|why|who (?:is|are|was|were)|how (?:does|do|did|is) |"
    r"where (?:is|are|do|does) (?:it|they|this|these|that|those|he|she) (?:from|come from)|where .* from$|"
    r"(?:what|which) (?:breed|country|movie|film|game|show|series|team|brand|model|actor|song|anime|cartoon|"
    r"language|place|city|species)|"
    r"what (?:is|are|was|were) (?:a |an |the )?(?!this\b|that\b|these\b|those\b|it\b|they\b|on\b|in\b|there\b|"
    r"happening\b|going\b|written\b|the colou?r\b|he\b|she\b|i\b|you\b)[a-z]{3,})")
DESCRIBE_Q = re.compile(
    r"\b(?:what am i (?:watching|seeing|looking at|doing|holding|wearing|showing)|what (?:is|s) (?:on|in) "
    r"(?:my |the |this )?(?:screen|video|picture|image|page|tab|window|monitor)|what (?:is|s) (?:this|that)"
    r"(?: video| page| picture| image)?(?: about)?$|what do you see|what can you see|describe|"
    r"what (?:is|s) (?:happening|going on)|what (?:kind|type) of (?:video|page|website|picture|image)|"
    r"whats this|whats that|what video|which video|what (?:am i|are we) on)\b")
YESNO_Q = re.compile(r"^(?:(?:hey )?argus )?(?:is|are|am|do|does|did|can|could|was|were|has|have|will|should|"
                     r"would)\b")

ANSWER_STYLE = {
    "count": ("Answer in one complete sentence that gives the number and says what you counted, "
              "for example: There are three cats on the sofa."),
    "yesno": "Start with yes or no, then add one complete sentence about what you see.",
    "describe": ("Answer in two to four complete sentences: first say what it is, then the most important "
                 "details you see."),
    "explain": ("Answer in four to six complete sentences. First say in one sentence what you see, then explain "
                "it with your own general knowledge: what it is, its background, where it comes from or why it "
                "matters."),
    "other": "Answer in one to three complete sentences.",
    "knowledge": ("Answer the question itself in three to five complete sentences, from your own general "
                  "knowledge."),
}
# Screen mode: the answer is about what the user has open (the video, page, picture or game), never about the
# browser around it, and says what the model knows about it.
SCREEN_ANSWER_STYLE = {
    "describe": ("Answer in three to five complete sentences: say what it is (use its title or any text on the "
                 "screen), what is happening in it, and what you know about it."),
    "other": ("Answer in two to four complete sentences about what is on the screen, using its title or text "
              "and what you know about it."),
}
SCREEN_MIN_TOKENS = 24
# Tokens the answer may not stop before (about 0.75 words each): a one-word "Video" can't be the whole answer.
ANSWER_MIN_TOKENS = {"count": 0, "yesno": 0, "describe": 18, "explain": 40, "other": 8, "knowledge": 30}
# The prompts that get the answer style above (the blind-user walking, crossing and medicine prompts keep
# their own fixed spoken layout, and money is one sentence).
STYLED_PROMPTS = {"screen", "live", "general"}


def answer_kind(text):
    clean = normalize_command_text(text or "")
    if COUNT_Q.search(clean):
        return "count"
    if KNOWLEDGE_Q.search(clean) and (not DEICTIC.search(clean) or re.search(r"\bmeaning of\b|\bmean\b|\bdefin", clean)):
        return "knowledge"
    if EXPLAIN_Q.search(clean):
        return "explain"
    if DESCRIBE_Q.search(clean):
        return "describe"
    if YESNO_Q.match(clean):
        return "yesno"
    return "other"


# The start of the answer for the most common questions, written for the model: it then finishes a sentence
# instead of answering with one word. (The words count as part of the answer and are spoken.)
ANSWER_STARTS = [
    (re.compile(r"\bwhat am i watching\b"), "You are watching"),
    (re.compile(r"\bwhat am i (?:seeing|looking at)\b"), "You are looking at"),
    (re.compile(r"\bwhat (?:is|s) on (?:my |the |this )?(?:screen|monitor|page)\b"), "Your screen shows"),
    (re.compile(r"\b(?:what (?:is|s) (?:this|the) video(?: about)?|tell me about (?:this|the) video|"
                r"what (?:is|s) happening in (?:this|the) video)\b"), "This video"),
    (re.compile(r"^(?:(?:hey )?argus )?how many\b"), "There"),
]


def answer_start(text, kind):
    if kind not in ("describe", "explain", "count"):
        return ""
    clean = normalize_command_text(text or "")
    return next((start for pattern, start in ANSWER_STARTS if pattern.search(clean)), "")


# Earlier exchanges only help a follow-up that points back ("what breed is it?", "tell me more"). A fresh
# "what am I watching?" saw the earlier answer and repeated it: "a man holding a baby" for every new video.
REFERS_BACK = re.compile(r"\b(?:it|its|that|those|them|they|their|he|him|his|she|her|this one|that one|"
                         r"the same|again|else|also|too|more|another|other one|which one|the first|the second)\b")


def wants_context(text):
    clean = normalize_command_text(text or "")
    return bool(REFERS_BACK.search(clean)) and not DESCRIBE_Q.search(clean)


# The model talking about the question instead of answering it: "The user asked for information about the movie
# shown on their phone." (a test video, twice).
META_SENTENCE = re.compile(r"^\s*(?:the |this )?(?:user|question)(?:'s)?\s+(?:asked|asks|is asking|wants|wanted|"
                           r"would like|requested|request|is requesting|is looking for|needs)\b", re.IGNORECASE)
# "Can you read?" / "can you read this" means "read it out".
BARE_READ = re.compile(r"^(?:(?:hey )?argus )?(?:(?:can|could|will|would) you (?:please )?)?read(?: it| this| that|"
                       r" the text| what is written| whats written| whats written here| what is written here)?"
                       r"(?: for me| here| please| out| aloud| out loud)*$")
# Medicine questions in Live (stricter than Assistive's list: "tablet" or "cream" there may be an iPad or food).
LIVE_MEDICINE = re.compile(r"\b(?:medicine|medicines|medication|meds|pills?|capsules?|syrup|dose|dosage|"
                           r"prescription|expiry|expiration|expired|paracetamol|napa|antibiotic|insulin|ointment|"
                           r"inhaler)\b")


# The fine-tune sometimes loops on a list ("Blue, white, red, black, yellow, ... blue, white" for the colours of a
# painting) or repeats one sentence. The answer is stopped once that starts and tidied before it is spoken.
_LOOP_SKIP = {"the", "a", "an", "and", "of", "is", "are", "in", "on", "to", "with", "it", "you", "your", "this",
              "that", "there", "its", "at", "for", "as", "be", "or"}


def answer_looping(text):
    words = re.findall(r"[a-z']+", text.lower())
    if len(words) < 14:
        return False
    tail = [w for w in words[-24:] if w not in _LOOP_SKIP]
    if tail and max(tail.count(w) for w in set(tail)) >= 4:
        return True
    last = re.split(r"[.!?]\s", text)[-1]
    return last.count(",") >= 9


def tidy_answer(text):
    """Repeated sentences dropped, a long list cut to its first six different items, a cut-off ending removed."""
    sentences = argus_language.split_sentences(text) if text else []
    seen, out = set(), []
    for sentence in sentences:
        key = normalize_command_text(sentence)
        if not key or key in seen:
            continue
        seen.add(key)
        if META_SENTENCE.match(sentence) and len(sentences) > 1:
            continue  # "The user asked for information about the movie." is not part of the answer
        parts = [p.strip() for p in sentence.rstrip(".!?").split(",")]
        if len(parts) >= 6:
            items = []
            for p in parts:
                if p and p.lower() not in (i.lower() for i in items):
                    items.append(p)
            items = items[:6]
            sentence = (", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else items[0]) + "."
        out.append(sentence)
    if len(out) > 1 and not re.search(r"[.!?।][\"')\]]*$", out[-1]):
        out = out[:-1]  # the last sentence was cut off when the loop was stopped
    tidy = " ".join(out).strip()
    if tidy and not re.search(r"[.!?।][\"')\]]*$", tidy):
        tidy += "."
    return tidy


GROUNDING_RULES_TWO = ("The two images attached to this message are the only visual evidence: an earlier one and "
                       "the current one. Do not rely on earlier messages. Answer using only what is actually "
                       "visible; if the view is unclear, say so plainly.")

HAZARD_PATTERN = re.compile(r"\b(danger|dangerous|hazard|caution|careful|watch out|warning|stairs ahead|"
                            r"step down|step up|obstacle|traffic|oncoming|approaching|coming toward|coming towards)\b", re.IGNORECASE)
# A guidance update that must be spoken at once, never held back as a repeat.
URGENT_PATTERN = re.compile(r"^\s*(stop|wait|careful)\b", re.IGNORECASE)
# The model sometimes keeps going and writes both sides of a conversation: cut at the first
# speaker label after the start of the reply.
DIALOGUE_CUT = re.compile(r"(?:^|\n|\s)(?:User|Human|Assistant|You|Me|ARGUS|A\.R\.G\.U\.S\.?)\s*:", re.IGNORECASE)
LEADING_LABEL = re.compile(r"^\s*(?:Assistant|ARGUS|A\.R\.G\.U\.S\.?)\s*:\s*", re.IGNORECASE)


def dialogue_cut(text):
    """Index where an invented dialogue starts in text, or None."""
    lead = LEADING_LABEL.match(text)
    start = lead.end() if lead else 0
    m = DIALOGUE_CUT.search(text, start)
    return m.start() if m else None
# A sentence is ready to speak once it ends in . ! ? (or the Bangla danda) followed by a space.
# Sentences shorter than 12 characters ("Hmm...") are merged with the next one.
SENTENCE_END = re.compile(r"(.{12,}?[.!?\u0964][\"')\]]*)(\s+)", re.S)


def decode_image(data_url):
    """Base64 JPEG/PNG (optionally a data: URL) -> BGR array, or None."""
    if not data_url:
        return None
    if "," in data_url[:100]:
        data_url = data_url.split(",", 1)[1]
    try:
        arr = np.frombuffer(base64.b64decode(data_url), np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def store_camera_frame(origin, frame):
    now = time.time()
    with camera_frames_lock:
        camera_frames[origin] = (frame, now)
        hist = camera_history.setdefault(origin, deque(maxlen=12))
        hist.append((frame, now))
        while hist and now - hist[0][1] > 4.0:
            hist.popleft()


def earlier_camera_frame(origin, gap_s):
    """The stored frame closest to gap_s seconds before the newest one, and its age difference."""
    with camera_frames_lock:
        hist = list(camera_history.get(origin, ()))
    if gap_s <= 0 or len(hist) < 2:
        return None, 0.0
    newest_t = hist[-1][1]
    older = [(f, newest_t - t) for f, t in hist[:-1] if newest_t - t >= 0.5]
    if not older:
        return None, 0.0
    frame, gap = min(older, key=lambda x: abs(x[1] - gap_s))
    return frame.copy(), gap


# When the picture that pick_frame chose arrived (per thread), for the guidance timing and staleness checks.
_picked = threading.local()


def picked_frame_time():
    return getattr(_picked, "ts", 0.0)


def latest_camera_frame(origin):
    """Freshest camera frame, preferring the requester's own camera. None if all are stale."""
    with camera_frames_lock:
        candidates = dict(camera_frames)
    now = time.time()
    order = [origin] + [o for o in candidates if o != origin]
    for o in order:
        if o in candidates:
            frame, ts = candidates[o]
            if now - ts <= FRAME_MAX_AGE_S:
                _picked.ts = ts
                return frame.copy(), o
    return None, None


def fresh_frame(source, max_age=None):
    """The newest frame from one source, or None if there is none or it is too old."""
    with camera_frames_lock:
        item = camera_frames.get(source)
    if item is None:
        return None
    frame, ts = item
    if max_age is not None and time.time() - ts > max_age:
        return None
    _picked.ts = ts
    return frame.copy()


def phone_screen_shared():
    return any((c.kind == "phone" and c.screen_sharing) or c.kind == "phone_screen"
               for c in list(ws_manager.clients.values()))


def camera_choice(req):
    """The camera this request should look at: "pc", "head", "phone", or None (older app: any fresh one)."""
    if req.origin == "phone":
        client = ws_manager.clients.get(req.requester)
        return (client.camera or None) if client else None
    return ws_manager.pc_camera


# The newest screen picture. DXCam hands out a picture only when the screen has changed since the last one it
# gave, and the dashboard's preview takes those too: a question about a still screen could wait for the next
# change. The preview's last picture is that same still screen.
_screen_latest = {"frame": None, "at": 0.0}


def screen_now(wait_s=0.5):
    box = {}

    def grab():
        try:
            box["frame"] = screen_camera.get_latest_frame()
        except Exception as exc:
            box["error"] = exc

    worker = threading.Thread(target=grab, name="screen-grab", daemon=True)
    worker.start()
    worker.join(wait_s)
    frame = box.get("frame")
    if frame is not None:
        _screen_latest.update(frame=frame, at=time.time())
        return frame.copy()
    if _screen_latest["frame"] is not None:
        return _screen_latest["frame"].copy()  # the screen hasn't changed since this picture
    worker.join(2.0)  # no picture yet at all: give the capture a moment
    frame = box.get("frame")
    return frame.copy() if frame is not None else None


def pick_frame(req):
    _picked.ts = time.time()  # the screen, or a photo sent with the question: taken now
    if req.image is not None:
        return req.image, "request"
    if req.mode == "screen":
        if req.origin == "phone":
            # The phone's Screen mode looks at the phone's own screen, never at a camera. While sharing is
            # on, an unchanged screen sends no new pictures, so the last one stays valid.
            return fresh_frame("phone_screen", None if phone_screen_shared() else FRAME_MAX_AGE_S), "phone_screen"
        return screen_now(), "screen"
    source = camera_choice(req)
    if source is None:
        return latest_camera_frame(req.origin)
    frame = fresh_frame(source, FRAME_MAX_AGE_S)
    if frame is None and source == "head" and head_camera.wanted and not head_camera.running:
        time.sleep(1.5)  # it was just switched on: give it a moment to open
        frame = fresh_frame(source, FRAME_MAX_AGE_S)
    return frame, source


# Average brightness (0-255) below which a picture is "too dark". Phone cameras brighten a dim room a lot,
# so only a nearly black picture counts (25 said "too dark" in an ordinary room with dim light).
DARK_LEVEL = env_float("ARGUS_DARK_LEVEL", 14.0)
# While guiding in the dark, "too dark" is said at once, then again after 30 s, then every 90 s: said every
# 20 s it drowned out the user (who was saying "torch on") and the phone ignored them while ARGUS talked.
DARK_REPEAT_S = (30.0, 90.0)
DARK_MESSAGE = "Too dark to see. Turn on the light, or say torch on."


def too_dark(frame):
    """True for a nearly black camera picture (lights off, the camera covered, a dark pocket)."""
    if DARK_LEVEL <= 0:
        return False
    try:
        gray = cv2.cvtColor(cv2.resize(frame, (64, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    except Exception:
        return False
    return float(gray.mean()) < DARK_LEVEL and float(np.percentile(gray, 90)) < DARK_LEVEL * 2.5


def no_frame_message(req, source):
    if source == "phone_screen":
        return "I can't see your phone's screen. Tap Share screen in the ARGUS app, then ask again."
    if source == "screen":
        return "I can't see the screen right now."
    if source == "head":
        return (head_camera.error or "I can't see the head-mount camera. Check that it is plugged into the PC.")
    if source == "phone" and req.origin == "pc":
        return "I can't see the phone's camera. Open the ARGUS app on the phone, or pick another camera."
    return "I can't see the camera right now. Turn the camera on and ask again."


class GiveWayCriteria(StoppingCriteria):
    """Stops a guidance look when a user's question is waiting."""
    def __init__(self, req):
        self.req = req

    def __call__(self, input_ids, scores, **kwargs):
        return bool(self.req.guide and question_waiting.is_set())


def gives_way(req):
    """A guidance look that should stop now: a user's question is waiting. (Then nothing is said for it.)"""
    if req.guide and question_waiting.is_set():
        print("[GUIDE] Look stopped: your question goes first.")
        return True
    return False


class CancelCriteria(StoppingCriteria):
    def __call__(self, input_ids, scores, **kwargs):
        return cancel_generation.is_set()


class DoneCriteria(StoppingCriteria):
    """Stops a guidance look as soon as its three parts are written (the small model sometimes adds more
    lines, which only cost time while the walker waits)."""

    def __init__(self, done):
        self.done = done

    def __call__(self, input_ids, scores, **kwargs):
        return self.done.is_set()


def guidance_complete(text):
    """True once Left, Ahead and Right each have a finished line."""
    lines = (text or "").split("\n")
    finished = "\n".join(lines[:-1])  # the last line may still be growing
    found = {k.upper() for k, v in GUIDE_FIELD.findall(finished) if v.strip()}
    found = {"AHEAD" if k in AHEAD_KEYS else k for k in found}
    # Right is the last part; extra lines ("Abrasions: None", "Trees: No trees visible.") only cost time
    done_lines = len([l for l in lines[:-1] if l.strip()])
    return "RIGHT" in found or (done_lines >= 3 and "AHEAD" in found) or done_lines >= 4


META_SENTENCE = re.compile(r"^\s*(?:the user|user)\s+(?:is|was|wants|asked|asks|would like|wishes|needs)\b[^.!?]*[.!?]\s*",
                           re.IGNORECASE)


def clean_reply(text):
    cut = dialogue_cut(text)
    if cut is not None:
        text = text[:cut]
    text = LEADING_LABEL.sub("", text)
    text = META_SENTENCE.sub("", text)  # the model describing the question instead of answering it
    return text.strip().strip('"').strip()


def send_reply(req, payload):
    ws_manager.reply_to(req.origin, req.requester, payload)


def answer_with_error(req, message):
    send_reply(req, {"event": "argus_reply", "id": req.id, "text": message, "mode": req.mode})
    latency.start(req)
    latency.done(req.id, "text")
    speak(message, req)


STALLED_ANSWER = "Sorry, I could not answer in time. Please ask me again."


def model_stalled(req, waited):
    """The model gave no word in time and was stopped: say so (a question) and let guidance go on."""
    used = ""
    try:
        free, total = torch.cuda.mem_get_info()
        used = f" Graphics memory: {(total - free) / 2 ** 30:.1f} of {total / 2 ** 30:.1f} GB in use."
    except Exception:
        pass
    log_event("ROUTER", f"The model gave no word in {waited:.0f} s and was stopped.{used} If this happens often, "
                        "close other programs that use the graphics card (OBS, games, video in a browser).")
    with guide_lock:
        if req.guide:
            guide["in_flight"] = False
        guide["last_done"] = time.time()
    if req.guide:
        return
    send_reply(req, {"event": "argus_reply", "id": req.id, "text": STALLED_ANSWER, "mode": req.mode})
    latency.done(req.id, "text")
    speak(STALLED_ANSWER, req)


def process_prompt(req: PromptRequest):
    if req.origin != "phone":
        pc_generating.set()
    try:
        _process_prompt(req)
    finally:
        pc_generating.clear()


def _process_prompt(req: PromptRequest):
    cancel_generation.clear()
    if not req.guide:
        question_waiting.clear()  # (this is the question)
    elif gives_way(req):
        return
    queue_ms = int((time.time() - req.t0) * 1000)
    asked_text = req.text  # as asked, before a Bangla question is put into English
    bangla = not req.guide and argus_language.has_bengali(req.text)
    bangla_far = argus_language.bangla_distance(req.text) if bangla else None
    bangla_target = argus_language.bangla_find(req.text) if bangla and req.mode == "assistive" else None
    fixed = (f"How far is the {bangla_far}?" if bangla_far
             else f"Where is the {bangla_target}?" if bangla_target
             else argus_language.bangla_intent(req.text) if bangla else None)
    if fixed:
        # "দরজা কোথায়?", "এটা কত টাকা?", "এটা পড়ো": everyday questions need no translation (work offline too)
        log_event("LANGUAGE", f"Question in English: {fixed}")
        req.text = fixed
    elif not req.guide and argus_language.has_bengali(req.text):
        # A question typed in Bangla: the model reads English, so translate it first.
        english = argus_language.to_english(req.text)
        if english:
            log_event("LANGUAGE", f"Question in English: {english}")
            req.text = english
        else:
            argus_language.translator.ensure_loading()
    _picked.ts = 0.0
    frame, source = pick_frame(req)
    req.frame_at = picked_frame_time() or time.time()
    if frame is None:
        msg = no_frame_message(req, source)
        if req.guide:
            guide_no_picture(req)
            return
        answer_with_error(req, msg)
        return
    if req.guide and guide.get("no_picture_since"):
        with guide_lock:
            guide["no_picture_since"], guide["no_picture_told"] = 0.0, False

    if source not in ("screen", "phone_screen") and too_dark(frame):
        # Blind users often have the lights off; the model would only guess in a black picture.
        if req.guide:
            with guide_lock:
                guide["in_flight"] = False
                guide["last_done"] = now = time.time()
                times = guide.get("dark_count", 0)
                gap = DARK_REPEAT_S[min(max(times - 1, 0), len(DARK_REPEAT_S) - 1)]
                say = times == 0 or now - guide.get("dark_said", 0.0) > gap
                if say:
                    guide["dark_said"] = now
                    guide["dark_count"] = times + 1
            if say:
                announce_guidance(req, DARK_MESSAGE, False, ASSIST_TTS_RATE)
            return
        log_event("ROUTER", f"Too dark to see (from {source}).")
        answer_with_error(req, DARK_MESSAGE)
        return
    if req.guide and guide.get("dark_count"):
        with guide_lock:
            guide["dark_count"] = 0  # light again: say it at once the next time it gets dark
    warned_note = ""
    if not req.guide and not req.find and req.mode == "assistive":
        memo = warned_picture(req.text)
        if memo is not None:
            frame, warned_note = memo
            log_event("ROUTER", f"Question about what ARGUS warned about: using that warning's picture. {warned_note}")

    # "How many fingers?": counted from the hand's joints (MediaPipe), not guessed by the model (a test held up
    # four fingers and heard "6, 7, 6"; ten fingers were "7").
    if req.mode in ("assistive", "live") and not req.guide and not req.find and source in CAMERA_SOURCES \
            and argus_hands.is_finger_question(asked_text, req.text):
        answer = argus_hands.finger_answer(frame)
        if answer:
            log_event("ROUTER", "Fingers counted from the hand's joints.")
            quick_reply(req, answer, "fingers")
            return
    # "How many people are in front of me?": the detector counts them at once (and, while guiding, says what
    # most of them are doing), instead of a model look of 3 to 5 seconds while the guidance goes on.
    if req.mode in ("assistive", "live") and not req.guide and not req.find and source in CAMERA_SOURCES \
            and is_people_count_question(req.text):
        answer = people_count_answer(frame)
        if answer:
            log_event("ROUTER", "People count from the detector.")
            quick_reply(req, answer, "count")
            return
    # "How far is the PC?": one look, the distance and the side
    distance_target = parse_distance_target(req.text) if req.mode in ("assistive", "live") and not req.guide \
        and not req.find else None
    if distance_target:
        distance_step(req, frame, distance_target)
        return
    # "Where is the door?" in Assistive mode: find it and keep guiding the user to it (find_step)
    find_target = req.find or (parse_find_target(req.text) if req.mode == "assistive" and not req.guide else None)
    if find_target:
        find_step(req, frame, find_target)
        return
    place = place_question(req.text) if req.mode in ("assistive", "live") and not req.guide else None
    if place:
        place_step(req, frame, *place, source=source)
        return

    assistive = req.mode == "assistive"
    task_kind = "guide" if req.guide else (assist_task(req.text) if assistive else None)
    if req.mode == "live" and not req.guide and LIVE_MEDICINE.search(normalize_command_text(req.text)):
        task_kind = "medicine"  # Live does the assistive jobs too: a medicine label is read exactly
    # Where the user is (argus_scene): indoors there is no road, car or crossing talk.
    place_kind, place_room = None, None
    if assistive and source in CAMERA_SOURCES and task_kind in ("nav", "crossing", "general"):
        # (walking guidance makes no place looks: it never says where the walker is unless asked, and
        # road talk there needs a vehicle seen by the detector)
        tracker = scene_for(source)
        if task_kind in ("nav", "crossing") and tracker.due(every=SCENE_QUESTION_AGE_S):
            scene_look(frame, source)
        place_kind, place_room = scene_kind(source, frame)
        if task_kind == "crossing" and place_kind == "indoor":
            log_event("ROUTER", f"Crossing question indoors ({place_room or 'room unknown'}): no road here.")
            quick_reply(req, f"{argus_scene.you_are(place_room, indoor_word=True)} There is no road here.", "place")
            return
    currency = not req.guide and req.mode != "screen" and is_currency_question(req.text)
    medicine = task_kind == "medicine"
    asked_to_read = not req.guide and detect_ocr_intent(req.text)
    # Medicine labels always use the full-resolution image: the print is small and must be exact.
    ocr = not req.guide and (req.ocr or currency or asked_to_read or medicine)
    why = ("OCR button" if req.ocr else "money question" if currency else "medicine label" if medicine
           else "asked to read" if asked_to_read else "")
    if currency:
        prompt_key = "currency"
    elif medicine and not assistive:
        prompt_key = "medicine"
    elif assistive:
        # Reading a label in Assistive mode keeps the blind-user rules; "read this" alone uses the OCR prompt.
        prompt_key = task_kind if (task_kind in ("guide", "medicine") or not ocr) else "ocr"
    else:
        prompt_key = "ocr" if ocr else ("live" if req.mode == "slt" else req.mode)
    # a question while guiding: the guidance look's picture size (a walk test's 1024 px question on an 8 GB
    # card next to the depth model and the detector filled the card and no word came for half a minute)
    asked_guiding = not req.guide and guide["on"]
    max_px = CURRENCY_PX if currency else OCR_MAX_PX if ocr else GUIDE_LOOK_PX if (req.guide or asked_guiding) else \
        SCREEN_IMAGE_PX if source in ("screen", "phone_screen") else MAX_IMAGE_PX
    system_prompt = SYSTEM_PROMPTS[prompt_key].replace("{today}", time.strftime("%d %B %Y"))
    road_filter = False
    stairs = None
    if req.guide:
        with guide_lock:
            guide["looks"] = guide.get("looks", 0) + 1
            ask_down = guide["looks"] % 2 == 0
        stairs = stairs_look(frame, down=ask_down)  # stairs in the middle of the picture? (a quick yes / no)
        if gives_way(req):
            return
        if stairs and time.time() - guide.get("stairs_way_at", 0.0) > 6.0:
            way = stairs_way(frame)
            with guide_lock:
                guide["stairs_way"], guide["stairs_way_at"] = way, time.time()
        if stairs:
            print(f"[STAIRS] Stairs ahead ({guide.get('stairs_way') or 'up or down not known'})")
            if say_stairs_now(req, stairs):
                with guide_lock:  # (a calm line would wait after the warning anyway: no main look now)
                    guide["in_flight"] = False
                    guide["last_done"] = time.time()
                return
        elif CROSSING_CHECK and obstacle_watcher.scene_hint() == "road":
            crossing = crossing_look(frame)
            if say_crossing_now(req, crossing):
                with guide_lock:
                    guide["in_flight"] = False
                    guide["last_done"] = time.time()
                return
        if gives_way(req):
            return
    if assistive and prompt_key in ("nav", "general", "crossing"):
        # The road rule only where there may be a road: indoors never, and when the place isn't known yet,
        # only for a question about roads or traffic.
        asks_road = bool(CROSSING_PATTERN.search(normalize_command_text(req.text)))
        if place_kind == "indoor" or (place_kind is None and not asks_road):
            system_prompt = system_prompt.replace(CROSSING_RULE, "")
        note = scene_note(place_kind, place_room)
        if note:
            system_prompt = system_prompt.replace(BLIND_USER, BLIND_USER + note, 1)
        road_filter = place_kind == "indoor"

    # Road crossing compares the newest frame with one from a moment ago to see what is approaching. Walking
    # guidance doesn't: the obstacle detector watches for approaching vehicles, and two small pictures made
    # the small model miss doors, windows and small things that one full-size picture shows (as in Live).
    prev_frame, gap = (None, 0.0)
    if prompt_key == "crossing" and source in ("pc", "phone", "head"):
        prev_frame, gap = earlier_camera_frame(source, MOTION_GAP_S)
    if prev_frame is not None:
        max_px = min(max_px, GUIDE_IMAGE_PX)
    system_prompt = system_prompt.replace("{gap}", f"{gap:.1f}")
    if prev_frame is None:
        system_prompt = system_prompt.replace(MOTION_RULE.replace("{gap}", f"{gap:.1f}"), "")

    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    pil_image.thumbnail((max_px, max_px), Image.LANCZOS)
    images = [pil_image]
    if prev_frame is not None:
        prev_image = Image.fromarray(cv2.cvtColor(prev_frame, cv2.COLOR_BGR2RGB))
        prev_image.thumbnail((max_px, max_px), Image.LANCZOS)
        images = [prev_image, pil_image]
    task = req.text or ("Read the text in front of me." if ocr else "What is in front of me?")
    if ocr and not currency and not medicine and BARE_READ.match(normalize_command_text(task)):
        task = "Read out the text in this picture, exactly as printed."  # "Can you read?" got "Yes, I can see the words."
    if warned_note:
        task = f"{task} ({warned_note})"
    if not req.guide:
        log_event("ROUTER", f"{req.mode}{f' ({prompt_key})' if assistive else ''} | "
                            f"{f'OCR ({why}) ' if ocr else ''}{pil_image.width}x{pil_image.height} from {source}")

    # Screen, Live and conversation: a fresh look at a new picture, the model's own knowledge allowed, and the
    # question ends with how to answer it (see ANSWER_STYLE). Walking, crossing, medicine, reading and money keep
    # their fixed prompts.
    styled = not req.guide and not ocr and prompt_key in STYLED_PROMPTS and len(images) == 1
    kind = answer_kind(task) if styled else None
    start = answer_start(task, kind) if styled else ""
    on_screen = source in ("screen", "phone_screen")
    if req.guide:
        prompt_text = f"{system_prompt}\n"
    elif styled:
        seen_now = SEEN_NOW_RULES["screen" if on_screen else "live"]
        rule = KNOWLEDGE_ONLY_RULE if kind == "knowledge" else KNOWLEDGE_RULE
        style = (SCREEN_ANSWER_STYLE.get(kind) if on_screen else None) or ANSWER_STYLE[kind]
        context = recent_context(req.origin) if wants_context(task) else ""
        # (asked as "The user asks: ...", the model began two answers with "The user asked for information")
        prompt_text = (f"{system_prompt}\n\n{seen_now} {rule}\n{context}"
                       f"Question: {task}\n{style} Answer only this question, speaking to the user as you.")
    else:
        grounding = GROUNDING_RULES if len(images) == 1 else GROUNDING_RULES_TWO
        prompt_text = (f"{system_prompt}\n\n{grounding}\n" +
                       (recent_context(req.origin) if prompt_key in CONTEXT_PROMPTS else "") +
                       f"Current user request: {task}\nRespond only to this request.")
    min_tokens = ANSWER_MIN_TOKENS.get(kind, 0) if styled else 0
    if styled and on_screen and kind in ("describe", "other"):
        min_tokens = max(min_tokens, SCREEN_MIN_TOKENS)
    if asked_guiding:
        min_tokens = min(min_tokens, 12)  # a short answer while walking
    messages = [{"role": "user", "content": [
        *({"type": "image", "image": im} for im in images),
        {"type": "text", "text": prompt_text},
    ]}]
    if not req.guide:  # automatic guidance updates are not questions, so they are not timed
        latency.start(req, ocr=int(ocr), image_px=max(pil_image.size), queue_ms=queue_ms)
        set_status("thinking")
    if not req.guide:
        send_reply(req, {"event": "argus_reply_start", "id": req.id, "mode": req.mode, "ocr": ocr,
                         "route": prompt_key})

    rate = GUIDE_TTS_RATE if req.guide else ASSIST_TTS_RATE if assistive else TTS_RATE
    with vlm_lock:
        if not req.guide and torch.cuda.is_available():
            torch.cuda.empty_cache()  # room for this question's picture (on Windows a full card gets very slow)
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + start
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt").to(vlm.device)
        streamer = TextIteratorStreamer(processor.tokenizer, skip_prompt=True, skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False)
        guide_done = threading.Event()
        loop_done = threading.Event()  # the answer started looping on a list or a sentence
        gen_kwargs = dict(**inputs, streamer=streamer, do_sample=False,
                          repetition_penalty=1.25 if req.guide else 1.15 if styled else 1.1,
                          **({"no_repeat_ngram_size": 3} if req.guide else {}),
                          **({"min_new_tokens": min_tokens} if min_tokens else {}),
                          max_new_tokens=(GUIDE_MAX_NEW_TOKENS if req.guide else
                                          CURRENCY_MAX_NEW_TOKENS if currency else
                                          OCR_MAX_NEW_TOKENS if ocr else
                                          GUIDING_ANSWER_MAX_NEW_TOKENS if asked_guiding else MAX_NEW_TOKENS),
                          stopping_criteria=StoppingCriteriaList([CancelCriteria(), DoneCriteria(guide_done),
                                                                  DoneCriteria(loop_done), GiveWayCriteria(req)]))
        t_model = time.time()
        gen_error = []

        def run_generate():
            try:
                with torch.inference_mode():
                    vlm.generate(**gen_kwargs)
            except Exception as exc:
                gen_error.append(exc)
                streamer.end()

        worker = threading.Thread(target=run_generate, daemon=True)
        worker.start()
        first_word = threading.Event()
        stalled = threading.Event()

        def no_word_yet():
            if not first_word.is_set() and worker.is_alive():
                stalled.set()
                cancel_generation.set()

        limit = GUIDE_FIRST_WORD_LIMIT_S if req.guide else FIRST_WORD_LIMIT_S
        watchdog = threading.Timer(limit, no_word_yet)
        watchdog.daemon = True
        if limit > 0:
            watchdog.start()

        full, pending, seq, n_chunks = start, start, 0, 0
        said_keys = set()  # sentences already spoken in this answer (a looping answer repeats them)
        if start and not req.guide:
            send_reply(req, {"event": "argus_reply_delta", "id": req.id, "text": start})
        for chunk in streamer:
            if n_chunks == 0:
                first_word.set()
                latency.mark(req.id, "first_token_ms")
                if start and chunk and not chunk[0].isspace() and chunk[0] not in ".,!?;:'":
                    chunk = " " + chunk
            n_chunks += 1
            full += chunk
            if not req.guide and not loop_done.is_set() and answer_looping(full):
                loop_done.set()
                print(f"[VLM] The answer started repeating itself; stopped: {full[-120:]!r}")
            if dialogue_cut(full) is not None:  # the model started writing a fake dialogue: stop there
                cancel_generation.set()
                pending += chunk
                break
            if not req.guide:
                send_reply(req, {"event": "argus_reply_delta", "id": req.id, "text": chunk})
            elif not guide_done.is_set() and guidance_complete(full):
                guide_done.set()  # all three parts are there: stop the look now
            pending += chunk
            # speak each finished sentence while the rest is still being generated
            while True:
                m = SENTENCE_END.match(pending)
                if not m or not req.stream_audio:
                    break
                sentence = clean_reply(m.group(1))
                pending = pending[m.end():]
                if sentence and road_filter and argus_scene.ROAD_TALK.search(sentence):
                    print(f"[SCENE] Indoors, not said: {sentence}")
                    continue
                key = normalize_command_text(sentence) if sentence else ""
                if key in said_keys:
                    continue  # said already in this answer
                if not req.guide and META_SENTENCE.match(sentence or ""):
                    print(f"[VLM] Not said (about the question, not an answer): {sentence}")
                    said_keys.add(key)
                    continue
                if loop_done.is_set() and not req.guide:
                    sentence = tidy_answer(sentence)  # a list cut to its first different items
                if sentence and not cancel_generation.is_set():
                    said_keys.add(key)
                    if seq == 0:
                        latency.mark(req.id, "first_sentence_ms")
                    speak(sentence, req, rate=rate, seq=seq)
                    seq += 1
        worker.join()
        watchdog.cancel()
        latency.mark(req.id, "generation_done_ms")
        latency.mark(req.id, "new_tokens", value=n_chunks)
        del inputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if gen_error:
        print("[VLM ERROR]", "".join(traceback.format_exception(gen_error[0])))
    if stalled.is_set():
        model_stalled(req, time.time() - t_model)
        return
    interrupted = cancel_generation.is_set() and dialogue_cut(full) is None
    if interrupted:
        latency.finish(req.id)
        return

    if gives_way(req):
        return
    if req.guide:
        print(f"[GUIDE TIMING] Look: picture {t_model - req.frame_at:.2f} s old at the start, model "
              f"{time.time() - t_model:.2f} s ({n_chunks} tokens{', stopped early' if guide_done.is_set() else ''})")
        finish_guide_update(req, full, rate, frame, stairs=stairs, stairs_counted=stairs is not None)
        return
    answer = clean_reply(full)
    tail = clean_reply(pending)
    if styled or loop_done.is_set():
        answer = tidy_answer(answer)
        tail = " ".join(t for t in argus_language.split_sentences(tidy_answer(tail)) if
                        normalize_command_text(t) not in said_keys) if tail else ""
    if road_filter:
        answer, dropped = argus_scene.drop_road_talk(answer, argus_language.split_sentences)
        tail, _ = argus_scene.drop_road_talk(tail, argus_language.split_sentences)
        if dropped:
            print(f"[SCENE] Indoors: left out {dropped}")
        if not answer and dropped:
            answer = f"{argus_scene.you_are(place_room, indoor_word=True)} No road or cars here."
    if is_bare_warning(answer):
        answer = ""  # a bare "stop" with no reason helps no one; ask again instead
        tail = ""
    if not answer:
        print(f"[VLM] Empty answer after cleanup. Raw model output: {full!r}")
    answer = answer or "Sorry, I didn't get a clear answer. Please ask me again."
    if tail:
        if seq == 0:
            latency.mark(req.id, "first_sentence_ms")
        speak(tail, req, rate=rate, seq=seq)
    elif seq == 0:
        speak(answer, req, rate=rate, seq=0)

    if req.mode == "assistive" and HAZARD_PATTERN.search(answer):
        play_hazard_alert()

    send_reply(req, {"event": "argus_reply", "id": req.id, "text": answer, "mode": req.mode, "ocr": ocr,
                     "route": prompt_key})
    remember(req.origin, "user", req.text)
    remember(req.origin, "argus", answer)
    last_said[req.origin] = (answer, "en")
    with guide_lock:
        guide["last_done"] = time.time()  # guidance resumes a moment after this answer
    log_event("Qwen2-VL", f"{'Phone reply' if req.origin == 'phone' else 'Reply'}: {answer}")
    latency.done(req.id, "text")


# ==========================================
# 7b. WALKING GUIDANCE ("guide me")
# ==========================================
# While guidance is on, ARGUS looks at the camera every few seconds in Assistive mode and says what
# matters for the next steps. It pauses while you ask a question or ARGUS is talking, says nothing
# when the path stays clear, and ends with "stop guiding", "okay stop", "goodbye" or the Guide button.


def _guide_status(on, origin, requester, target=""):
    payload = {"event": "guide_status", "on": on, "target": target}
    if origin == "phone" and requester is not None:
        ws_manager.send_to_sync(requester, payload)
    ws_manager.broadcast_sync(payload, dashboards_only=True)


def set_pc_mode(mode, voice=False, language=None):
    """Switch the dashboards and the PC mic to a mode (voice command, or "guide me" in another mode)."""
    if ws_manager.pc_mode == mode and not language:
        return
    ws_manager.pc_mode = mode
    for other in list(ws_manager.clients.values()):
        if other.kind == "dashboard":
            other.mode = mode
            if mode != "slt":
                stop_slt(other)
    # The dashboard follows and, for Sign mode, starts its sign session with the chosen language.
    ws_manager.broadcast_sync({"event": "mode_changed", "mode": mode, "voice": voice, "language": language},
                              dashboards_only=True)
    update_cameras()


def start_guide(origin="pc", requester=None, announce=True):
    global assistant_state
    if origin == "pc":
        set_pc_mode("assistive")
        # guiding from the PC (also from the dashboard's button): questions need no "Hey Argus" first
        assistant_state = "active"
    with guide_lock:
        guide.update(on=True, origin=origin, requester=requester, last_done=0.0, last_text="",
                     clear_said=0.0, in_flight=False, target="", resume_guide=False, dark_count=0, hold_until=0.0,
                     no_picture_since=0.0, no_picture_told=False, stairs_hist=deque(maxlen=4), clear_told=False,
                     crossing_hist=deque(maxlen=4), crossing_seen_at=0.0,
                     stairs_seen_at=0.0, stairs_pending=False, stairs_way=None, stairs_way_at=0.0)
    guide_timings.clear()
    obstacle_watcher.start()
    warm_guide_voice(origin, requester)
    log_event("GUIDE", "Walking guidance on.")
    _guide_status(True, origin, requester)
    if announce:
        speak(guide_intro(origin, requester), origin=origin, requester=requester, rate=ASSIST_TTS_RATE)


GUIDE_INTRO_AGAIN_S = 1800.0  # the whole how-to again after half an hour
_pc_guide_intro_at = [0.0]


def guide_intro(origin, requester):
    """The whole how-to the first time; after that just "Guiding you.", so the first guidance comes sooner
    (calm guidance waits until ARGUS has stopped talking, and the whole Bangla how-to takes about 7 s)."""
    now = time.time()
    client = ws_manager.clients.get(requester) if origin == "phone" else None
    last = client.guide_intro_at if client is not None else _pc_guide_intro_at[0]
    if last and now - last < GUIDE_INTRO_AGAIN_S:
        return "Guiding you."
    if client is not None:
        client.guide_intro_at = now
    elif origin != "phone":
        _pc_guide_intro_at[0] = now
    return "Guiding you. Hold the camera at chest height, pointing ahead. Say stop guiding when you arrive."


GUIDE_NO_PICTURE_STOP_S = env_float("ARGUS_GUIDE_NO_PICTURE_STOP", 12.0)


def guide_no_picture(req):
    """A guidance look found no new camera picture: the phone's Wi-Fi or mobile data stalled for a moment, or
    it is switching cameras. Look again in a second; after a few seconds say so once, and stop guiding only
    when no picture has come for GUIDE_NO_PICTURE_STOP_S (it stopped at the first gap of 3 s before)."""
    now = time.time()
    with guide_lock:
        since = guide.get("no_picture_since") or now
        tell = not guide.get("no_picture_told") and now - since >= 3.0
        guide.update(no_picture_since=since, in_flight=False, last_done=now,
                     no_picture_told=guide.get("no_picture_told") or tell)
    if now - since >= GUIDE_NO_PICTURE_STOP_S:
        stop_guide("I can't see the camera, so I stopped guiding. Turn the camera on and say guide me.")
    elif tell:
        print("[GUIDE] No new camera picture for a few seconds: still trying.")
        speak("I can't see the camera right now.", origin=req.origin, requester=req.requester,
              rate=ASSIST_TTS_RATE)  # (not a guidance line: no picture time to count)


def stop_guide(message=None):
    with guide_lock:
        if not guide["on"]:
            return
        origin, requester = guide["origin"], guide["requester"]
        guide.update(on=False, requester=None, in_flight=False, target="", resume_guide=False)
    obstacle_watcher.stop()
    log_event("GUIDE", "Walking guidance off.")
    _guide_status(False, origin, requester)
    if message:
        speak(message, origin=origin, requester=requester, rate=ASSIST_TTS_RATE)


GUIDE_FIELD = re.compile(r"^\s*[-*]?\s*(LEFT|AHEAD|MIDDLE|CENTER|CENTRE|FRONT|AISLE|AVENUE|ATRIUMS?|PATH|RIGHT)\s*"
                         r"(?:SIDE)?\s*[:=-]\s*(.*)$", re.IGNORECASE | re.MULTILINE)
# The fine-tuned model often writes "Aisle:", "Avenue:" or "Atrium:" for the middle part (walk-test logs)
AHEAD_KEYS = ("MIDDLE", "CENTER", "CENTRE", "FRONT", "AISLE", "AVENUE", "ATRIUM", "ATRIUMS", "PATH")
# Things worth warning a blind walker about. People are left out on purpose: they see the user and make way.
HAZARD_WORDS = re.compile(
    r"\b(cars?|bus(?:es)?|trucks?|lorry|lorries|vans?|rickshaws?|cngs?|auto rickshaws?|motorbikes?|motorcycles?|"
    r"bikes?|bicycles?|scooters?|vehicles?|jeeps?|dogs?|cats?|cows?|goats?|animals?|horses?|tables?|chairs?|"
    r"benches?|stools?|shel(?:f|ves)|poles?|posts?|pillars?|columns?|trees?|tree trunk|walls?|stairs?|staircase|"
    r"steps?|kerb|curb|holes?|drains?|pothole|barriers?|fences?|bollards?|boxes?|bins?|dustbins?|"
    r"railings?|construction|ladder|bags?|beds?|sofas?|couch(?:es)?)\b", re.IGNORECASE)
VEHICLE_WORDS = re.compile(r"\b(cars?|bus(?:es)?|trucks?|lorry|vans?|rickshaws?|cngs?|motorbikes?|motorcycles?|"
                           r"bikes?|bicycles?|scooters?|vehicles?|jeeps?)\b", re.IGNORECASE)
NEGATION = re.compile(r"\b(no|not|without|nothing|none|free of)\b[^,.;]*$", re.IGNORECASE)
EMPTY_PART = re.compile(r"^\s*(nothing|none|empty|clear|open|no ?thing|n/?a|-)?\s*\.?\s*$|"
                        r"\b(nothing|empty|clear|open space|free)\b", re.IGNORECASE)


# Where a description of a thing turns into details nobody walking needs ("the door has scratches",
# "the wall appears to be white with some black paint", "chair with striped cover"): cut there.
_DETAIL_CUT = re.compile(r"\s+(?:featuring|such as|including|which|that|with|wearing|has|have|having|appears?|"
                         r"seems?|looks?|is|are|was|were|covered|made of|in front of|next to|behind|on top of)\b.*$",
                         re.IGNORECASE)
# Parts not worth saying while walking: the floor and ceiling, and the walker's own legs or feet.
BORING_PART = re.compile(r"^(?:the |a |my |your |some )?(?:(?:tiled|wooden|wood|concrete|marble|white|grey|gray|dark)\s+)?"
                         r"(?:floor|flooring|ground|tiles?|ceiling|legs?|feet|foot|hands?|person's legs|shoes|sandals)$",
                         re.IGNORECASE)
NOTHING_PART = re.compile(r"^(?:there(?:'s| is| are) )?(?:no ?one|nothing|no\b|none|empty|n/?a\b)", re.IGNORECASE)
GUIDE_PART_WORDS = 5
_DOOR = re.compile(r"\b(?:doors?|doorway|gate)\b", re.IGNORECASE)
_DOOR_CLOSED = re.compile(r"\b(?:closed|shut|locked)\b", re.IGNORECASE)
_DOOR_OPEN = re.compile(r"\b(?:open|opened|ajar)\b", re.IGNORECASE)
# A closed door in the way, or its handle (then the door is within reach): the walker must stop and open it.
CLOSED_DOOR = re.compile(r"\bclosed (?:door|gate)\b|\bdoor ?(?:handle|knob|lock)s?\b|\bdoorknobs?\b", re.IGNORECASE)


def _tidy(part):
    """The thing a part names, in a few words ("the door has scratches" -> "the door"), "nothing" for an
    empty part, and "" for the model's loops ("no, toot hail, clear, no, ...") or numbers."""
    part = re.split(r"[.\n]", (part or "").strip())[0].strip(" ,;:-")
    words = part.split()
    counts = {}
    for w in words[:12]:
        counts[w.lower().strip(",;")] = counts.get(w.lower().strip(",;"), 0) + 1
    if words and max(counts.values()) >= 3:  # repeating itself: garbage
        return ""
    if re.fullmatch(r"[\d\s.,;:-]*", part):
        return ""  # "Left: 0": not a description
    if NOTHING_PART.match(part):
        return "nothing"
    if _DOOR.search(part) and not re.search(r"\b(?:handle|knob|lock)\b", part, re.IGNORECASE):
        # keep whether a door is open or closed ("the door that has been closed tightly shut")
        word = "gate" if re.search(r"\bgate\b", part, re.IGNORECASE) else "door"
        if _DOOR_CLOSED.search(part):
            return f"a closed {word}"
        if _DOOR_OPEN.search(part):
            return f"an open {word}"
    part = re.split(r"[,;]", part)[0].strip()
    part = re.sub(r"^there(?:'s| is| are)\s+", "", part, flags=re.IGNORECASE)
    if EMPTY_PART.search(part) and not HAZARD_WORDS.search(part):
        return "clear"  # "the way is clear", "a clear path"
    part = _DETAIL_CUT.sub("", part).strip()
    # "Box Opened" -> "box opened"; names in capitals (TV, AC) stay as they are
    return " ".join(w if len(w) > 1 and w.isupper() else w.lower() for w in part.split()[:GUIDE_PART_WORDS])


def hazards_in(part):
    """Hazard words in a part, skipping negated ones ("no cars", "without any poles")."""
    found = []
    for m in HAZARD_WORDS.finditer(part or ""):
        if NEGATION.search(part[:m.start()]):
            continue
        found.append(m.group(1).lower())
    return found


def _a(thing):
    if re.search(r"s$", thing) and not thing.endswith(("bus", "ss")):
        return thing
    return ("an " if thing[:1] in "aeiou" else "a ") + thing


# The model names the middle part many ways ("Ave:", "Avenue:", "Alden:", "Away:", "Amenities:", "Straight
# Ahead:", "Road:" in one street walk), and sometimes writes all three on one line ("Left: no sign Ahead:
# sidewalk Right: trees"). Whatever its name, the part that is not left or right is ahead.
_INLINE_PART = re.compile(r"\s(?=(?:left|right|ahead|middle|center|centre|front)\s*(?:side)?\s*:)", re.IGNORECASE)
_PART = re.compile(r"^\s*[-*]?\s*([A-Za-z][A-Za-z .']{0,24}?)\s*[:=]\s*(.*)$")
_NOT_AHEAD = re.compile(r"^(?:behind|back|rear|note|answer|summary|caution)$", re.IGNORECASE)


def parse_guidance(raw):
    fields = {}
    for line in (raw or "").splitlines():
        for seg in _INLINE_PART.split(line):
            m = _PART.match(seg)
            if not m:
                continue
            label = re.sub(r"[^a-z ]", "", m.group(1).lower()).strip()
            label = re.sub(r"\s*side$", "", label)
            if label == "left" or label == "right":
                key = label.upper()
            elif label.upper() in AHEAD_KEYS or "ahead" in label or not _NOT_AHEAD.match(label):
                key = "AHEAD"
            else:
                continue
            value = _tidy(m.group(2))
            if key not in fields or (not fields[key] and value):  # ("Awnings:" empty, then "Middle: ...")
                fields[key] = value
    return fields if fields.get("AHEAD") or fields.get("LEFT") or fields.get("RIGHT") else None


# Short on purpose: a blind tester asked for "thamo, shamne deyal" / "dane agao" / "poth clear, shoja hato"
# style guidance. A long sentence is still playing when the walker has already moved on.
GUIDE_CLEAR = "Path clear, walk straight."
# Indoors these are the model's mistakes (a parked bicycle or motorbike in a ground-floor hall is real, so
# those stay obstacles).
ROAD_PART = re.compile(r"\b(?:roads?|streets?|traffic|lanes?|crossings?|zebra|footpaths?|sidewalks?|highways?|"
                       r"cars?|bus(?:es)?|trucks?|lorry|lorries|vans?|rickshaws?|cngs?|jeeps?|vehicles?)\b",
                       re.IGNORECASE)
VEHICLE_MOVING = re.compile(r"\b(moving|coming|driving|approach)", re.IGNORECASE)


def drop_road(part, keep_coming=False):
    """A part of the model's answer without its roads and vehicles (no vehicle seen lately: the walk test
    heard "now by a road" and "side street ahead" on a campus). With `keep_coming` (no detector to check),
    a vehicle the model says is coming toward the walker stays: a missed car is worse than a false one."""
    if not part or not ROAD_PART.search(part):
        return part
    if keep_coming and VEHICLE_WORDS.search(part) and VEHICLE_MOVING.search(part):
        return part
    return ""


def compose_guidance(fields, confirm=None, side_of=None, road_ok=True, path=None):
    """Turn the model's left / ahead / right into what to say. Returns (text, urgent).

    The server, not the model, decides when to warn: only for hazard words straight ahead, never people,
    and every warning says what it is and which way to go: "Stop! Wall ahead. Go right." A door is not a
    hazard (it is where people walk through), but a closed one ahead is. `confirm(word)` is the obstacle
    detector's check: False means it sees no such thing in the path, so the model imagined it.
    `side_of(thing)` checks which half of the picture shows a thing ("left", "right", "both" or None): the
    small model mixes up left and right (a home test heard "handle on your left" for a handle on the right),
    so a side is only said when that check agrees. Without `road_ok` (no vehicle seen lately) the model's
    roads, streets and vehicles are its mistakes and are left out. This is the guidance without the depth
    model; with it, close things are warned about by the obstacle watcher and this only adds the calm line
    (compose_calm). Stairs are never warned about here (the stairs check does that, without a side)."""
    left, ahead, right = (fields.get(k, "") for k in ("LEFT", "AHEAD", "RIGHT"))
    if not road_ok:
        keep = obstacle_watcher.model is None
        left, ahead, right = (drop_road(p, keep) for p in (left, ahead, right))
    h_left, h_ahead, h_right = hazards_in(left), hazards_in(ahead), hazards_in(right)
    h_ahead = [h for h in h_ahead if not STAIRS_WORDS.fullmatch(h)]
    if confirm is not None:
        unconfirmed = [h for h in h_ahead if confirm(h) is False]
        if unconfirmed:
            print(f"[GUIDE] The detector doesn't see {', '.join(unconfirmed)} ahead: no warning for it.")
        h_ahead = [h for h in h_ahead if h not in unconfirmed]
    road_left = bool(re.search(r"\b(road|street|traffic|lane)\b", left, re.IGNORECASE))
    road_right = bool(re.search(r"\b(road|street|traffic|lane)\b", right, re.IGNORECASE))

    if not h_ahead and CLOSED_DOOR.search(ahead or ""):
        word = "gate" if re.search(r"\bgate\b", ahead, re.IGNORECASE) else "door"
        if side_of is not None:
            seen = side_of("door handle or door knob")
            reach = f"Handle on your {seen}." if seen in ("left", "right") else "Reach for the handle."
        elif re.search(r"\b(?:handle|knob)", left or "", re.IGNORECASE):
            reach = "Handle on your left."
        elif re.search(r"\b(?:handle|knob)", right or "", re.IGNORECASE):
            reach = "Handle on your right."
        else:
            reach = "Reach for the handle."
        return f"Stop! Closed {word} ahead. {reach}", True

    if h_ahead:
        thing = h_ahead[0]
        if VEHICLE_WORDS.search(thing) and VEHICLE_MOVING.search(ahead):
            return argus_obstacles.coming(thing), True
        left_ok = not h_left and not road_left
        right_ok = not h_right and not road_right
        if left_ok and (not right_ok or EMPTY_PART.search(left)):
            how = argus_obstacles.GO_LEFT
        elif right_ok:
            how = argus_obstacles.GO_RIGHT
        else:
            how = argus_obstacles.STAND_STILL
        return argus_obstacles.warning("Stop!", thing, how), True

    # Calm: what is ahead (or that the way is clear), and a door at the side. One short line.
    return compose_calm({"LEFT": left, "AHEAD": ahead, "RIGHT": right}, path, road_ok, side_of), False


def is_bare_warning(text):
    """True for replies that are only 'Stop.' / 'Stop stop stop' / 'Wait.' with no reason.
    Short real answers like '10 Taka.' must pass, so only stop-like words count as empty."""
    words = [w for w in normalize_command_text(text).split()
             if w not in {"stop", "wait", "please", "now", "careful", "danger"}]
    return len(words) == 0


def listener_talking(origin, requester=None):
    """True while ARGUS's voice is still playing for that listener (the phone says so with audio_state)."""
    if origin == "phone":
        client = ws_manager.clients.get(requester)
        return bool(client and client.speaking and time.time() - client.speaking_at < 30)
    return tts_playing.is_set()


GUIDE_WARN_GAP_S = env_float("ARGUS_GUIDE_WARN_GAP", 5.0)  # warnings at least this far apart
# The user started talking (the phone heard words that are not ARGUS's own voice) or asked something:
# calm guidance and finding updates keep quiet this long, so the question is heard and answered first.
# Warnings ("Stop! Wall ahead.") still come.
USER_HOLD_S = env_float("ARGUS_USER_HOLD", 6.0)
# After ARGUS answers a question while guiding, calm lines wait this long (warnings still come): the walker
# often asks a follow-up ("are they coming toward me?") and the next guidance line talked over it.
CONVO_HOLD_S = env_float("ARGUS_CONVO_HOLD", 4.0)


def hold_guide(seconds=USER_HOLD_S):
    with guide_lock:
        guide["hold_until"] = max(guide.get("hold_until", 0.0), time.time() + seconds)


def guide_held(now=None):
    return (now or time.time()) < guide.get("hold_until", 0.0)
# A calm description that took longer than this to make is about a place the walker has already left.
# (Measured from when the camera picture arrived, so a slow look counts too.)
GUIDE_STALE_S = env_float("ARGUS_GUIDE_STALE", 3.0)
SPEECH_START_S = 3.0  # a guidance sentence takes up to this long to be made into speech and start playing


def guide_speech_slot(priority, now, text, calm_after_warning=8.0, follow=False):
    """One guidance sentence at a time, so they don't cut each other off. Call with guide_lock held.
    priority: 4 stairs, 3 "Stop." (about one step) or a vehicle coming, 2 other warnings, 1 calm descriptions,
    finding updates and "Way clear now.". A sentence may cut off one of lower priority, never one of the same or higher;
    warnings come at least GUIDE_WARN_GAP_S apart (unless more urgent), and calm talk waits a while after
    a warning. Returns True (and books the slot) when it may be said now."""
    talking = listener_talking(guide["origin"], guide["requester"])
    busy = now < guide.get("said_until", 0.0) and (talking or now - guide.get("said_at", 0.0) < SPEECH_START_S)
    if busy and priority <= guide.get("said_pri", 0):
        return False
    since_warning = now - guide.get("warn_at", 0.0)
    if follow:
        pass  # "Go left." after "Stop! Person ahead.": part of that warning, not a new one
    elif priority >= 2:
        if since_warning < GUIDE_WARN_GAP_S and priority <= guide.get("warn_pri", 0):
            return False
    elif since_warning < calm_after_warning:
        return False
    # Bangla speech runs at about 14 letters a second; allow for making the sound too
    guide["said_at"], guide["said_pri"] = now, priority
    guide["said_until"] = now + SPEECH_START_S + 0.075 * len(text)
    if priority >= 2:
        guide["warn_at"], guide["warn_pri"] = now, priority
    return True


SIDE_CLAIM = re.compile(r"\bOn your (?:left|right),|\bHandle on your\b")


def guide_may_speak(req, urgent):
    """Could a guidance line be said now? (Checked before the slower side check.)"""
    now = time.time()
    with guide_lock:
        if not guide["on"] or guide["target"]:
            return False
        if urgent:
            return True
        return not (listener_talking(req.origin, req.requester) or guide_held(now)
                    or now - guide["clear_said"] < GUIDE_CALM_GAP_S)


# Calm guidance names only things worth knowing while walking, from a fixed list (each with its Bangla, made
# into sound once and kept, so it plays at once in the same voice). The walk-test video heard "Ahead,
# signage: yes.", "Ahead, shawarmas.", "Ahead, NSU podium." and a Bangla "poster board" said as "borg".
# Roads and vehicles only when the detector has seen a vehicle lately: on a campus the model said "Now by a
# road." and "Ahead, sidestreet." with no road anywhere.
CALM_THINGS = [
    (r"escalators?", "escalator", False), (r"lifts?|elevators?", "lift", False),
    (r"(?:door ?)?(?:handles?|knobs?)", "door handle", False),
    (r"glass doors?", "glass door", False),
    (r"closed (?:door|gate)s?|(?:door|gate)s? (?:that is |is )?closed", "closed door", False),
    (r"open (?:door|gate)s?|doorways?|door ways?|entrances?|exits?|openings?", "open door", False),
    (r"doors?", "door", False), (r"gates?", "gate", False), (r"ramps?", "ramp", False),
    (r"zebra(?: crossings?)?|cross ?walks?|pedestrian crossings?", "zebra crossing", True),
    (r"traffic lights?|traffic signals?|signal lights?", "traffic light", True),
    (r"street ?lights?|lamp ?posts?|light ?poles?|lamp ?poles?", "street light", False),
    (r"construction|road ?works?|roadwork|(?:traffic )?cones?", "construction", False),
    (r"pillars?|columns?", "pillar", False), (r"poles?|posts?|bollards?", "pole", False),
    (r"walls?", "wall", False),
    # at home
    (r"beds?", "bed", False), (r"sofas?|couch(?:es)?", "sofa", False), (r"sinks?|basins?|wash ?basins?", "sink", False),
    (r"toilets?|commodes?", "toilet", False), (r"fridges?|refrigerators?", "fridge", False),
    (r"cupboards?|wardrobes?|almirahs?|cabinets?|dressers?|shelf|shelves|bookshelf|bookshelves", "cupboard", False),
    (r"windows?", "window", False), (r"tvs?|televisions?", "TV", False), (r"curtains?", "curtain", False),
    (r"kitchen counters?|worktops?", "counter", False),
    # outside
    (r"stalls?|shops?|stores?|kiosks?|counters?|booths?|food carts?|carts?|vendors?|restaurants?|cafes?|"
     r"canteens?|shawarmas?", "shop", False),
    (r"tables?|desks?", "table", False), (r"benches?", "bench", False),
    (r"chairs?|stools?|seats?", "chairs", False),
    (r"railings?|handrails?|fences?|barriers?|barricades?", "railing", False),
    (r"trees?|plants?|bush(?:es)?|flower ?pots?|plant ?pots?", "plants", False),
    (r"dustbins?|bins?|trash cans?|garbage", "dustbin", False), (r"water|puddles?|wet floor", "water", False),
    (r"bus(?:es)?", "bus", True), (r"trucks?|lorry|lorries", "truck", True),
    (r"cars?|vehicles?|jeeps?|vans?", "car", True), (r"rickshaws?|cngs?", "rickshaw", True),
    (r"(?:e-?|electric |kick |rental )?scooters?", "scooter", False),
    (r"motorbikes?|motorcycles?|bicycles?|bikes?", "motorbike", True),
    (r"roads?|streets?|traffic|crossings?|lanes?|highways?", "road", True),
]
_CALM_RX = [(re.compile(rf"\b(?:{rx})\b", re.IGNORECASE), word, road) for rx, word, road in CALM_THINGS]
STAIRS_WORDS = re.compile(r"\b(?:stairs?|staircases?|stairways?|steps?)\b", re.IGNORECASE)
# Signs ("road sign", "no parking sign", "stop sign") are not things in the way: "Ahead, road." was heard for one
SIGN_PART = re.compile(r"\b(?:signs?|signage|signboards?|billboards?)\b", re.IGNORECASE)
PEOPLE_LINE = "People ahead."
PEOPLE_LINES_EN = [argus_obstacles.people_line({"count": n, "motion": m})
                   for n in range(1, 6) for m in (None, "away", "toward", "still")]


def is_people_line(text):
    first = (text or "").split(". ")[0].rstrip(".") + "."
    return first == PEOPLE_LINE or first in PEOPLE_LINES_EN
SIDE_LANDMARKS = ("door handle", "door", "open door", "closed door", "glass door", "lift", "escalator")  # said on the sides too


def calm_thing(part, road_ok):
    """The thing a part of the model's answer names, from the fixed list ("a glass door with posters" ->
    "glass door"), "people" for people, or None. Stairs are told by the stairs check, not here."""
    if not part or STAIRS_WORDS.search(part) or SIGN_PART.search(part):
        return None
    if argus_obstacles.PERSON_WORDS.search(part):
        return "people"
    for rx, word, road in _CALM_RX:
        if rx.search(part):
            return word if road_ok or not road else None
    return None


def compose_calm(fields, path=None, road_ok=False, side_of=None, signal=False):
    """One short calm line from the model's left / ahead / right and what the detector and the depth model
    see (`path`: "people", "blocked", "clear" or None, from obstacle_watcher.path_state). Never "Path clear"
    with people or something in the way ahead (the walk test heard it in a crowd and in front of a pole)."""
    ahead = fields.get("AHEAD", "")
    thing = calm_thing(ahead, road_ok)
    if signal and thing in (None, "road"):
        thing = "traffic light"  # the detector sees one (the model rarely names it)
    if path == "people" or thing == "people":
        # how many, and what they are doing ("Two people ahead, walking away."), from the detector
        scene = [argus_obstacles.people_line(obstacle_watcher.people_summary()) or PEOPLE_LINE]
    elif thing:
        scene = [f"Ahead, {thing}."]
    elif path == "clear" or (path is None and (not ahead or EMPTY_PART.search(ahead) or BORING_PART.match(ahead))):
        scene = [GUIDE_CLEAR]
    else:
        scene = []  # something is there and it is nothing worth naming: no "path clear"
    for side, part in (("left", fields.get("LEFT", "")), ("right", fields.get("RIGHT", ""))):
        word = calm_thing(part, road_ok)
        if word not in SIDE_LANDMARKS:
            continue
        if side_of is not None and "door" in word:
            # the small model mixes up left and right: check that half of the picture
            seen = side_of("door handle or door knob" if word == "door handle" else "door")
            if seen not in ("left", "right"):
                continue  # on both halves (it is ahead) or on neither: no side to tell
            side = seen
        scene.append(f"On your {side}, {word}.")
        break
    if road_ok:
        for side, part in (("left", fields.get("LEFT", "")), ("right", fields.get("RIGHT", ""))):
            if re.search(r"\b(?:road|street|traffic|lane)s?\b", part or "", re.IGNORECASE):
                scene.append(f"Road on your {side}, keep {'right' if side == 'left' else 'left'}.")
                break
    return " ".join(scene)


# Stairs: a short yes / no look at the middle of the picture every guidance look (the main look named stairs
# on the wrong side, or not at all, while the walker climbed them), then "up or down?". Said as a warning
# without a side: the walker decides whether to take them. Said once per staircase.
STAIRS_QUESTION = "Are there stairs or steps in this photo? Answer only yes or no."
# Every other look asks about stairs going down: seen from the top they look like a floor with lines, and a
# walk test went down a staircase with no warning. Either question's yes counts.
STAIRS_DOWN_QUESTION = "Are there stairs going down in front of me in this photo? Answer only yes or no."
# Up or down: two separate questions, and only one of them may say yes (a walk test heard "going down" while
# climbing up). When both say yes, or neither, the warning says just "Careful! Stairs ahead."
STAIRS_UP_Q = "Do these stairs go up from here, so I would climb them? Answer only yes or no."
STAIRS_DOWN_Q = "Do these stairs go down from here, so I would walk down them? Answer only yes or no."
STAIRS_PRIORITY = 4  # above "Stop! Person ahead." (3): people warnings every few seconds kept the stairs unsaid
STAIRS_NEW_S = 10.0  # stairs not seen for this long: the next ones are a new staircase, said again


def stairs_look(frame, down=False):
    """"yes" when the middle of the picture shows stairs or steps (`down`: stairs going down), else None (and
    None when it fails)."""
    if frame is None:
        return None
    h, w = frame.shape[:2]
    crop = frame[int(h * 0.25):, int(w * 0.15):int(w * 0.85)]
    question = STAIRS_DOWN_QUESTION if down else STAIRS_QUESTION
    try:
        return "yes" if _says_yes(short_look(crop, question, max_new_tokens=3, max_px=STAIRS_LOOK_PX)) else None
    except Exception as exc:
        print(f"[STAIRS] Check failed ({type(exc).__name__}: {exc})")
        return None


def stairs_way(frame):
    """"up", "down" or None for stairs the stairs check found."""
    h, w = frame.shape[:2]
    crop = frame[int(h * 0.15):, int(w * 0.1):int(w * 0.9)]
    try:
        up = _says_yes(short_look(crop, STAIRS_UP_Q, max_new_tokens=3, max_px=STAIRS_LOOK_PX))
        down = _says_yes(short_look(crop, STAIRS_DOWN_Q, max_new_tokens=3, max_px=STAIRS_LOOK_PX))
    except Exception as exc:
        print(f"[STAIRS] Up / down check failed ({type(exc).__name__}: {exc})")
        return None
    print(f"[STAIRS] Up? {'yes' if up else 'no'}  Down? {'yes' if down else 'no'}")
    return "up" if up and not down else "down" if down and not up else None


def stairs_news(stairs, fields, now, add=True):
    """The stairs warning to say now, or "". Call with guide_lock held. Stairs count when the stairs check
    saw them in two looks running, or once while the main look also names them. add=False: this look's
    stairs check was counted already (say_stairs_now)."""
    hist = guide.setdefault("stairs_hist", deque(maxlen=4))
    if add:
        hist.append((now, stairs))
    recent = [a for t, a in hist if a and now - t <= 6.0]
    named = bool(fields and STAIRS_WORDS.search(fields.get("AHEAD", "") or ""))
    if not (len(recent) >= 2 or (stairs and named)):
        return ""
    obstacle_watcher.set_stairs(15.0)  # the wall and the railing next to the stairs are expected
    if now - guide.get("stairs_seen_at", 0.0) > STAIRS_NEW_S:
        guide["stairs_pending"] = True
    guide["stairs_seen_at"] = now
    if not guide.get("stairs_pending"):
        return ""
    way = guide.get("stairs_way") if now - guide.get("stairs_way_at", 0.0) <= 8.0 else None
    return {"up": "Careful! Stairs ahead, going up.", "down": "Careful! Stairs ahead, going down."}.get(
        way, "Careful! Stairs ahead.")


# Zebra crossings: the main look hardly ever names one (a street walk test: none in three minutes), so on a
# street (the detector saw a vehicle or a traffic light lately) each guidance look also asks just this about
# the lower middle of the picture. Two yeses running: said once per crossing, as a warning without a side.
ZEBRA_QUESTION = ("Is there a zebra crossing (white stripes painted across the road) in this photo? "
                     "Answer only yes or no.")
CROSSING_LINE = "Careful! Zebra crossing ahead."
CROSSING_NEW_S = 15.0
CROSSING_CHECK = os.getenv("ARGUS_CROSSING_CHECK", "1") != "0"


def crossing_look(frame):
    """"yes" when the lower middle of the picture shows a zebra crossing, else None."""
    if frame is None:
        return None
    h, w = frame.shape[:2]
    crop = frame[int(h * 0.4):, int(w * 0.1):int(w * 0.9)]
    try:
        return "yes" if _says_yes(short_look(crop, ZEBRA_QUESTION, max_new_tokens=3,
                                             max_px=STAIRS_LOOK_PX)) else None
    except Exception as exc:
        print(f"[CROSSING] Check failed ({type(exc).__name__}: {exc})")
        return None


def crossing_news(seen, now):
    """The zebra crossing warning to say now, or "". Call with guide_lock held."""
    hist = guide.setdefault("crossing_hist", deque(maxlen=4))
    hist.append((now, seen))
    if len([a for t, a in hist if a and now - t <= 6.0]) < 2:
        return ""
    new = now - guide.get("crossing_seen_at", 0.0) > CROSSING_NEW_S
    guide["crossing_seen_at"] = now
    return CROSSING_LINE if new else ""


def say_crossing_now(req, seen):
    now = time.time()
    with guide_lock:
        if not guide["on"] or guide["target"]:
            return False
        answer = crossing_news(seen, now)
        if not answer or not guide_speech_slot(2, now, answer):
            return False
        guide["last_text"] = normalize_command_text(answer)
        guide["clear_said"] = now
        guide["clear_told"] = False
    print(f"[CROSSING] {answer}")
    announce_guidance(req, answer, True, GUIDE_TTS_RATE, late_s=STAIRS_LATE_S)
    return True


def say_stairs_now(req, stairs):
    """Stairs seen in two looks running: warned at once, before the main look (which made the warning come
    2 to 4 s after its picture in a walk test). True when it was said."""
    now = time.time()
    with guide_lock:
        if not guide["on"] or guide["target"]:
            return False
        answer = stairs_news(stairs, None, now)
        if not answer or not guide_speech_slot(STAIRS_PRIORITY, now, answer):
            return False
        guide["stairs_pending"] = False
        guide["last_text"] = normalize_command_text(answer)
        guide["clear_said"] = now
        guide["clear_told"] = False
    announce_guidance(req, answer, True, GUIDE_TTS_RATE, late_s=STAIRS_LATE_S)
    return True


def finish_guide_update(req, raw, rate, frame=None, stairs=None, stairs_counted=False):
    """Speak a guidance update: the stairs warning, or a calm line (the same one at most every GUIDE_REPEAT_S).
    Things close in the way are warned about by the obstacle watcher (detector and depth model), which looks
    at every picture; with no depth model, the model's own "wall ahead" still gives a warning here."""
    print("[GUIDE RAW] " + " | ".join(l.strip() for l in (raw or "").splitlines() if l.strip()))
    fields = parse_guidance(raw)
    road_ok = obstacle_watcher.scene_hint() == "road"
    if fields is not None and not road_ok:
        # no vehicle seen lately: the model's roads and cars are its mistakes (a campus is not a road)
        keep = obstacle_watcher.model is None
        fields = {k: drop_road(v, keep) for k, v in fields.items()}
    if fields is not None:
        obstacle_watcher.vlm_hint(fields.get("AHEAD", ""))
    now = time.time()
    with guide_lock:
        warn_stairs = stairs_news(stairs, fields, now, add=not stairs_counted) \
            if guide["on"] and not guide["target"] else ""
    answer, urgent = "", False
    if warn_stairs:
        answer, urgent = warn_stairs, True
    elif fields is not None:
        path = obstacle_watcher.path_state()
        depth_on = obstacle_watcher.depth.ready
        signal = obstacle_watcher.saw(["traffic light"], window=2.0)
        if depth_on:
            answer = compose_calm(fields, path, road_ok, signal=signal)
        else:
            answer, urgent = compose_guidance(fields, obstacle_watcher.confirms, road_ok=road_ok, path=path)
        if frame is not None and SIDE_CLAIM.search(answer) and guide_may_speak(req, urgent):
            # "On your left, door.": check that side on each half of the picture
            checked = {}

            def side_of(thing):
                if thing not in checked:
                    checked[thing] = side_by_halves(frame, thing)
                    print(f"[GUIDE] Side check: {thing} -> {checked[thing]}")
                return checked[thing]
            if depth_on:
                answer = compose_calm(fields, path, road_ok, side_of, signal=signal)
            else:
                answer, urgent = compose_guidance(fields, obstacle_watcher.confirms, side_of, road_ok=road_ok,
                                                  path=path)
    now = time.time()
    picture_age = now - (req.frame_at or req.t0)
    with guide_lock:
        guide["in_flight"] = False
        guide["last_done"] = now
        if not guide["on"] or guide["target"]:
            return
        if not urgent and answer.startswith(GUIDE_CLEAR) and guide.get("clear_told"):
            # "Path clear" once; again only after something else was said (a walk test heard it every 6 s)
            answer = answer[len(GUIDE_CLEAR):].strip()
        clean = normalize_command_text(answer)
        similar = bool(clean) and SequenceMatcher(None, clean, guide["last_text"]).ratio() > (0.95 if urgent else 0.6)
        hold = 12.0 if urgent else (12.0 if is_people_line(answer) else GUIDE_REPEAT_S)
        repeat = similar and now - guide["clear_said"] < hold and not warn_stairs
        if not answer or repeat:
            return
        if not urgent and (listener_talking(req.origin, req.requester) or guide_held(now)):
            return  # still answering the user's question (or the last update), or the user is talking
        if not urgent and now - guide["clear_said"] < GUIDE_CALM_GAP_S:
            return  # a quiet gap between calm lines
        if not urgent and picture_age > GUIDE_STALE_S and now - guide["clear_said"] < 10.0:
            print(f"[GUIDE] Picture {picture_age:.1f} s old by now: the walker has moved on, not said.")
            guide["last_done"] = 0.0  # look again at once
            return
        if not guide_speech_slot(STAIRS_PRIORITY if warn_stairs else 2 if urgent else 1, now, answer):
            return
        if warn_stairs:
            guide["stairs_pending"] = False
        guide["last_text"] = clean
        guide["clear_said"] = now  # time of the last spoken update
        guide["clear_told"] = answer.startswith(GUIDE_CLEAR)
    announce_guidance(req, answer, urgent, rate, late_s=STAIRS_LATE_S if warn_stairs else None)


# Every sentence walking guidance can say (the fixed list above, the warnings and the stairs): made into sound
# when ARGUS starts and when guiding starts, and kept in memory (argus_tts), so each plays at once.
GUIDE_NEAR_NAMES = sorted({w for _, w in argus_obstacles.NEAR_WORDS} | set(argus_obstacles.OBSTACLES.values())
                          | {"obstacle"})
GUIDE_WARM_EN = (["Stop!", "Careful!", "Go left.", "Go right.", "Stand still.", GUIDE_CLEAR, PEOPLE_LINE,
                  "Person ahead.", "Reach for the handle.", "Stairs ahead, going up.", "Stairs ahead, going down.",
                  "Stairs ahead.", CROSSING_LINE, "Walk straight.", "Turn left.", "Turn right.", "Turn a little left.",
                  "Turn a little right.", "Guiding you.", "I can't see the camera right now.", "Too dark to see.",
                  argus_obstacles.WAY_CLEAR, "No one is in front of you."]
                 + PEOPLE_LINES_EN
                 + [f"{w[:1].upper() + w[1:]} ahead." for w in GUIDE_NEAR_NAMES]
                 + [f"{w[:1].upper() + w[1:]} coming." for w in sorted(argus_obstacles.VEHICLES)]
                 + [f"Ahead, {w}." for _, w, _ in CALM_THINGS]
                 + [f"On your {s}, {w}." for s in ("left", "right") for w in SIDE_LANDMARKS]
                 + ["Road on your left, keep right.", "Road on your right, keep left."])


def warm_guide_voice(origin, requester):
    lang = reply_language(origin, requester)
    texts = list(GUIDE_WARM_EN)
    if lang == "bn":
        texts = [b for b in (argus_language.to_bangla(t) for t in texts) if b]
        texts = [part for t in texts for part in argus_language.split_sentences(t)]
    argus_tts.warm(texts, lang, GUIDE_TTS_RATE)


# At start too (in the background, on the processor), so the first walk's warnings play at once.
warm_guide_voice("pc", None)


def announce_guidance(req, answer, urgent, rate, late_s=None, beep=True):
    """Say a guidance sentence (in the listener's language) and show it in the apps."""
    if urgent and beep and req.origin == "pc":
        play_hazard_alert()  # beep first so the warning is noticed (the phone vibrates)
    say, say_lang = answer, "en"
    if reply_language(req.origin, req.requester) == "bn":
        bangla = argus_language.to_bangla(answer)
        if bangla:
            say, say_lang = bangla, "bn"
    with guide_lock:
        if req.guide and not guide["on"]:
            return  # guiding was stopped (or the phone left) while this was being translated
    # The Bangla is shown either way; it is said in English when this PC's Bangla voice cannot start.
    voice, voice_lang = (answer, "en") if say_lang == "bn" and argus_tts.bangla_voice_broken() else (say, say_lang)
    # Sentence by sentence: "থামুন!" plays while "সামনে দেয়াল।" is still being made, and each short part is
    # made into sound only once (argus_tts keeps them), so a repeated warning starts at once.
    for seq, part in enumerate(argus_language.split_sentences(voice) or [voice]):
        # (the voice turns out missing only when this is said: then the first part says the whole English)
        speak(part, req, lang=voice_lang, rate=rate, seq=seq, urgent=urgent, late_s=late_s,
              english=answer if voice_lang == "bn" and seq == 0 else None)
    remember(req.origin, "argus", answer)
    last_said[req.origin] = (voice, voice_lang)
    log_event("GUIDE", answer if say_lang == "en" else f"{say} | EN: {answer}")
    payload = {"event": "guide_update", "text": say, "warning": urgent}
    if say_lang != "en":
        payload.update(source=answer, language=say_lang)
    if req.origin == "phone" and req.requester is not None:
        ws_manager.send_to_sync(req.requester, payload)
    ws_manager.broadcast_sync(payload, dashboards_only=True)


# ------------------------------------------------------------------
# Fast obstacle warnings (argus_obstacles.py): a detector checks every picture while guiding
# ------------------------------------------------------------------
def guide_camera():
    """The camera walking guidance looks through: the guiding phone's chosen camera, or the PC's."""
    with guide_lock:
        on, origin, requester = guide["on"], guide["origin"], guide["requester"]
    if not on:
        return None
    if origin == "phone":
        client = ws_manager.clients.get(requester)
        return (client.camera or "phone") if client else None
    return ws_manager.pc_camera


def vehicle_indoors():
    """A "car coming" from the detector while the walker is indoors: the model's look says a room, and the
    detector itself sees a bed, sofa, TV, toilet... too (a car on a TV, a poster, a toy). Both must agree, so
    a walker who steps out onto a road always hears about cars."""
    source = guide_camera()
    room = scene_for(source).current() if source else None
    return room in argus_scene.INDOOR and obstacle_watcher.saw(argus_scene.INDOOR_CLASSES)


def obstacle_warning(text, kind):
    """The detector or the depth model found something close in the path (or a vehicle coming): say it at
    once, unless ARGUS is still saying an equally urgent warning. kind "follow" is the side to go around a
    person who is still there ("Go left."), which belongs to the warning before it. Returns False when it
    wasn't said (the watcher tries again)."""
    if kind == "vehicle" and vehicle_indoors():
        print(f"[OBSTACLES] Indoors, not said: {text}")
        return None  # (not said, and not to be tried again)
    with guide_lock:
        if not guide["on"]:
            return None
        priority = 3 if kind in ("stop", "vehicle") else 1 if kind == "clear" else 2
        if not guide_speech_slot(priority, time.time(), text, follow=kind in ("follow", "clear")):
            return False
        origin, requester = guide["origin"], guide["requester"]
        guide["last_text"] = normalize_command_text(text)
        guide["clear_said"] = guide["detector_at"] = time.time()
        guide["clear_told"] = kind == "clear"  # ("Path clear" once the way is clear again, unless just said)
    print(f"[OBSTACLES] {text}")
    req = PromptRequest(text, origin, requester, "assistive", stream_audio=False, guide=True,
                        frame_at=obstacle_watcher.last_frame_at)
    announce_guidance(req, text, kind != "clear", GUIDE_TTS_RATE, late_s=WARN_LATE_S,
                      beep=kind not in ("follow", "clear"))
    return True


def on_obstacle_state(state):
    if state == "ready":
        log_event("GUIDE", "Fast obstacle warnings are on.")
    elif state == "missing":
        log_event("GUIDE", "Fast obstacle warnings are off: the detector is not installed. Close ARGUS and run "
                           " python install_obstacles.py  in the ARGUS folder (with the venv on).")


# A question about the thing ARGUS just warned about ("what colour is the truck?") comes some seconds after
# the warning, when the thing is often out of the picture (a walk test: "Stop! Truck coming.", then "কি রঙের
# ট্রাক?" 10 s later, about a picture with no truck). It is asked about the warning's own picture instead.
WARN_MEMORY_S = env_float("ARGUS_WARN_MEMORY", 30.0)
WARN_FOCUS_S = 15.0  # this soon after a warning, a question naming its thing is about it, whatever is in view
_VEHICLE_WORDS = {"vehicle", "vehicles", "car", "cars", "truck", "trucks", "lorry", "bus", "motorbike", "motorcycle",
                  "bike", "bicycle", "cycle", "rickshaw", "van", "auto", "cng", "taxi", "jeep"}
_SAME_THING = {"truck": {"lorry"}, "motorbike": {"motorcycle", "bike"}, "bicycle": {"cycle", "bike"},
               "person": {"man", "woman", "boy", "girl", "someone", "guy", "lady", "he", "she"},
               "people": {"persons", "men", "women", "they"}}


def warned_picture(question, now=None):
    """(picture, note) when `question` asks about the thing of a recent warning that the detector no longer
    sees, else None. The picture is cut around the thing (where the warning knew where it was)."""
    memo = getattr(obstacle_watcher, "warned", None)
    now = now or time.time()
    if not memo or not memo.get("name") or now - memo["at"] > WARN_MEMORY_S or memo.get("frame") is None:
        return None
    words = normalize_command_text(question).split()
    if not words or words[:2] == ["how", "many"] or words[:1] == ["count"]:
        return None  # counting is about now
    name = memo["name"]
    names = set(name.split()) | _SAME_THING.get(name, set())
    if name in argus_obstacles.VEHICLES or name in ("car", "bus", "truck", "motorbike", "bicycle"):
        names |= _VEHICLE_WORDS
    if now - memo["at"] <= 10.0:
        names |= {"it", "that", "this"}  # "what is it?" right after "Stop! Obstacle ahead."
    if not names & {w[:-1] if w.endswith("s") and w[:-1] in names else w for w in words}:
        return None
    # Soon after the warning it is always that thing (a walk test asked "what colour is the car?" right after
    # "Stop! Truck coming.", and the model answered about a white van in the middle of the picture, not the
    # dark truck at its edge). Later, only when the detector no longer sees one.
    classes = [k for k, v in argus_obstacles.OBSTACLES.items() if v == name] or [name]
    if name in argus_obstacles.VEHICLES:
        classes = ["car", "truck", "bus", "motorcycle", "bicycle"]
    if now - memo["at"] > WARN_FOCUS_S and name != "obstacle" and obstacle_watcher.saw(classes, window=1.0):
        return None  # a while later, with one in view: the newest picture
    frame = memo["frame"]
    box = memo.get("box")
    if box is not None:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        bw, bh = max(x2 - x1, 0.25), max(y2 - y1, 0.3)  # the thing with a little room around it
        x1, x2 = max(0.0, cx - bw * 0.65), min(1.0, cx + bw * 0.65)
        y1, y2 = max(0.0, cy - bh * 0.65), min(1.0, cy + bh * 0.65)
        frame = frame[int(y1 * h):max(int(y2 * h), int(y1 * h) + 32), int(x1 * w):max(int(x2 * w), int(x1 * w) + 32)]
    age = now - memo["at"]
    thing = "obstacle" if name == "obstacle" else name
    return frame, (f"This picture is from {age:.0f} seconds ago, when you warned: \"{memo['text']}\" "
                   f"The question is about that {thing}.")


def on_depth_state(state):
    if state == "ready":
        log_event("GUIDE", "Depth warnings are on (poles, pillars, walls, glass doors).")
    elif state in ("missing", "error"):
        log_event("GUIDE", f"Depth warnings are off ({obstacle_watcher.depth.error}).")


obstacle_watcher = argus_obstacles.ObstacleWatcher(obstacle_warning, argus_language.MODELS_DIR, on_obstacle_state,
                                                   on_depth_state)


# ------------------------------------------------------------------
# Finding things ("where is the door?", "find my cup", "take me to the window")
# ------------------------------------------------------------------
# The first answer says where it is, or to turn slowly. Then ARGUS keeps looking every couple of seconds
# while the user turns and walks, says where it is as it comes closer, and stops when it is within
# reach, when the user says "found it" / "stop guiding", or after FIND_TIMEOUT_S. The detector finds
# everyday objects exactly (chair, cup, bottle, bed...); everything else (door, window, switch, fan)
# comes from the vision-language model.
FIND_INTERVAL_S = env_float("ARGUS_FIND_INTERVAL", 2.0)
FIND_TIMEOUT_S = env_float("ARGUS_FIND_TIMEOUT", 60.0)
FIND_PATTERN = re.compile(
    r"^(?:(?:hey|ok|okay|so|and)\s+)?(?:argus\s+)?(?:please\s+)?(?:can you\s+|could you\s+)?(?:please\s+)?(?:"
    r"where(?:s| is| are)\s+(?P<a>.+?)"
    r"|(?:help me\s+)?(?:find|locate|look for|search for)\s+(?P<b>.+?)"
    r"|(?:take|guide|lead|bring|walk)\s+me\s+(?:to|towards?)\s+(?P<c>.+?)"
    r"|(?:show me|i(?:m| am) looking for|i want to find|i need to find|i (?:cant|can not|cannot) find)\s+(?P<d>.+?)"
    r")(?:\s+(?:please|now|here|in (?:this|the) room|in front of me|located))*$")
FIND_REJECT = re.compile(r"^(?:i|am i|we|you|it|its|that|this|they|he|she|them|those|these|everyone|everything|"
                         r"something|anything|the way|my way|the path|to go|exit|the exit)$|"
                         r"\b(coming|going|moving|from|doing|happening|safe|written)\b")


def parse_find_target(text):
    """'Where is the fan switch?' -> 'fan switch'; 'find my glass of water' -> 'glass of water'; else None."""
    m = FIND_PATTERN.match(normalize_command_text(text))
    if not m:
        return None
    target = next(v for v in m.groups() if v)
    target = re.sub(r"^(?:the|my|a|an|some|our)\s+", "", target.strip())
    if not target or FIND_REJECT.search(target) or len(target.split()) > 5:
        return None
    return target


# "How far is the PC?" / "How much distance to the PC from me?": one look, the distance and the side.
DISTANCE_PATTERN = re.compile(
    r"^(?:(?:hey|ok|okay|so|and)\s+)?(?:argus\s+)?(?:please\s+)?(?:can you\s+|could you\s+)?(?:tell me\s+)?(?:"
    r"how far (?:away )?(?:is|are) (?P<a>.+?)(?: away)?"
    r"|how far (?:am i|i am|are we|we are) (?:from|to) (?P<b>.+?)"
    r"|how (?:much|many) (?:distance|meters|metres|steps|feet) (?:is (?:there )?|are (?:there )?)?"
    r"(?:to|till|until|up to|from me to|from here to|between me and|between) (?P<c>.+?)(?: and me)?"
    r"|how much distance (?:is )?(?P<d>.+?) (?:is )?(?:from|to) (?:me|here)"
    r"|(?:what is |whats )?(?:the )?distance (?:to|from me to|from here to|between me and|of|from) (?P<e>.+?)"
    r"|how (?:near|close) (?:is|are) (?P<f>.+?)"
    r")(?:\s+(?:from me|from here|to me|please|now|right now))*$")


def parse_distance_target(text):
    """'How much distance to the PC from me?' -> 'pc'; 'How far is the door?' -> 'door'; else None."""
    m = DISTANCE_PATTERN.match(normalize_command_text(text))
    if not m:
        return None
    target = next(v for v in m.groups() if v)
    target = re.sub(r"\s+(?:from|to) (?:me|here)$", "", target.strip())
    target = re.sub(r"^(?:the|my|a|an|that|this|our)\s+", "", target)
    if not target or FIND_REJECT.search(target) or len(target.split()) > 4:
        return None
    return target


# Names said in capitals ("PC", not "Pc").
_CAPITAL_NAMES = {"pc", "tv", "ac", "cpu", "ups"}


def say_name(target):
    t = target.strip()
    return t.upper() if t.lower() in _CAPITAL_NAMES else t[:1].upper() + t[1:]


# A plain question, like Live mode's, works much better with the small model than a form to fill in.
FIND_QUESTION = ("{hint}Is there a {target} in this photo? Answer yes or no first. If yes, say where it is: "
                 "on the left, in the middle or on the right, and about how many steps away it is.")
FIND_PROMPT = ("This photo is from a camera on the chest of a blind person who is looking for the {target}. "
               "{hint}Look carefully for the {target}. Answer in exactly this pattern:\n"
               "Seen: yes or no\nWhere: left, slightly left, ahead, slightly right or right\n"
               "Height: floor, knee, waist, chest, head or above head\nSteps: how many steps away\n"
               "Next to: what it is on or next to")
# What a thing can look like in a Bangladeshi home, so a small model doesn't miss it.
FIND_HINTS = [
    ("switch", "A switch board is a small white or cream panel on the wall with a row of switches. "),
    ("door", "A door can be open or closed, or just a doorway; it is often covered by a hanging curtain. "
             "A tall curtain from the floor up to above head height is usually a door. "),
    ("window", "A window can have curtains, metal grills or bars, and shows light from outside. "),
    ("fan", "A ceiling fan hangs from the middle of the ceiling and has three long blades. "),
    ("glass", "A glass of water is a small clear or steel glass, usually on a table. "),
]


def find_prompt(target, question=True):
    hint = next((h for word, h in FIND_HINTS if re.search(rf"\b{word}", target)), "")
    return (FIND_QUESTION if question else FIND_PROMPT).replace("{hint}", hint).replace("{target}", target)


_FIND_NO = re.compile(r"^\s*no\b|\b(?:there is no|there's no|there are no|i (?:do not|don't|cannot|can't) see|"
                      r"not (?:visible|seen|in (?:the|this) (?:photo|picture|image))|no \w+ (?:is )?(?:visible|in))\b")
_FIND_WHERE = [(r"slightly (?:to the )?left|a little (?:to the )?left|left of (?:the )?(?:middle|center|centre)",
                "a little to your left"),
               (r"slightly (?:to the )?right|a little (?:to the )?right|right of (?:the )?(?:middle|center|centre)",
                "a little to your right"),
               (r"\bleft\b", "on your left"), (r"\bright\b", "on your right"),
               (r"middle|center|centre|ahead|in front|straight", "straight ahead")]


def parse_find_reply(raw):
    """The model's plain answer ('Yes, the door is on the right, about 3 steps away.') -> the same dict as
    parse_find_answer, or None when it can't be read. Also reads the old pattern answers."""
    patterned = parse_find_answer(raw)
    if patterned is not None and re.search(r"(?im)^\s*seen\s*[:=]", raw or ""):
        return patterned
    low = " ".join((raw or "").lower().split())
    if not low:
        return None
    if _FIND_NO.search(low):
        return {"seen": False, "where": "", "height": "", "steps": None, "near": ""}
    if not re.match(r"^\s*(?:yes|yeah|there is|there's|i can see|the )", low):
        return None
    where = next((said for pat, said in _FIND_WHERE if re.search(pat, low)), "")
    steps = None
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:steps?|meters?|metres?|m\b|feet|foot)", low)
    if m:
        steps = float(m.group(1))
        if re.search(r"feet|foot", m.group(0)):
            steps = round(steps / 2.3, 1)
    else:
        m = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|a)\s+steps?\b", low)
        if m:
            steps = float(_NUMBER_WORDS[m.group(1)])
    near = ""
    m = re.search(r"\b(?:next to|near|beside|on|under|above|behind) (?:the |a |an )?([a-z ]{3,30}?)(?:[,.]|$)", low)
    if m and not re.search(r"\b(left|right|middle|center|centre|steps?)\b", m.group(1)):
        near = m.group(0).split(",")[0].strip(" .")
    # "Yes." with no side: the camera looks where the user faces, so it is in front of them
    return {"seen": True, "where": where or "straight ahead", "height": "", "steps": steps, "near": near[:60]}


FIND_FIELD = re.compile(r"^\s*[-*]?\s*(SEEN|WHERE|HEIGHT|STEPS|DISTANCE|NEXT TO)\s*[:=-]\s*(.*)$",
                        re.IGNORECASE | re.MULTILINE)
_WHERE_WORDS = [("slightly left", "a little to your left"), ("slightly right", "a little to your right"),
                ("left", "on your left"), ("right", "on your right"), ("ahead", "straight ahead"),
                ("front", "straight ahead"), ("center", "straight ahead"), ("centre", "straight ahead"),
                ("middle", "straight ahead")]
_HEIGHT_WORDS = {"floor": "on the floor", "knee": "at knee height", "waist": "at waist height",
                 "chest": "at chest height", "head": "at head height", "above": "above your head",
                 "ceiling": "on the ceiling"}
_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                 "nine": 9, "ten": 10, "half": 0.5, "a": 1}


def parse_find_answer(raw):
    """The model's pattern -> {"seen": bool, "where": "...", "height": "...", "steps": float|None, "near": "..."}
    or None when it didn't answer in the pattern."""
    fields = {k.upper(): v.strip(" .") for k, v in FIND_FIELD.findall(raw or "")}
    if not fields:
        return None
    seen_text = fields.get("SEEN", "").lower()
    where_text = fields.get("WHERE", "").lower()
    seen = seen_text.startswith("yes") or (not seen_text and bool(where_text))
    if seen_text.startswith("no") or re.search(r"\b(not (?:visible|seen|found)|nowhere|unknown|none)\b", where_text):
        seen = False
    where = next((said for word, said in _WHERE_WORDS if word in where_text), "")
    height_text = fields.get("HEIGHT", "").lower()
    height = next((said for word, said in _HEIGHT_WORDS.items() if word in height_text), "")
    steps_text = (fields.get("STEPS") or fields.get("DISTANCE") or "").lower()
    steps = None
    m = re.search(r"\d+(?:\.\d+)?", steps_text)
    if m:
        steps = float(m.group(0))
    else:
        steps = next((n for w, n in _NUMBER_WORDS.items() if re.search(rf"\b{w}\b", steps_text)), None)
    near = fields.get("NEXT TO", "").strip()
    if re.fullmatch(r"(?i)(nothing|none|n/?a|unknown|-)?", near):
        near = ""
    return {"seen": seen and bool(where), "where": where, "height": height, "steps": steps, "near": near[:60]}


def _steps_phrase(steps):
    """3.6 -> 'four steps' (short: the user keeps walking while it is said)."""
    if steps is None:
        return ""
    if steps <= 1:
        return "within reach"
    if steps <= 1.5:
        return "one step"
    n = int(round(steps))
    return f"{['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'][min(n, 10)]} steps"


_FIND_HEIGHT_KEPT = ("on the floor", "above your head", "on the ceiling")


def compose_find(target, found, detail=False):
    """A parsed answer -> (sentence, reached): 'Door a little to your right, three steps.' With `detail`
    (the answer to the user's own question) also what it is on or next to: 'Glasses on your left, two steps.
    On the table.'"""
    parts = [p for p in (_steps_phrase(found["steps"]),
                         found["height"] if found["height"] in _FIND_HEIGHT_KEPT else "") if p]
    sentence = f"{say_name(target)} {found['where']}" + "".join(f", {p}" for p in parts) + "."
    near = found["near"].lower().strip(" .")
    if detail and near and len(near.split()) <= 6:
        obj = re.sub(r"^(?:(?:on|next to|near|under|above|in|behind|beside)\s+)?(?:the|a|an|my|your|some)\s+", "",
                     near)
        obj = re.sub(r"^(?:on|next to|near|under|above|in|behind|beside)\s+", "", obj)
        if obj and obj != target:
            sentence += f" On the {obj}." if near.startswith("on ") else f" Next to the {obj}."
    reached = found["steps"] is not None and found["steps"] <= 1
    return sentence, reached


_METER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def _meters_phrase(m):
    """1.6 -> 'about one and a half meters away' (half metres up to 3 m, then whole metres)."""
    if m < 1.25:
        return "about one meter away"
    if m < 2.75:
        half = round(m * 2) / 2
        whole = int(half)
        return f"about {_METER_WORDS[whole]}{' and a half' if half != whole else ''} meters away"
    n = int(round(m))
    return f"about {_METER_WORDS[n]} meters away" if n <= 10 else "more than ten meters away"


def compose_distance(target, found):
    """'PC about two meters away, three steps, a little to your left.' (the answer to 'how far is the PC?')"""
    meters = found.get("meters")
    steps = found["steps"]
    if meters is None and steps is not None:
        meters = steps * argus_obstacles.STEP_M
    name = say_name(target)
    if (meters is not None and meters < 0.9) or (steps is not None and steps <= 1):
        return f"{name} within reach, {found['where']}."
    if meters is None:
        return f"{name} {found['where']}."  # seen, but the model gave no distance
    steps = steps if steps is not None else meters / argus_obstacles.STEP_M
    return f"{name} {_meters_phrase(meters)}, {_steps_phrase(max(steps, 2))}, {found['where']}."


def distance_step(req, frame, target):
    """'How far is the PC?': one look at the camera (no finding mode)."""
    found, _raw = locate_target(req, frame, target)
    if found and found["seen"]:
        answer = compose_distance(target, found)
    else:
        answer = f"Can't see the {say_name(target) if target.lower() in _CAPITAL_NAMES else target}. " \
                 "Turn slowly and ask again."
    quick_reply(req, answer, "distance")


def find_instruction(where, reached):
    if reached:
        return "Reach out, it is right there."
    if where == "straight ahead":
        return "Walk straight."
    side = "left" if "left" in where else "right"
    return f"Turn a little {side}." if where.startswith("a little") else f"Turn {side}."


def start_find(origin, requester, target):
    now = time.time()
    with guide_lock:
        resume = guide["on"] and not guide["target"] and guide["origin"] == origin and \
            (origin != "phone" or guide["requester"] is requester)
        guide.update(on=True, origin=origin, requester=requester, target=target, target_since=now, misses=0,
                     seen=False, resume_guide=resume, last_done=now, in_flight=False, last_text="",
                     clear_said=0.0, hold_until=0.0)
    obstacle_watcher.start()
    obstacle_watcher.set_finding(True)
    log_event("GUIDE", f"Looking for the {target}.")
    _guide_status(True, origin, requester, target)


def end_find(message=None, rate=None):
    """Stop looking. Walking guidance carries on if it was on before; otherwise guiding ends."""
    with guide_lock:
        if not guide["on"] or not guide["target"]:
            return
        origin, requester, resume = guide["origin"], guide["requester"], guide["resume_guide"]
        guide.update(target="", resume_guide=False, last_done=time.time(), in_flight=False)
    obstacle_watcher.set_finding(False)
    if resume:
        _guide_status(True, origin, requester)
        log_event("GUIDE", "Finding done; walking guidance carries on.")
        if message:
            speak(message, origin=origin, requester=requester, rate=rate or ASSIST_TTS_RATE)
    else:
        stop_guide(message)


def locate_target(req, frame, target):
    """Where is it in this picture? (found dict or None, raw model text). The detector first, for
    everyday objects; the vision-language model for everything else."""
    if obstacle_watcher.model is not None:
        try:
            sentence, det = obstacle_watcher.locate(frame, target)
        except Exception as exc:
            print(f"[FIND] Detector failed: {exc}")
            sentence, det = None, None
        if det is not None:
            where = argus_obstacles.clock_words(det.cx)
            meters = argus_obstacles.distance_m(det, frame.shape[1], frame.shape[0])
            if meters is not None:
                steps = round(meters / argus_obstacles.STEP_M, 1)
            else:
                size = max(det.x2 - det.x1, det.y2 - det.y1)
                steps = 1 if size >= 0.6 else 1.5 if size >= 0.35 else 2 if size >= 0.2 else 3.5 if size >= 0.1 else 5
            height = "on the floor" if det.y1 > 0.75 else "above your head" if det.y2 < 0.2 else ""
            return {"seen": True, "where": where, "height": height, "steps": steps, "near": "",
                    "detector": True, "meters": meters}, sentence
    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    pil_image.thumbnail((MAX_IMAGE_PX, MAX_IMAGE_PX), Image.LANCZOS)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": pil_image},
        {"type": "text", "text": find_prompt(target)}]}]
    with vlm_lock:
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt").to(vlm.device)
        with torch.inference_mode():
            out = vlm.generate(**inputs, max_new_tokens=50, do_sample=False, repetition_penalty=1.1)
        raw = processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        del inputs
    print("[FIND RAW] " + " | ".join(l.strip() for l in raw.splitlines() if l.strip()))
    found = parse_find_reply(raw)
    if found and found["seen"] and found["where"] != "straight ahead":
        found["where"] = checked_where(frame, target, found["where"])
    return found, raw


# "Where am I?" / "Which room is this?" / "Am I in the washroom?": one short look at the room.
WHERE_AM_I = re.compile(r"^(?:(?:hey|ok|okay)\s+)?(?:argus\s+)?(?:please\s+)?(?:tell me\s+)?(?:"
                        r"where am i|where are we|which room (?:is this|am i in|are we in)|"
                        r"what room (?:is this|am i in|are we in)|(?:what|which) place is this|"
                        r"what kind of (?:room|place) is this)(?:\s+(?:now|right now))?$")
AM_I_IN = re.compile(r"^(?:(?:hey|ok|okay)\s+)?(?:argus\s+)?(?:am i|are we|is this)\s+(?:now\s+|still\s+)?"
                     r"(?:in|inside|at|on)?\s*(?:the |a |an |my |our )?(?P<room>.+?)(?:\s+(?:now|right now|room))?$")
# "Am I through the door?" / "Have I passed the door?" / "Am I at the door?": where the door is now.
DOOR_PLACE = re.compile(r"^(?:(?:hey|ok|okay)\s+)?(?:argus\s+)?(?:am i|are we|have i|did i|have we|did we|i am|we are)\s+"
                        r"(?:already\s+|now\s+|still\s+|just\s+)?(?:through|past|passed|gone through|gone past|"
                        r"go through|went through|walked through|walk through|crossed|cross|come through|came through|"
                        r"got through|gotten through|out of|at|near|in front of|close to|next to|by|in|inside)\s+"
                        r"(?:the |a |this |that )?(?:door|doorway|door way|gate)"
                        r"(?:\s+(?:yet|now|already|or not|right now))*$")
PLACE_PROMPT = ("Which room or place is this photo taken in? Answer with only the name, such as bedroom, kitchen, "
                "bathroom, living room, dining room, balcony, corridor, stairs, lobby, hall, library, classroom, "
                "office, canteen, shop, campus, road or outside.")


def place_question(text):
    """('where', None) for 'Where am I?', ('check', 'bathroom') for 'Am I in the washroom?', else None."""
    clean = normalize_command_text(text)
    if WHERE_AM_I.match(clean):
        return "where", None
    if DOOR_PLACE.match(clean):
        return "door", None
    if re.match(r"^(?:am i|are we) (?:outside|outdoors)(?: now)?$", clean):
        return "check", "outside"
    m = AM_I_IN.match(clean)
    if m:
        room = argus_language.room_from_text(m.group("room"))
        words = m.group("room").split()
        # "am I in the bathroom", not "am I in front of the bathroom door" / "am I near the kitchen"
        if room and len(words) <= 3 and words[0] not in {"near", "front", "through", "next", "close", "beside",
                                                         "behind", "by", "to", "far", "out", "outside"}:
            return "check", room
    return None


def place_answer(kind, asked, seen):
    if seen is None:
        return "I can't tell which room this is."
    if kind == "where":
        return argus_scene.you_are(seen)
    outdoors = seen in argus_scene.OUTDOOR
    if seen == asked or (asked == "outside" and outdoors):
        return f"Yes, you are {argus_scene.at_place(seen)}." if outdoors else f"Yes, this is the {seen}."
    return f"No, you seem to be {argus_scene.at_place(seen)}." if outdoors else f"No, this looks like the {seen}."


def short_look(frame, prompt, max_new_tokens=10, max_px=None):
    """The vision-language model's short answer about one picture."""
    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    pil_image.thumbnail((max_px or MAX_IMAGE_PX, max_px or MAX_IMAGE_PX), Image.LANCZOS)
    messages = [{"role": "user", "content": [{"type": "image", "image": pil_image}, {"type": "text", "text": prompt}]}]
    with vlm_lock:
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt").to(vlm.device)
        with torch.inference_mode():
            out = vlm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        raw = processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        del inputs
    return raw


HALF_QUESTION = "Is there a {thing} in this photo? Answer only yes or no."
SIDE_LOOK_PX = int(os.getenv("ARGUS_SIDE_LOOK_PX", "448"))


def _says_yes(raw):
    return bool(re.match(r"^\W*(?:yes|yeah|yep)\b", (raw or "").strip(), re.IGNORECASE))


def side_by_halves(frame, thing):
    """Which half of the picture shows `thing`: "left", "right", "both" or None. The small model mixes up
    left and right in a whole picture, but answers "is there a door handle here?" well, so each half
    (with a little overlap in the middle) is asked on its own."""
    if frame is None:
        return None
    w = frame.shape[1]
    cut = int(w * 0.55)
    question = HALF_QUESTION.format(thing=thing)
    try:
        # (small pictures: a yes / no about a door needs no detail, and it holds up the line being said)
        left = _says_yes(short_look(frame[:, :cut], question, max_new_tokens=3, max_px=SIDE_LOOK_PX))
        right = _says_yes(short_look(frame[:, w - cut:], question, max_new_tokens=3, max_px=SIDE_LOOK_PX))
    except Exception as exc:
        print(f"[SIDE] Check failed ({type(exc).__name__}: {exc})")
        return None
    if left and right:
        return "both"
    return "left" if left else "right" if right else None


def checked_where(frame, target, where):
    """The finder's side for something the model found, checked on each half of the picture."""
    seen = side_by_halves(frame, target)
    if seen in ("left", "right") and seen not in where:
        print(f"[FIND] The model said {where}; the halves show the {target} on the {seen}.")
        return f"on your {seen}"
    return where


PEOPLE_COUNT_Q = re.compile(r"^(?:(?:hey|ok|okay)\s+)?(?:argus\s+)?(?:please\s+)?(?:how many (?:people|persons|men|women|"
                            r"students|person)\b|count the people\b|is (?:there )?(?:any ?one|some ?one|anybody|somebody)"
                            r" (?:in front|ahead)\b|are there (?:any )?people (?:in front|ahead)\b)")


def is_people_count_question(text):
    return bool(PEOPLE_COUNT_Q.search(normalize_command_text(text or "")))


def people_count_answer(frame):
    """'Three people ahead, walking away.' / 'No one is in front of you.' from the obstacle detector, or None
    when it isn't loaded (the model answers then)."""
    crowd = obstacle_watcher.people_summary()
    if crowd is None:
        try:
            crowd = obstacle_watcher.count_people(frame)
        except Exception as exc:
            print(f"[COUNT] Detector failed ({type(exc).__name__}: {exc})")
            return None
    if crowd is None:
        return None
    return argus_obstacles.people_line(crowd) or "No one is in front of you."


def quick_reply(req, answer, route):
    """Send and speak a short answer that didn't stream from the model (finding, "where am I")."""
    now = time.time()
    send_reply(req, {"event": "argus_reply_start", "id": req.id, "mode": req.mode, "ocr": False, "route": route})
    latency.start(req, ocr=0, image_px=MAX_IMAGE_PX, queue_ms=int((now - req.t0) * 1000))
    speak(answer, req, rate=ASSIST_TTS_RATE if req.mode == "assistive" else TTS_RATE, seq=0)
    send_reply(req, {"event": "argus_reply", "id": req.id, "text": answer, "mode": req.mode, "ocr": False,
                     "route": route})
    remember(req.origin, "user", req.text)
    remember(req.origin, "argus", answer)
    last_said[req.origin] = (answer, "en")
    log_event(route.upper(), answer)
    latency.done(req.id, "text")


def door_answer(found, room):
    """'Not yet. Door a little to your left, three steps.' / 'You are at the door.' / 'No door in front of
    you. You are in the bedroom.'"""
    if found and found["seen"]:
        sentence, reached = compose_find("door", found)
        return "You are at the door." if reached else f"Not yet. {sentence}"
    if room:
        return "No door in front of you. " + argus_scene.you_are(room)
    return "No door in front of you."


def place_step(req, frame, kind, asked, source=None):
    if kind == "door":
        found, _raw = locate_target(req, frame, "door")
        room = None
        if not (found and found["seen"]):
            room = scene_look(frame, source, settled=False)
        quick_reply(req, door_answer(found, room), "place")
        return
    seen = scene_look(frame, source, settled=False)
    quick_reply(req, place_answer(kind, asked, seen), "place")


# ------------------------------------------------------------------
# Where the user is (argus_scene): indoors, or outside by a road
# ------------------------------------------------------------------
# A blind tester in a bedroom heard "No car coming, you can cross now." ARGUS now keeps track of the place
# each camera shows: a short look ("Which room or place is this?") every few seconds while guiding and before
# a walking or crossing question when the last look is old, checked against the obstacle detector (a car or
# a traffic light in view means a road may be near, and that always wins). Indoors there is no road, car or
# crossing talk, and guidance says where the walker is ("You are indoors, in the bedroom.", "Now in the
# kitchen.").
CAMERA_SOURCES = ("phone", "pc", "head")
SCENE_QUESTION_AGE_S = env_float("ARGUS_SCENE_QUESTION_AGE", 15.0)  # older than this: look again first
scenes = {}
scenes_lock = threading.Lock()


def scene_for(source):
    with scenes_lock:
        return scenes.setdefault(source or "phone", argus_scene.SceneTracker())


def scene_look(frame, source, settled=True):
    """One look at the place. Returns the settled place (settled=True) or this look's own answer."""
    try:
        raw = short_look(frame, PLACE_PROMPT)
    except Exception as exc:
        print(f"[SCENE] Look failed ({type(exc).__name__}: {exc})")
        return None
    room = argus_language.room_from_text(raw)
    tracker = scene_for(source)
    changed = tracker.add(room)
    print(f"[SCENE] {raw.strip()!r} -> {room} (now: {tracker.room}{', changed' if changed else ''})")
    return tracker.room if settled else room


def scene_kind(source, frame=None):
    """("indoor" / "outdoor" / None, the room) for a camera. The detector's road hint wins."""
    tracker = scene_for(source)
    room = tracker.current()
    if room is not None and tracker.last_seen() not in (None, room):
        room = None  # the newest look saw another place (walking from one room to the next?): no room name
    return tracker.kind(obstacle_watcher.scene_hint(frame)), room


def scene_note(kind, room):
    """What the assistive prompts are told about the place."""
    if kind == "indoor":
        where = f", {argus_scene.at_place(room)}" if room else ""
        return (f"They are indoors{where}. There is no road or traffic here, so never talk about roads, cars, "
                "traffic or crossing. ")
    if kind == "outdoor":
        return "They are outdoors, by a road. " if room == "road" else "They are outdoors. "
    return ""


def find_step(req, frame, target):
    """One look for `target`: the answer to the user's question, or an automatic update while finding."""
    found, _raw = locate_target(req, frame, target)
    now = time.time()
    rate = ASSIST_TTS_RATE
    if found and found["seen"]:
        sentence, reached = compose_find(target, found, detail=not req.guide)
        answer = f"{sentence} {find_instruction(found['where'], reached)}"
    else:
        sentence, reached, answer = "", False, ""

    if not req.guide:  # the user's own question: always answered
        if not answer:
            answer = f"Can't see the {target} yet. Turn slowly right."
        quick_reply(req, answer, "find")
        if reached:
            with guide_lock:
                active = guide["on"] and guide["target"] == target
            if active:
                end_find()
            return
        start_find(req.origin, req.requester, target)
        with guide_lock:
            guide["seen"] = bool(sentence)
            guide["last_text"] = normalize_command_text(answer)
            guide["clear_said"] = now
        return

    # an automatic update
    with guide_lock:
        guide["in_flight"] = False
        guide["last_done"] = now
        if not guide["on"] or guide["target"] != target:
            return
        since, misses, seen_before = guide["target_since"], guide["misses"], guide["seen"]
        if answer:
            guide["misses"] = 0
            guide["seen"] = True
        else:
            guide["misses"] = misses = misses + 1
    if reached:
        end_find(answer, rate)
        return
    if not answer:
        if now - since > FIND_TIMEOUT_S:
            end_find(f"No {target} here. Try another room.", rate)
            return
        if seen_before and misses == 1:
            answer = f"Lost the {target}. Turn slowly back."
        elif misses in (4, 9, 14):
            answer = f"Still no {target}. Keep turning slowly."
        else:
            return
    if listener_talking(req.origin, req.requester) or guide_held(now):
        return
    clean = normalize_command_text(answer)
    with guide_lock:
        if SequenceMatcher(None, clean, guide["last_text"]).ratio() > 0.85 and now - guide["clear_said"] < 6:
            return
        if not guide_speech_slot(1, now, answer, calm_after_warning=4.0):
            return
        guide["last_text"] = clean
        guide["clear_said"] = now
    announce_guidance(req, answer, False, rate)


def guide_worker():
    """Queues a guidance update whenever ARGUS is free and the interval has passed."""
    while system_is_running:
        time.sleep(0.2)
        with guide_lock:
            if not guide["on"] or guide["in_flight"]:
                continue
            origin, requester, target = guide["origin"], guide["requester"], guide["target"]
            due = time.time() - guide["last_done"] >= (FIND_INTERVAL_S if target else GUIDE_INTERVAL_S)
        if origin == "phone" and requester not in ws_manager.clients:
            stop_guide()
            continue
        if not due or not prompt_queue.empty() or vlm_lock.locked() or pc_generating.is_set():
            continue
        # (it used to wait on the PC until ARGUS had finished talking: a look now starts while a line is
        # still playing, so the next line is about where the walker is now, not where they were)
        if guide_held():
            continue  # the user is talking or asking: the model is free for their question
        with guide_lock:
            guide["in_flight"] = True
        if target:
            prompt_queue.put(PromptRequest(f"Where is the {target} now?", origin, requester, "assistive",
                                           stream_audio=False, guide=True, find=target))
        else:
            prompt_queue.put(PromptRequest("Guide me: what matters for my next few steps?", origin, requester,
                                           "assistive", stream_audio=False, guide=True))


def translate_caption_to_english(text, source_label):
    """Short text-only Qwen call for SLT captions (about 100-300 ms)."""
    messages = [{"role": "user", "content": [{"type": "text", "text": (
        f"Translate this {source_label} sentence into natural English. Reply with the English sentence only.\n\n"
        f"{text}")}]}]
    with vlm_lock:
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], padding=True, return_tensors="pt").to(vlm.device)
        with torch.inference_mode():
            out = vlm.generate(**inputs, max_new_tokens=60, do_sample=False)
        reply = processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
    return clean_reply(reply.split("\n")[0])


# ==========================================
# 7b. CAMERAS: PC webcam, phone camera, head-mount camera
# ==========================================
def slt_source(client):
    """The camera a client's sign language session reads."""
    if client.kind == "phone":
        return client.camera or "phone"
    return ws_manager.pc_camera


def route_frame(source, frame, ts=None):
    """Stores a camera frame and hands it to every sign language session that watches that camera."""
    store_camera_frame(source, frame)
    if obstacle_watcher.watching and source == guide_camera():
        obstacle_watcher.push(frame)
    for c in list(ws_manager.clients.values()):
        if c.slt is not None and slt_source(c) == source:
            c.slt.push_frame(frame, ts)


def on_head_frame(frame, ts):
    route_frame("head", frame, ts)


def camera_state(client):
    """What a client needs to know about cameras (sent as camera_state and in hello)."""
    head = {k: v for k, v in head_camera.state().items() if k in ("running", "error", "name", "index", "size")}
    state = {"event": "camera_state", "pc_camera": ws_manager.pc_camera, "head": head,
             "phones": sum(1 for c in list(ws_manager.clients.values()) if c.kind == "phone")}
    if client.kind == "phone":
        state["source"] = client.camera or "phone"
        state["phone_wanted"] = client.phone_wanted or ""
        state["screen_sharing"] = phone_screen_shared()
    else:
        state["source"] = ws_manager.pc_camera
        state["phone_screen"] = phone_screen_shared()
    return state


def update_cameras(note_head=False):
    """Turns the head-mount camera on while somebody looks through it, and asks the phone for its
    camera when the PC app uses the phone's camera."""
    clients = list(ws_manager.clients.values())
    pc_active = any(c.kind == "dashboard" for c in clients) and ws_manager.pc_mode != "screen"
    head_needed = (pc_active and ws_manager.pc_camera == "head") or \
        any(c.kind == "phone" and c.camera == "head" and c.mode != "screen" for c in clients)
    head_camera.set_wanted(head_needed)
    wanted = ""
    if pc_active and ws_manager.pc_camera == "phone":
        wanted = "sign" if ws_manager.pc_mode == "slt" else "live"
    for c in clients:
        if c.kind == "phone" and (c.phone_wanted != wanted or note_head):
            c.phone_wanted = wanted
            ws_manager.send_to_sync(c.ws, camera_state(c))
        elif c.kind == "dashboard" and note_head:
            ws_manager.send_to_sync(c.ws, camera_state(c))


def broadcast_camera_state():
    for c in list(ws_manager.clients.values()):
        if c.kind in ("phone", "dashboard"):
            ws_manager.send_to_sync(c.ws, camera_state(c))


def on_head_state(state):
    if state.get("error"):
        log_event("CAMERA", state["error"])
    broadcast_camera_state()


head_camera = argus_cameras.HeadCamera(on_head_frame, on_head_state,
                                       os.path.join(DATA_ROOT, "argus_cameras.json"))


# ==========================================
# 8. SIGN LANGUAGE (SLT) SESSIONS
# ==========================================
def start_slt(client, language="de"):
    if argus_slt is None:
        ws_manager.send_to_sync(client.ws, {"event": "slt_error", "text": (
            "Sign language mode isn't available: install mediapipe and sentencepiece in the server environment.")})
        return
    if client.slt is None:
        client.slt = argus_slt.SignSession(slt_engine, lambda ev, c=client: on_slt_event(c, ev), language)
    ws_manager.send_to_sync(client.ws, {"event": "slt_languages", "languages": argus_slt.language_list(),
                                        "language": client.slt.language})


def stop_slt(client):
    if client.slt is not None:
        client.slt.close()
        client.slt = None


def on_slt_event(client, event):
    ws_manager.send_to_sync(client.ws, event)
    if event.get("event") != "slt_caption":
        return
    if client.kind == "phone":  # keep the dashboard's log in sync with what the phone translated
        log_event("SLT", f"Phone: {event['text']}")
    threading.Thread(target=finish_caption, args=(client, event), daemon=True).start()


def finish_caption(client, event):
    lang = argus_slt.LANGUAGES[event["language"]]
    origin = "phone" if client.kind == "phone" else "pc"
    requester = client.ws if origin == "phone" else None
    target = reply_language(origin, requester)  # the listener's language: "en" or "bn"
    if event.get("unsure"):
        log_event("SLT", f"{lang.sign_language}: not sure ({event.get('confidence', 0):.0f}%), "
                         f"best guess {event.get('guess', '')!r}")
        if SLT_SPEAK != "off":
            msg = "I'm not sure. Please sign again."
            last_said[origin] = (msg, "en")
            speak(msg, lang="en", origin=origin, requester=requester)
        return
    text = event["text"]
    translation, translation_lang = None, None
    start = time.time()
    if text and target == "bn" and lang.code != "bn":
        # e.g. German signs for a Bengali listener: straight into Bangla
        translation = argus_language.to_bangla(text, lang.code if lang.code in argus_language.NLLB_CODES else "en")
        translation_lang = "bn" if translation else None
        if translation is None:
            argus_language.translator.ensure_loading()
    if translation is None and SLT_ENGLISH and lang.code != "en" and text:
        try:
            translation = translate_caption_to_english(text, lang.label)
            translation_lang = "en"
        except Exception as exc:
            print(f"[SLT] English translation failed: {exc}")
    if translation:
        ws_manager.send_to_sync(client.ws, {"event": "slt_caption_english", "text": translation, "source": text,
                                            "language": translation_lang, "ms": int((time.time() - start) * 1000)})
    log_event("SLT", f"{lang.sign_language}: {text}" +
              (f" | {translation_lang.upper()}: {translation}" if translation else ""))
    if SLT_SPEAK == "off" or not text:
        return
    if SLT_SPEAK != "source" and translation and translation_lang == target:
        say, say_lang = translation, translation_lang
    elif SLT_SPEAK != "source" and translation and lang.tts_lang != target:
        say, say_lang = translation, translation_lang  # English: speak() translates it for a Bengali listener
    else:
        say, say_lang = text, lang.tts_lang  # the caption itself, e.g. Bangla signs for a Bengali listener
    last_said[origin] = (say, say_lang)
    speak(say, lang=say_lang, origin=origin, requester=requester)


# ==========================================
# 9. BACKGROUND WORKERS
# ==========================================
def hardware_metrics_worker():
    while system_is_running:
        try:
            temp, used_gb = "--", None
            if NVML_HANDLE is not None:
                try:
                    temp = pynvml.nvmlDeviceGetTemperature(NVML_HANDLE, pynvml.NVML_TEMPERATURE_GPU)
                    used_gb = pynvml.nvmlDeviceGetMemoryInfo(NVML_HANDLE).used / 1024 ** 3  # includes Whisper
                except Exception:
                    pass
            if used_gb is None and torch.cuda.is_available():
                used_gb = torch.cuda.memory_reserved() / 1024 ** 3
            ws_manager.broadcast_sync({
                "event": "system_metrics",
                "gpu_name": GPU_NAME,
                "vram_used": round(used_gb or 0.0, 1),
                "vram_total": round(GPU_TOTAL_GB, 1),
                "temperature": temp,
                "latency": last_first_audio_ms if last_first_audio_ms is not None else "--",
                # walking guidance: camera picture -> its voice (middle of the last few), see note_guide_timing
                "guide_latency": guide_latency_ms() if guide_timings else "--",
            })
        except Exception:
            pass
        time.sleep(1.0)


def audio_worker():
    global assistant_state, mic_available

    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 280
    recognizer.dynamic_energy_threshold = True
    recognizer.pause_threshold = PAUSE_THRESHOLD
    recognizer.non_speaking_duration = min(0.5, PAUSE_THRESHOLD)

    try:
        mic = sr.Microphone()
        if MIC_LISTENER == "sr":
            with mic as source:
                recognizer.adjust_for_ambient_noise(source, duration=1.2)
            print("[AUDIO] Microphone calibrated and active.")
        mic_available = True
    except Exception as e:
        print(f"[AUDIO ERROR] No microphone detected: {e}")
        mic_available = False
        ws_manager.broadcast_sync({"event": "mic_status", "available": False, "enabled": False})
        return

    # Spoken Bangla (Bangla chosen on the PC): Google's online recognizer, run next to Whisper so it
    # adds little delay. Whisper keeps listening for the English wake word and commands.
    bn_recognizer = sr.Recognizer()
    bn_recognizer.operation_timeout = 6
    bn_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bangla-stt")
    bn_note = {"at": 0.0}

    def recognize_bangla(audio_data):
        """Bangla text, "" when nothing was understood, None when the service can't be reached."""
        start = time.time()
        try:
            text = bn_recognizer.recognize_google(audio_data, language=BANGLA_STT)
        except sr.UnknownValueError:
            return ""
        except Exception as exc:
            if time.time() - bn_note["at"] > 60:
                bn_note["at"] = time.time()
                log_event("LANGUAGE", "Couldn't reach Bangla speech recognition (it needs internet), "
                                      f"so the microphone understands English only for now. ({type(exc).__name__})")
            return None
        print(f"[VOICE] Bangla recognition {int((time.time() - start) * 1000)} ms: {text!r}")
        return text.strip()

    def bangla_heard(bn_text, english_wake, idle):
        """Turn recognized Bangla into what the rest of the loop expects: an English command
        ("stop", "guide me", ...) or the Bangla question, with "hey argus" in front when it woke ARGUS."""
        woke, rest = argus_language.bangla_wake(bn_text)
        command = argus_language.bangla_command(bn_text)
        body = command or rest
        return (f"hey argus {body}" if idle and (woke or english_wake) else body).strip()

    def transcribe(audio_data):
        pcm = np.frombuffer(audio_data.get_raw_data(convert_rate=16000, convert_width=2), np.int16)
        segments, _ = audio_model.transcribe(
            pcm.astype(np.float32) / 32768.0, beam_size=2, best_of=1, language="en", vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 250}, condition_on_previous_text=False,
            temperature=0.0, no_speech_threshold=0.6, initial_prompt=WHISPER_PROMPT)
        kept = []
        for seg in segments:
            # Whisper invents text for noise or silence; those segments look unsure or "no speech".
            if seg.no_speech_prob > 0.5 or seg.avg_logprob < -1.0 or seg.compression_ratio > 2.4:
                print(f"[VOICE] Dropped unsure segment {seg.text.strip()!r} (no_speech={seg.no_speech_prob:.2f}, "
                      f"logprob={seg.avg_logprob:.2f})")
                continue
            kept.append(seg.text.strip())
        text = " ".join(kept).strip()
        if is_prompt_echo(text):
            print(f"[VOICE] Dropped {text!r}: Whisper repeated its own prompt (no one spoke)")
            return ""
        if is_bare_wake(text):
            # "Hey Argus" and nothing else is also what Whisper writes for a cough or a chair moving: its
            # hint is "Hey Argus." (a test showed "Hey Argus" on screen that nobody said). Heard again without
            # the hint, a real "Hey Argus" still sounds like Argus; noise doesn't.
            if not wake_heard_again(pcm, text):
                return ""
        return text

    def handle_stop_or_sleep(heard, overlapped=False):
        global assistant_state
        if is_found(heard):
            interrupt_tts()
            clear_pending_prompts()
            end_find("Great, you found it.")
            return True
        if is_guide_stop(heard):
            interrupt_tts()
            clear_pending_prompts()
            stop_guide("Okay, I stopped guiding.")
            return True
        if is_sleep_command(heard):
            stop_guide()
            interrupt_tts()
            clear_pending_prompts()
            assistant_state = "idle"
            set_status("idle")
            log_event("SYSTEM", "Going to sleep. Say 'Hey Argus' to wake me.")
            return True
        if is_stop_command(heard):
            if overlapped and argus_just_said_stop():
                print(f"[VOICE] Ignored {heard!r}: that was ARGUS's own warning, not you")
                return True
            # "Okay stop" silences the current sentence. Walking guidance keeps running
            # (say "stop guiding" or press Guide to end it).
            interrupt_tts()
            clear_pending_prompts()
            assistant_state = "active"
            set_status("listening")
            log_event("SYSTEM", "Stopped speaking. Listening.")
            return True
        return False

    phrases = None
    if MIC_LISTENER != "sr":
        # One microphone stream, open all the time, read in its own thread (argus_mic.py).
        phrases = queue.Queue(maxsize=4)
        hold_note = {"at": 0.0, "miss": 0.0}

        def user_talking(audible):
            # The user is speaking while ARGUS is quiet: no calm guidance line starts over them
            now = time.time()
            if guide["on"] and not audible and now - hold_note["at"] > 0.25:
                hold_note["at"] = now
                hold_guide(1.5)

        def near_miss(level, need):
            if time.time() - hold_note["miss"] > 60:
                hold_note["miss"] = time.time()
                log_event("AUDIO", f"Heard a sound just under the speech level ({level:.0f}, speech starts at "
                                   f"{need:.0f}). If that was you, speak a little closer to the microphone, or "
                                   "set ARGUS_MIC_SENSITIVITY=1.6 (more sensitive).")

        level_note = {"at": 0.0, "speech": False}

        def mic_level(level, in_phrase, start_level):
            # The dashboard's voice blob moves with the user's voice: about 12 updates a second while a
            # phrase is being heard, and one last "quiet" when it ends.
            now = time.time()
            if not in_phrase and not level_note["speech"]:
                return
            if in_phrase and now - level_note["at"] < 0.08:
                return
            level_note["at"], level_note["speech"] = now, in_phrase
            value = 0.0 if not in_phrase else min(1.0, level / max(start_level * 4.0, 1.0))
            ws_manager.broadcast_sync({"event": "mic_level", "level": round(value, 3), "speech": in_phrase},
                                      dashboards_only=True)

        argus_mic.MicListener(
            sr.Microphone, phrases, enabled=lambda: mic_enabled, audible=argus_audible, on_level=mic_level,
            max_phrase_s=lambda: (GUIDE_MAX_PHRASE_S if guide["on"] else
                                  6.0 if assistant_state == "idle" else MAX_PHRASE_S),
            segmenter_kw=dict(sensitivity=MIC_SENSITIVITY, fixed=MIC_THRESHOLD, pause_s=PAUSE_THRESHOLD,
                              on_start=user_talking, on_buffer=user_talking, on_near_miss=near_miss),
            busy=pc_busy).start()

    while system_is_running:
        try:
            if not mic_enabled:
                time.sleep(0.2)
                continue

            if phrases is not None:
                try:
                    phrase, rate, width = phrases.get(timeout=0.5)
                except queue.Empty:
                    continue
                if not mic_enabled or time.time() - phrase.end > 15:
                    continue  # (switched off meanwhile, or understanding fell far behind)
                # quiet speech is made louder for the recognizers
                audio = sr.AudioData(argus_mic.louder(phrase.frames, width), rate, width)
                clip_s = phrase.speech_end - phrase.start
                phrase_start, speech_end = phrase.start, phrase.speech_end
                # Was ARGUS's voice playing while the user spoke? (exactly: a question right after ARGUS's
                # line is not "said over ARGUS")
                overlapped = phrase.during_audio
                busy_end = phrase.busy  # ARGUS was answering or about to speak when the phrase ended
                print(f"[AUDIO] Phrase {clip_s:.1f} s, loudest {phrase.peak:.0f}"
                      f"{', over ARGUS' + chr(39) + 's voice' if phrase.during_audio else ''}")
            else:
                if ECHO_GUARD_S > 0 and not pc_busy() and time.time() - last_tts_end < ECHO_GUARD_S:
                    time.sleep(0.02)  # optional pause for loudspeaker setups (0 by default)
                    continue

                # The mic is always open, also while ARGUS is talking, so you can interrupt at any time.
                idle = assistant_state == "idle"
                try:
                    with mic as source:
                        audio = recognizer.listen(source, timeout=8.0 if not idle else 2.0,
                                                  phrase_time_limit=MAX_PHRASE_S if not idle else 6.0)
                except sr.WaitTimeoutError:
                    continue
                now = time.time()
                speech_end = now - PAUSE_THRESHOLD
                # When did this phrase start? (the clip runs from the first sound to the end of the pause)
                clip_s = len(audio.frame_data) / float(audio.sample_rate * audio.sample_width)
                phrase_start = now - clip_s
                # Was ARGUS talking at any point while this phrase was spoken?
                overlapped = pc_busy() or last_tts_end >= phrase_start
                busy_end = overlapped

            stt_start = time.time()
            bangla = BANGLA_STT != "off" and reply_language("pc") == "bn"
            bn_future = None
            if bangla and assistant_state != "idle" and (not overlapped or clip_s <= (8.0 if guide["on"] else 3.0)):
                # Awake: every phrase may be Bangla. While ARGUS talks only short phrases ("থামো") are sent
                # (while guiding ARGUS talks nearly all the time, so questions up to 8 s too).
                bn_future = bn_pool.submit(recognize_bangla, audio)
            heard = transcribe(audio)
            if bangla:
                english_wake = assistant_state == "idle" and bool(heard) and detect_wake_call(heard)[0]
                if english_wake and not overlapped:
                    bn_future = bn_pool.submit(recognize_bangla, audio)  # "Hey Argus" + a Bangla question
                elif (assistant_state == "idle" and not overlapped and heard and clip_s <= 4.0
                      and normalize_command_text(heard).split()[:1] in (["hey"], ["hi"], ["he"], ["hay"], ["ok"],
                                                                         ["okay"], ["hello"], ["a"], ["eh"])):
                    # "Hey ..." that Whisper couldn't place, e.g. "হেই আগাস" heard as "Hey, I guess":
                    # the Bangla recognizer gets a look too, and find_wake() checks its spelling.
                    bn_future = bn_pool.submit(recognize_bangla, audio)
                bn_text = None
                if bn_future is not None:
                    try:
                        bn_text = bn_future.result(timeout=8)
                    except Exception:
                        bn_text = None
                if bn_text:
                    english_command = heard and (is_stop_command(heard) or is_sleep_command(heard) or
                                                 is_guide_stop(heard))
                    english_question = (heard and assistant_state != "idle" and question_over_argus(heard)
                                        and not question_over_argus(bn_text)
                                        and not argus_language.bangla_command(bn_text))
                    if not english_command and not english_question:
                        # (English "okay stop" and an English question, "what car?", stay as they are)
                        heard = bangla_heard(bn_text, english_wake, assistant_state == "idle")
                elif bn_text == "" and not english_wake and heard and not (
                        is_stop_command(heard) or is_sleep_command(heard) or is_guide_stop(heard)):
                    heard = ""  # Google heard no speech: Whisper's English guess at Bangla sounds is noise
            stt_ms = int((time.time() - stt_start) * 1000)
            if not heard:
                continue
            print(f"[VOICE] Heard {heard!r} ({stt_ms} ms, state={assistant_state}"
                  f"{', while ARGUS was talking' if overlapped else ''})")

            if handle_stop_or_sleep(heard, overlapped):
                continue

            if is_own_echo(heard):
                print(f"[VOICE] Ignored (sounds like ARGUS's own reply): {heard!r}")
                continue
            if overlapped and (BARGE_IN != "all" or reply_language("pc") == "bn") and not question_over_argus(heard):
                # ARGUS_BARGE_IN=stop: only "stop" / "goodbye" interrupt. The same holds while ARGUS speaks
                # Bangla, unless the phrase asks something in words ARGUS didn't just say (a question).
                print(f"[VOICE] Not taken (said while ARGUS was talking, not a question): {heard!r}")
                continue

            if assistant_state == "idle":
                is_wake, remainder = detect_wake_call(heard)
                if (not is_wake and is_guide_start(heard) and len(normalize_command_text(heard).split()) >= 2
                        and not HELP_ONLY.match(command_text(heard))):
                    # "Guide me" starts guidance without "Hey Argus" first (a walk test said it to a sleeping
                    # ARGUS and nothing happened). Only the whole phrase counts, so talk nearby doesn't.
                    assistant_state = "active"
                    play_capture_chime()
                    log_event("SYSTEM", "Awake.")
                    start_guide("pc")
                    continue
                if not is_wake:
                    continue
                assistant_state = "active"
                play_capture_chime()
                set_status("listening")
                log_event("SYSTEM", "Awake.")
                if not remainder:
                    ws_manager.broadcast_sync({"event": "speech_recognized", "text": "Hey Argus"},
                                              dashboards_only=True)
                    continue
                heard = remainder
            else:
                # Awake already: "Hey Argus" in front of a question is not part of it, and "Hey Argus" alone gets
                # a short "yes" (a test's "Hey Argus." went to the model, which answered "There are people sitting on").
                again, rest = detect_wake_call(heard)
                if again:
                    if not rest:
                        ws_manager.broadcast_sync({"event": "speech_recognized", "text": "Hey Argus"},
                                                  dashboards_only=True)
                        acknowledge_wake("pc")
                        continue
                    heard = rest

            if is_hallucination(heard):
                continue

            if pc_busy() and same_question_again("pc", heard):
                print(f"[VOICE] Same question again while it is still being answered: carrying on. ({heard!r})")
                log_event("SYSTEM", "Still working on that question.")
                continue
            if (overlapped or busy_end) and pc_busy() and (not guide["on"] or user_asks(heard)):
                # You spoke over ARGUS: stop the current answer and take the new question.
                interrupt_tts()
                clear_pending_prompts()
                log_event("SYSTEM", "Interrupted. Answering your new question.")

            play_capture_chime()
            ws_manager.broadcast_sync({"event": "speech_recognized", "text": sanitize_transcription_for_ui(heard)},
                                      dashboards_only=True)
            voice_language = parse_language_command(heard)
            if voice_language:
                interrupt_tts()
                clear_pending_prompts()
                set_language(voice_language, "pc")
                continue
            voice_mode, mode_opts = parse_mode_command(heard)
            if voice_mode:
                interrupt_tts()
                clear_pending_prompts()
                apply_mode_command(voice_mode, mode_opts, "pc")
                continue
            if is_guide_start(heard):
                start_guide("pc")
                continue
            if is_repeat_command(heard):
                repeat_last("pc")
                continue
            if guide["on"]:
                if not user_asks(heard):
                    print(f"[VOICE] Guiding: not a question, not answered: {heard!r}")
                    continue
                hold_guide(3.0)  # the answer first; guidance goes on after it
            mode = ws_manager.pc_mode if ws_manager.pc_mode != "slt" else "live"
            ask_model(PromptRequest(heard, "pc", None, mode, ocr=False,
                                           t0=speech_end, stt_ms=stt_ms))
        except Exception as e:
            print(f"[AUDIO WORKER ERROR] {type(e).__name__}: {e}")
            time.sleep(0.2)


def acknowledge_wake(origin="pc"):
    """'Yes, I'm listening.' (জি, বলুন।) after a bare Hey Argus while awake, or the Wake button."""
    interrupt_tts()
    if guide["on"]:
        hold_guide(CONVO_HOLD_S + 2.0)  # room for the question that follows
    play_capture_chime()
    speak(WAKE_REPLY, origin=origin, rate=ASSIST_TTS_RATE)


WAKE_REPLY = "Yes, I'm listening."


def set_awake(on, how="Wake button"):
    """The Wake button: wake ARGUS (as if "Hey Argus" was heard) or put it to sleep (as if "goodbye")."""
    global assistant_state
    if on:
        assistant_state = "active"
        set_status("listening")
        log_event("SYSTEM", f"Awake ({how}). Listening.")
        threading.Thread(target=acknowledge_wake, name="wake-reply", daemon=True).start()
    else:
        stop_guide()
        interrupt_tts()
        clear_pending_prompts()
        assistant_state = "idle"
        set_status("idle")
        log_event("SYSTEM", f"Asleep ({how}). Press Wake or say 'Hey Argus'.")


def llm_worker():
    while system_is_running:
        req = prompt_queue.get()
        try:
            process_prompt(req)
        except Exception:
            traceback.print_exc()
            if not req.guide:
                answer_with_error(req, "Sorry, something went wrong while answering.")
        finally:
            if req.guide:
                with guide_lock:
                    guide["in_flight"] = False
                    guide["last_done"] = time.time()
            if not pc_busy():
                set_status("listening" if assistant_state == "active" else "idle")


def screen_stream_worker():
    """Live preview of the PC screen for the dashboard (the model always gets the full frame)."""
    while system_is_running:
        if ws_manager.pc_mode == "screen" and ws_manager.has_dashboard():
            frame = screen_camera.get_latest_frame()
            if frame is not None:
                _screen_latest.update(frame=frame, at=time.time())
                preview = cv2.resize(frame, (960, int(960 * frame.shape[0] / frame.shape[1])))
                ok, buffer = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
                if ok:
                    ws_manager.broadcast_sync({
                        "event": "screen_frame",
                        "image_data": "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii"),
                    }, dashboards_only=True)
        time.sleep(0.1)


for target in (pc_synth_worker, pc_play_worker, phone_tts_worker, audio_worker, llm_worker,
               screen_stream_worker, hardware_metrics_worker, guide_worker):
    threading.Thread(target=target, daemon=True).start()
ARGUS_BUILD = "2026-12-14 showcase build 3"
print(f"[SYSTEM] ARGUS server {ARGUS_BUILD}")
print("[VOICE] PC wake word: 'Hey Argus' | Stop: 'Okay stop' | Sleep: 'Goodbye' | OCR: 'Read this' "
      "| Walking guide: 'Guide me' / 'Stop guiding' | Repeat: 'Say that again' "
      "| Modes: 'Switch to assistive / live / screen / sign mode'")


# ==========================================
# 10. ROUTES & WEBSOCKET
# ==========================================
@app.get("/")
async def serve_dashboard():
    html_path = os.path.join(BASE_DIR, "new.html")
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(content="<h1>new.html not found. Keep it next to allnew.py.</h1>", status_code=500)


# The dashboard's own files (its fonts): served from src/assets, so the app looks the same with no internet.
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
_ASSET_TYPES = {".woff2": "font/woff2", ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon",
                ".txt": "text/plain; charset=utf-8"}


@app.get("/assets/{name:path}")
async def serve_asset(name: str):
    root = os.path.realpath(ASSETS_DIR)
    path = os.path.realpath(os.path.join(root, name))
    kind = _ASSET_TYPES.get(os.path.splitext(path)[1].lower())
    if not kind or not path.startswith(root + os.sep) or not os.path.isfile(path):
        return Response(status_code=404)
    with open(path, "rb") as f:
        data = f.read()
    return Response(content=data, media_type=kind, headers={"Cache-Control": "max-age=86400"})


@app.get("/connect/info")
async def connect_info():
    """What the dashboard's Connect phone panel shows: this PC's addresses, the pairing link, phones."""
    info = argus_connect.connect_info(SERVER_PORT)
    info["phones"] = ws_manager.phones()
    return info


@app.get("/connect/qr.svg")
async def connect_qr():
    svg = argus_connect.qr_svg(argus_connect.connect_info(SERVER_PORT)["link"])
    if svg is None:
        return Response(status_code=404)
    return Response(content=svg, media_type="image/svg+xml", headers={"Cache-Control": "no-store"})


@app.get("/camera/list")
async def camera_list():
    """The PC's cameras, for choosing which one is the head-mount camera."""
    cams = await asyncio.to_thread(argus_cameras.list_cameras, 4,
                                   {head_camera.index} if head_camera.running else set())
    return {"cameras": cams, "head": head_camera.state()}


_view_cache = {}  # (source, width) -> (frame time, JPEG bytes): several viewers share one encode
_view_lock = threading.Lock()


def view_jpeg(source, w, frame, ts):
    with _view_lock:
        cached = _view_cache.get((source, w))
    if cached and cached[0] == ts:
        return cached[1]
    if frame.shape[1] > w:
        frame = cv2.resize(frame, (w, int(frame.shape[0] * w / frame.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if not ok:
        return None
    data = buf.tobytes()
    with _view_lock:
        _view_cache[(source, w)] = (ts, data)
    return data


@app.get("/camera/{source}.jpg")
async def camera_jpeg(source: str, w: int = 720, after: float = 0.0):
    """The newest picture from one camera (head, phone, pc, phone_screen), for live views on the phone
    and the dashboard. 204 when there is none.

    Smooth video: the reply carries X-Frame-Time. A viewer sends that back as ?after=... and the PC then
    answers the moment a newer picture exists (it waits up to a second), so every picture is shown once,
    as soon as it arrives, without the viewer having to guess when to ask."""
    if source not in ("head", "phone", "pc", "phone_screen"):
        return Response(status_code=404)
    if source == "head" and not head_camera.wanted:
        head_camera.set_wanted(True)  # somebody is looking: open it; update_cameras closes it again later
        threading.Timer(10.0, update_cameras).start()
    deadline = time.time() + (1.0 if after else 0.0)
    while True:
        with camera_frames_lock:
            item = camera_frames.get(source)
        now = time.time()
        if item is not None and now - item[1] <= 5.0 and item[1] > after:
            break
        if now >= deadline:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        await asyncio.sleep(0.01)
    w = max(160, min(int(w), 1920))
    data = await asyncio.to_thread(view_jpeg, source, w, item[0], item[1])  # off the event loop
    if data is None:
        return Response(status_code=500)
    return Response(content=data, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store", "X-Frame-Time": repr(item[1])})


def hello_payload(client):
    return {
        "event": "hello",
        "server_name": argus_connect.pc_name(),
        "modes": list(MODES),
        "pc_mode": ws_manager.pc_mode,
        "mode": client.mode,
        "mic_enabled": mic_enabled,
        "mic_available": mic_available is not False,
        "gpu_name": GPU_NAME,
        "vram_total": round(GPU_TOTAL_GB, 1),
        "slt_available": argus_slt is not None,
        "slt_languages": argus_slt.language_list() if argus_slt else [],
        "max_image_px": MAX_IMAGE_PX,
        "ocr_max_px": OCR_MAX_PX,
        "build": ARGUS_BUILD,
        "model": MODEL_LABEL,
        "awake": assistant_state != "idle",
        "features": ["camera_source", "phone_screen", "language", "find", "audio_state", "obstacles",
                     "speech_audio", "user_speaking", "where_am_i", "echo_check", "scene", "guide_latency",
                     "people"],
        "camera": camera_state(client),
        "language": language_state(client),
    }


phone_stt = sr.Recognizer()
phone_stt.operation_timeout = 6
phone_stt_tasks = set()


phone_stt_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="phone-stt")

# Phone-side commands in English (the phone acts on them itself once the text comes back).
PHONE_EN_COMMAND = re.compile(
    r"^(?:please\s+)?(?:(?:turn|switch)\s+(?:on|off)\s+(?:the\s+)?(?:torch|flashlight|flash|light|camera)|"
    r"(?:torch|flashlight|flash|camera)\s+(?:on|off)|open\s+\w+(?:\s+\w+)?|read this|read it|what is this|"
    r"what is in front of me|whats in front of me|what am i looking at)$")


def english_command(text):
    """True when `text` is one of ARGUS's English commands (with or without "Hey Argus" in front)."""
    clean = normalize_command_text(text)
    woke, rest = detect_wake_call(clean)
    body = rest if woke else clean
    if not body:
        return False
    return bool(is_stop_command(body) or is_sleep_command(body) or parse_mode_command(body)[0]
                or is_guide_start(body) or is_guide_stop(body) or parse_language_command(body)
                or is_repeat_command(body) or FOUND_PATTERN.match(body) or parse_find_target(body)
                or PHONE_EN_COMMAND.match(body))


def _google_guesses(audio, language):
    """Google's guesses [(text, confidence)], best first; [] when it heard nothing; None when unreachable."""
    try:
        result = phone_stt.recognize_google(audio, language=language, show_all=True)
    except sr.UnknownValueError:
        return []
    except Exception as exc:
        print(f"[VOICE] Phone speech recognition ({language}) failed ({type(exc).__name__}: {exc}); "
              "it needs internet")
        return None
    if not isinstance(result, dict):
        return []
    out = []
    for i, alt in enumerate(result.get("alternative") or []):
        t = str(alt.get("transcript") or "").strip()
        if t:
            out.append((t, float(alt.get("confidence", 0.0) or 0.0) if i == 0 else 0.0))
    return out


def pick_phone_speech(bangla, english, apple):
    """Bangla or English, whichever the user spoke: a Bangla command, else an English command, else the
    language Google is clearly surer about, else Bangla. The phone's own commands count too ("টর্চ জ্বালাও")."""
    for t, _ in bangla:
        if argus_language.bangla_command(t) or argus_language.phone_device_command(t):
            return t
    for t in [x for x, _ in english] + [apple]:
        if t and (english_command(t) or argus_language.phone_device_command(t)):
            return t
    bn_top = bangla[0] if bangla else ("", 0.0)
    en_top = english[0] if english else ("", 0.0)
    if en_top[0] and en_top[1] >= 0.8 and en_top[1] >= bn_top[1] + 0.15:
        return en_top[0]
    return bn_top[0] or en_top[0] or apple


def recognize_phone_speech(pcm, rate, english, language):
    """Speech recorded on a phone that can't recognize Bangla itself (iPhones have no Bangla recognizer)
    -> text. Google recognizes it in Bangla and in English at the same time, so the user can speak either.
    The phone's own English guess is used when Google heard nothing or can't be reached. "Hey Argus" comes
    back as "Hey Argus" whatever Google made of it (it writes it as হেয়ার গাছ, "hair tree")."""
    apple = (english or "").strip()
    bangla, eng = [], []
    if len(pcm) >= int(rate * 2 * 0.3):
        start = time.time()
        audio = sr.AudioData(pcm, rate, 2)
        bn_job = phone_stt_pool.submit(_google_guesses, audio, language)
        en_job = phone_stt_pool.submit(_google_guesses, audio, "en-US")
        bangla, eng = bn_job.result() or [], en_job.result() or []
        print(f"[VOICE] Phone speech {int((time.time() - start) * 1000)} ms: Bangla {bangla[:2]!r} | "
              f"English {eng[:1]!r} | phone heard {apple!r}")
    text = pick_phone_speech(bangla, eng, apple)
    if not text:
        return apple
    woke, rest = argus_language.bangla_wake(text)
    if woke:
        return ("Hey Argus " + rest).strip()
    if any(argus_language.find_wake(t)[0] for t in [apple] + [x for x, _ in eng]):
        words = text.split()
        if words and len(words) > 1 and argus_language.to_latin(words[0]).startswith(("hey", "hei", "he", "hi", "hay")) \
                and len(argus_language.to_latin(words[0])) <= 6:
            words = words[1:]  # what is left of a garbled "Hey" (হেয়ার)
        text = "Hey Argus " + " ".join(words)
    return text


async def answer_phone_speech(ws, data):
    try:
        pcm = base64.b64decode(data.get("audio") or "")
    except Exception:
        pcm = b""
    try:
        rate = int(data.get("rate") or 16000)
    except (TypeError, ValueError):
        rate = 16000
    pcm = pcm[:rate * 2 * 20]  # 20 s at most
    text = await asyncio.to_thread(recognize_phone_speech, pcm, rate, str(data.get("text") or ""),
                                   str(data.get("language") or BANGLA_STT))
    try:
        await ws.send_text(json.dumps({"event": "speech_text", "id": data.get("id"), "text": text}))
    except Exception:
        pass  # the phone went away


async def handle_message(client, data):
    global mic_enabled
    event = data.get("event")
    ws = client.ws
    if data.get("client") == "phone_screen" and client.kind != "phone_screen":
        client.kind = "phone_screen"  # the iPhone's screen-sharing extension: it only sends screen_frame
        client.name = str(data.get("device") or "Phone")[:40]
        log_event("SYSTEM", f"{client.name} is sharing its screen")
        broadcast_camera_state()
    elif (data.get("origin") == "phone" or data.get("client") == "phone") and client.kind not in ("phone", "phone_screen"):
        client.kind = "phone"  # first message from a phone app (older apps never send a hello)
        client.name = str(data.get("device") or "Phone")[:40]
        client.platform = str(data.get("platform") or "")[:16]
        log_event("SYSTEM", f"{client.name} connected")
        ws_manager.announce_phones(f"{client.name} connected")
        if ws_manager.pc_camera_back_to_phone and ws_manager.pc_camera == "pc":
            ws_manager.pc_camera, ws_manager.pc_camera_back_to_phone = "phone", False
            log_event("CAMERA", f"{client.name} is back: the PC app uses its camera again.")
            update_cameras()
            broadcast_camera_state()

    if event == "hello":
        client.audio_queue = "audio_queue" in (data.get("features") or [])
        if client.kind == "phone":
            client.mode = normalize_mode(data.get("mode")) or "live"
            ws_manager.announce_phones()
            if argus_language.normalize_language(data.get("language")):
                set_language(data.get("language"), "phone", client, announce=False)
        if client.kind == "phone_screen":
            return
        await ws.send_text(json.dumps(hello_payload(client)))
        update_cameras()

    elif event == "set_mode":
        mode = normalize_mode(data.get("mode"))
        if mode is None:
            await ws.send_text(json.dumps({"event": "perception_log", "engine": "SYSTEM",
                                           "text": f"Unknown mode {data.get('mode')!r}."}))
            return
        if client.mode != mode:
            forget_conversation("phone" if client.kind == "phone" else "pc")
        client.mode = mode
        with guide_lock:
            guide_origin, guide_on = guide["origin"], guide["on"]
        if guide_on and mode != "assistive" and guide_origin == ("phone" if client.kind == "phone" else "pc"):
            stop_guide()
        if client.kind == "dashboard":
            ws_manager.pc_mode = mode
            for other in list(ws_manager.clients.values()):  # every dashboard follows the PC mode
                if other.kind == "dashboard":
                    other.mode = mode
                    if mode != "slt":
                        stop_slt(other)
            ws_manager.broadcast_sync({"event": "mode_changed", "mode": mode}, dashboards_only=True)
        else:
            ws_manager.send_to_sync(ws, {"event": "mode_changed", "mode": mode})
            ws_manager.announce_phones()
        if mode == "slt":
            start_slt(client, data.get("language", "de"))
        else:
            stop_slt(client)
        update_cameras()
        print(f"[SYSTEM] {client.kind.capitalize()} mode -> {mode.upper()}")

    elif event == "set_camera":
        # Phone: {"source": "phone"|"head", "facing": "back"|"front"}.
        # Dashboard: {"source": "pc"|"head"|"phone"} for the PC app and the PC microphone.
        source = str(data.get("source") or "")
        if client.kind == "phone" and source in ("phone", "head"):
            client.camera = source
            client.facing = "front" if data.get("facing") == "front" else "back"
            print(f"[CAMERA] {client.name or 'Phone'} uses the "
                  f"{'head-mount' if source == 'head' else client.facing} camera")
        elif client.kind == "dashboard" and source in ("pc", "head", "phone"):
            ws_manager.pc_camera = source
            ws_manager.pc_camera_back_to_phone = False  # the user chose
            print(f"[CAMERA] PC app uses the {dict(pc='PC webcam', head='head-mount camera', phone='phone camera')[source]}")
        else:
            return
        update_cameras()
        broadcast_camera_state()

    elif event == "set_language":
        # {"language": "en"|"bn"}: the phone's own language, or the PC's when a dashboard sends it.
        # "quiet" (sent when an app reconnects with its saved choice) switches without announcing it.
        lang = argus_language.normalize_language(data.get("language"))
        if lang is None or client.kind not in ("phone", "dashboard"):
            return
        origin = "phone" if client.kind == "phone" else "pc"
        changed = device_language(origin, ws if origin == "phone" else None) != lang
        if changed and not data.get("quiet"):
            interrupt_tts()
        set_language(lang, origin, client, announce=changed and not data.get("quiet"), retry=not data.get("quiet"))

    elif event == "set_head_camera" and client.kind == "dashboard":
        index = data.get("index")
        await asyncio.to_thread(head_camera.choose, None if index in (None, "", "auto") else int(index))
        broadcast_camera_state()

    elif event == "screen_share" and client.kind == "phone":
        client.screen_sharing = bool(data.get("on"))
        log_event("SYSTEM", f"{client.name or 'Phone'} {'is sharing' if client.screen_sharing else 'stopped sharing'} its screen")
        broadcast_camera_state()

    elif event == "screen_frame" and client.kind in ("phone", "phone_screen"):
        frame = decode_image(data.get("image_data", ""))
        if frame is not None:
            store_camera_frame("phone_screen", frame)

    elif event == "speech_audio":
        # A phrase the phone heard but can't recognize in Bangla: recognize it here and send the text back.
        task = asyncio.create_task(answer_phone_speech(ws, data))
        phone_stt_tasks.add(task)
        task.add_done_callback(phone_stt_tasks.discard)

    elif event == "audio_state":
        # The phone is playing ARGUS's voice (or stopped): calm guidance updates wait until it is done.
        if client.speaking and not data.get("playing"):
            client.quiet_at = time.time()
        client.speaking = bool(data.get("playing"))
        client.speaking_at = time.time()

    elif event == "user_speaking":
        # The phone hears the user (words that are not ARGUS's own voice): calm guidance waits for them.
        with guide_lock:
            mine = guide["on"] and (client.kind != "phone" or guide["requester"] is ws)
        if mine:
            hold_guide()

    elif event == "app_state":
        pass  # the phone app came to the front or went to the background (informational)

    elif event == "set_mic":
        mic_enabled = bool(data.get("enabled", True))
        if not mic_enabled:
            interrupt_tts()
        ws_manager.broadcast_sync({"event": "mic_status", "available": True, "enabled": mic_enabled},
                                  dashboards_only=True)

    elif event in ("video_frame", "slt_frame"):
        frame = decode_image(data.get("image_data", ""))
        if frame is None:
            return
        if event == "slt_frame" and client.slt is None and client.mode == "slt":
            start_slt(client)
        ts = data.get("ts")
        # Each sign language session reads the camera its client chose (see slt_source).
        route_frame("phone" if client.kind == "phone" else "pc", frame,
                    ts / 1000.0 if isinstance(ts, (int, float)) else None)

    elif event == "slt_language":
        code = data.get("language", "de")
        langs = {l["code"]: l for l in (argus_slt.language_list() if argus_slt else [])}
        if code not in langs:
            return
        if not langs[code]["ready"]:
            await ws.send_text(json.dumps({"event": "slt_error", "text": (
                f"The {langs[code]['label']} sign model isn't ready yet. It turns on once its checkpoint is added.")}))
            return
        if client.slt:
            client.slt.set_language(code)
        await ws.send_text(json.dumps({"event": "slt_languages", "languages": list(langs.values()),
                                       "language": code}))

    elif event == "slt_control" and client.slt is not None:
        if data.get("action") == "translate":
            client.slt.translate_now()
        elif data.get("action") == "clear":
            client.slt.clear()

    elif event == "wake":  # the Wake button: {"event": "wake", "on": true|false}
        set_awake(bool(data.get("on", True)))

    elif event == "stop":
        if data.get("guide", False):  # {"event": "stop", "guide": true} also ends walking guidance
            stop_guide()
        interrupt_tts()
        clear_pending_prompts()

    elif event == "guide":  # Guide button: {"event": "guide", "on": true|false}
        if data.get("on"):
            interrupt_tts()
            clear_pending_prompts()
            start_guide("phone" if client.kind == "phone" else "pc", ws if client.kind == "phone" else None)
        else:
            stop_guide("Okay, I stopped guiding.")

    elif event == "user_prompt":
        text = (data.get("text") or "").strip()
        if not text:
            return
        heard = str(data.get("heard") or "")  # newer apps: "voice", "wake", "typed" or "button"
        if client.kind == "phone" and heard in ("voice", "") and \
                phone_heard_own_voice(client, text, strict=heard == ""):
            # ARGUS's own voice from the phone's loudspeaker, heard back as a "question": not taken, and
            # ARGUS doesn't stop talking for it.
            log_event("VOICE", f"Not taken (ARGUS's own voice heard back by the phone): {text}")
            await ws.send_text(json.dumps({"event": "echo_ignored", "text": text}))
            return
        if argus_language.has_bengali(text):
            text = argus_language.bangla_command(text) or text  # "পথ দেখাও" -> "guide me"
        mode = normalize_mode(data.get("mode")) or client.mode
        if mode == "slt":
            mode = "live"
        origin = "phone" if client.kind == "phone" else "pc"
        image = decode_image(data.get("image_data", ""))
        ocr = bool(data.get("ocr"))  # a "read this" question is detected again in _process_prompt
        print(f"[PROMPT] {origin} ({mode}{', OCR' if ocr else ''}): {text}")
        interrupt_tts()
        clear_pending_prompts()
        hold_guide(3.0)  # a guidance update must not slip in before the answer (then audio_state holds it)
        if is_repeat_command(text):
            repeat_last(origin, ws if origin == "phone" else None)
            return
        voice_language = parse_language_command(text)
        if voice_language:
            set_language(voice_language, origin, client)
            return
        voice_mode, mode_opts = parse_mode_command(text)
        if voice_mode:
            apply_mode_command(voice_mode, mode_opts, origin, ws if origin == "phone" else None, client)
            return
        if is_found(text):
            end_find("Great, you found it.")
            return
        if is_guide_start(text) or is_guide_stop(text):
            if is_guide_start(text):
                start_guide(origin, ws if origin == "phone" else None)
            else:
                stop_guide("Okay, I stopped guiding.")
            return
        if origin == "pc":  # show typed questions on every open dashboard
            ws_manager.broadcast_sync({"event": "speech_recognized", "text": text, "typed": True},
                                      dashboards_only=True)
        ask_model(PromptRequest(text, origin, ws if origin == "phone" else None, mode, ocr, image,
                                       stream_audio=origin == "pc" or client.audio_queue, heard=heard))

    # "trigger_lecture_evaluation" from older clients is ignored: Lecture mode was replaced by SLT.


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await ws_manager.connect(websocket)
    client = ws_manager.clients[websocket]
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            try:
                await handle_message(client, data)
            except Exception:
                traceback.print_exc()
    except WebSocketDisconnect:
        pass
    finally:
        ws_manager.disconnect(websocket)


if __name__ == "__main__":
    import uvicorn
    print(f"\n[SYSTEM] A.R.G.U.S. running at http://localhost:{SERVER_PORT}")
    uvicorn.run(app, host="0.0.0.0", port=SERVER_PORT, ws_max_size=32 * 1024 * 1024)
