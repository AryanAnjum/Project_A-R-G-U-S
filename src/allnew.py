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

import argus_cameras
import argus_connect
import argus_language
import argus_obstacles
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
# Reply length budget. Answers are streamed and spoken sentence by sentence, so a bigger budget
# doesn't delay the first words, it only lets a full answer finish instead of being cut short.
MAX_NEW_TOKENS = int(os.getenv("ARGUS_MAX_NEW_TOKENS", "384"))
OCR_MAX_NEW_TOKENS = int(os.getenv("ARGUS_OCR_MAX_NEW_TOKENS", "448"))
GUIDE_MAX_NEW_TOKENS = int(os.getenv("ARGUS_GUIDE_MAX_NEW_TOKENS", "48"))
# Voice speed, edge-tts style ("+0%" = normal, "-10%" = slower, "+10%" = faster).
TTS_RATE = os.getenv("ARGUS_TTS_RATE", "+0%")
ASSIST_TTS_RATE = os.getenv("ARGUS_ASSIST_TTS_RATE", TTS_RATE)
# Walking guidance: seconds between automatic updates while "guide me" is on.
GUIDE_INTERVAL_S = env_float("ARGUS_GUIDE_INTERVAL", 2.5)
# While nothing changes, repeat the left / ahead / right description at most this often (warnings are never held back).
GUIDE_REPEAT_S = env_float("ARGUS_GUIDE_REPEAT", 8.0)
# Walking questions and guidance compare the newest camera frame with one from about this many seconds
# earlier, so the model can tell what is coming closer. 0 turns the comparison off.
MOTION_GAP_S = env_float("ARGUS_MOTION_GAP", 0.0)  # off: two pictures confuse the 2B model
# Image size for each of those two frames (two images cost about twice the time of one).
GUIDE_IMAGE_PX = int(os.getenv("ARGUS_GUIDE_IMAGE_PX", "768"))
FRAME_MAX_AGE_S = env_float("ARGUS_FRAME_MAX_AGE", 3.0)

WHISPER_MODEL_NAME = os.getenv("ARGUS_WHISPER_MODEL", "small.en")
WHISPER_DEVICE = os.getenv("ARGUS_WHISPER_DEVICE", "cuda" if torch.cuda.is_available() else "cpu").lower()
WHISPER_COMPUTE_TYPE = os.getenv("ARGUS_WHISPER_COMPUTE_TYPE", "float16" if WHISPER_DEVICE == "cuda" else "int8")
# Seconds of silence that end a spoken question. Lower answers sooner but cuts you off when you
# pause to think mid-sentence; 1.0 lets you finish naturally. Try 0.6-0.8 if you speak in one go.
PAUSE_THRESHOLD = env_float("ARGUS_PAUSE_THRESHOLD", 1.0)
# Longest single question, in seconds.
MAX_PHRASE_S = env_float("ARGUS_MAX_PHRASE", 30.0)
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
            "translator": argus_language.translator.status()}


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
        speak(argus_language.SWITCHED[lang], lang=lang, origin=origin, requester=requester)


_translation_note = 0.0


def localize_speech(item):
    """Text and language to synthesize for a queued sentence. English sentences for a Bengali listener
    are translated here, in the voice thread, so the model keeps generating in the meantime."""
    global _translation_note
    if item.target != "bn" or item.lang == "bn" or not item.text:
        return item.text, item.lang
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
    try:
        return argus_tts.synthesize(text, lang, item.rate)
    except Exception as exc:
        if lang == item.lang:
            raise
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
vlm = PeftModel.from_pretrained(base_model, ADAPTER_PATH, adapter_name="argus_general")
if MERGE_ADAPTER:
    vlm = vlm.merge_and_unload()  # no per-layer adapter overhead at inference, no extra VRAM
    print("[SYSTEM] Adapter merged into backbone.")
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
    lines = [f'- {"Question" if r == "user" else "Your answer"}: "{t}"' for r, t in items]
    return CONTEXT_RULE + "\n" + "\n".join(lines) + "\n"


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
def play_beep(frequency=1800, duration=120):
    if winsound is None:
        return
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


# Interrupting bumps the epoch; audio from an older epoch is thrown away.
tts_epoch = 0
pc_synth_queue = queue.Queue()
pc_play_queue = queue.Queue(maxsize=4)
phone_tts_queue = queue.Queue()
tts_playing = threading.Event()  # set while PC speech is queued or playing
pc_generating = threading.Event()  # set while a PC reply is being generated
pending_pc_speech = 0
pending_pc_lock = threading.Lock()
last_tts_end = 0.0
last_tts_start = 0.0
recent_speech = deque(maxlen=30)  # (time, normalized text) of what ARGUS said, for the echo filter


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


def speak(text, req=None, lang="en", rate=TTS_RATE, seq=0, origin=None, requester=None):
    """Queue one sentence. PC replies play on this PC; phone replies are sent to the phone."""
    origin = origin or (req.origin if req else "pc")
    requester = requester if requester is not None else (req.requester if req else None)
    now = time.time()
    item = SpeechItem(text, lang, rate, req.id if req else None, origin, requester, seq, tts_epoch,
                      t0=req.t0 if req else now, queued=now, target=reply_language(origin, requester),
                      guide=bool(req and req.guide))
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


def clear_pending_prompts():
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
            if item.epoch == tts_epoch:
                pc_play_queue.put((item, audio, mime))
        except Exception as exc:
            print(f"[TTS ERROR] {type(exc).__name__}: {exc}")
            if item.req_id:
                latency.done(item.req_id, "audio")
            _pc_speech_done()


def pc_play_worker():
    global last_tts_start
    while system_is_running:
        item, audio, mime = pc_play_queue.get()
        if item.epoch != tts_epoch:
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
            pygame.mixer.music.play()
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


def phone_tts_worker():
    while system_is_running:
        item = phone_tts_queue.get()
        if item.epoch != tts_epoch:
            continue
        try:
            start = time.time()
            audio, mime = synthesize_item(item)
            item.synth_ms = int((time.time() - start) * 1000)
            sentence_timings.record(item, time.time(), None)
            ws_manager.send_to_sync(item.requester, {
                "event": "tts_audio", "mime_type": mime, "request_id": item.req_id, "seq": item.seq,
                "audio_base64": base64.b64encode(audio).decode("ascii")})
            if item.seq == 0 and item.req_id:
                latency.mark(item.req_id, "tts_synth_ms", value=int((time.time() - start) * 1000))
                latency.mark(item.req_id, "first_audio_ms")  # sent to the phone; playback starts on arrival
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


def is_hallucination(text):
    clean = normalize_command_text(text)
    return clean in WHISPER_HALLUCINATIONS or len(clean) < 2


ARGUS_PHONETIC_VARIANTS = r"argus|argas|argos|august|aragus|argis|arkus|ar\s+gus|our\s+guess|are\s+guess|artis"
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


def detect_wake_call(text):
    clean = normalize_command_text(text)
    if not clean:
        return False, ""
    match = re.match(rf"^(?:(?:{WAKE_PREFIXES})\s+)?(?:{ARGUS_PHONETIC_VARIANTS})(?:\s+|$)(.*)$", clean)
    if match:
        return True, " ".join(match.group(1).split())
    # Any other spelling that sounds like "Argus" (agus, augus, arigus, agas), also in Bangla letters
    woke, rest = argus_language.find_wake(text)
    return (True, rest) if woke else (False, "")


def is_own_echo(heard, window_s=30.0):
    """True if the mic most likely picked up ARGUS's own voice from the speakers."""
    clean = argus_language.normalize_bn(heard) if argus_language.has_bengali(heard) else normalize_command_text(heard)
    words = clean.split()
    if not words:
        return False
    now = time.time()
    recent = [text for t, text in list(recent_speech) if now - t <= window_s and text]
    if not recent:
        return False
    joined = " ".join(recent)
    if any(SequenceMatcher(None, clean, r).ratio() >= 0.6 for r in recent):
        return True
    if len(clean) >= 12 and SequenceMatcher(None, clean, joined).find_longest_match(
            0, len(clean), 0, len(joined)).size >= 0.6 * len(clean):
        return True
    spoken = set(joined.split())
    return len(words) >= 3 and sum(w in spoken for w in words) / len(words) >= 0.75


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
    r"^(?:(?:hey|ok|okay)\s+)?(?:argus\s+)?(?:please\s+)?(?:start\s+)?(?:guide me|guiding|guidance|"
    r"guide mode|help me walk|walk with me|navigate|navigation|start walking|i want to walk|"
    r"lets walk|let us walk)(?:\s+please)?$")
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
    clean = normalize_command_text(text)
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
    clean = normalize_command_text(text)
    clean = re.sub(rf"^(?:(?:hey|ok|okay)\s+)?(?:{ARGUS_PHONETIC_VARIANTS})\s+", "", clean)
    return argus_language.parse_language_command(clean)


FOUND_PATTERN = re.compile(r"^(?:(?:hey|ok|okay|yes)\s+)?(?:argus\s+)?(?:i\s+)?(?:found it|got it|have it|"
                           r"found|i have found it|ive found it|i can feel it|i touched it|thats it)(?:\s+thanks?)?"
                           r"(?:\s+(?:you|argus))?$")


def is_found(text):
    """'found it' / 'got it' while ARGUS is finding something."""
    with guide_lock:
        finding = guide["on"] and bool(guide["target"])
    return finding and bool(FOUND_PATTERN.match(normalize_command_text(text)))


def is_guide_start(text):
    return bool(GUIDE_START_PATTERN.match(normalize_command_text(text)))


def is_guide_stop(text):
    return bool(GUIDE_STOP_PATTERN.match(normalize_command_text(text)))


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
    "screen": ("You are A.R.G.U.S., a friendly copilot looking at the user's screen, talking casually like a "
               "friend on a call. " + LENGTH_RULE + " " + SPOKEN_STYLE + " " + NO_DIALOGUE),
    "live": ("You are A.R.G.U.S., a friendly companion looking through the user's camera, talking casually "
             "like on a video call. " + LENGTH_RULE + " " + SPOKEN_STYLE + " " + NO_DIALOGUE),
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
                + BLIND_USER +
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


def pick_frame(req):
    if req.image is not None:
        return req.image, "request"
    if req.mode == "screen":
        if req.origin == "phone":
            # The phone's Screen mode looks at the phone's own screen, never at a camera. While sharing is
            # on, an unchanged screen sends no new pictures, so the last one stays valid.
            return fresh_frame("phone_screen", None if phone_screen_shared() else FRAME_MAX_AGE_S), "phone_screen"
        frame = screen_camera.get_latest_frame()
        if frame is None:
            time.sleep(0.05)
            frame = screen_camera.get_latest_frame()
        return frame, "screen"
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
DARK_MESSAGE = "It is too dark for me to see. Turn on the room light, or say torch on."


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


class CancelCriteria(StoppingCriteria):
    def __call__(self, input_ids, scores, **kwargs):
        return cancel_generation.is_set()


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


def process_prompt(req: PromptRequest):
    if req.origin != "phone":
        pc_generating.set()
    try:
        _process_prompt(req)
    finally:
        pc_generating.clear()


def _process_prompt(req: PromptRequest):
    cancel_generation.clear()
    queue_ms = int((time.time() - req.t0) * 1000)
    bangla = not req.guide and argus_language.has_bengali(req.text)
    bangla_target = argus_language.bangla_find(req.text) if bangla and req.mode == "assistive" else None
    fixed = (f"Where is the {bangla_target}?" if bangla_target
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
    frame, source = pick_frame(req)
    if frame is None:
        msg = no_frame_message(req, source)
        if req.guide:
            stop_guide("I can't see the camera, so I stopped guiding. Turn the camera on and say guide me.")
            return
        answer_with_error(req, msg)
        return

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

    # "Where is the door?" in Assistive mode: find it and keep guiding the user to it (find_step)
    find_target = req.find or (parse_find_target(req.text) if req.mode == "assistive" and not req.guide else None)
    if find_target:
        find_step(req, frame, find_target)
        return

    assistive = req.mode == "assistive"
    task_kind = "guide" if req.guide else (assist_task(req.text) if assistive else None)
    currency = not req.guide and req.mode != "screen" and is_currency_question(req.text)
    medicine = task_kind == "medicine"
    asked_to_read = not req.guide and detect_ocr_intent(req.text)
    # Medicine labels always use the full-resolution image: the print is small and must be exact.
    ocr = not req.guide and (req.ocr or currency or asked_to_read or medicine)
    why = ("OCR button" if req.ocr else "money question" if currency else "medicine label" if medicine
           else "asked to read" if asked_to_read else "")
    if currency:
        prompt_key = "currency"
    elif assistive:
        # Reading a label in Assistive mode keeps the blind-user rules; "read this" alone uses the OCR prompt.
        prompt_key = task_kind if (task_kind in ("guide", "medicine") or not ocr) else "ocr"
    else:
        prompt_key = "ocr" if ocr else ("live" if req.mode == "slt" else req.mode)
    max_px = OCR_MAX_PX if ocr else MAX_IMAGE_PX
    system_prompt = SYSTEM_PROMPTS[prompt_key].replace("{today}", time.strftime("%d %B %Y"))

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
    if not req.guide:
        log_event("ROUTER", f"{req.mode}{f' ({prompt_key})' if assistive else ''} | "
                            f"{f'OCR ({why}) ' if ocr else ''}{pil_image.width}x{pil_image.height} from {source}")

    grounding = GROUNDING_RULES if len(images) == 1 else GROUNDING_RULES_TWO
    messages = [{"role": "user", "content": [
        *({"type": "image", "image": im} for im in images),
        {"type": "text", "text": (f"{system_prompt}\n\n{grounding}\n" if not req.guide else f"{system_prompt}\n") +
                                 ("" if req.guide else
                                  (recent_context(req.origin) if prompt_key in CONTEXT_PROMPTS else "") +
                                  f"Current user request: {task}\nRespond only to this request.")},
    ]}]
    if not req.guide:  # automatic guidance updates are not questions, so they are not timed
        latency.start(req, ocr=int(ocr), image_px=max(pil_image.size), queue_ms=queue_ms)
        set_status("thinking")
    if not req.guide:
        send_reply(req, {"event": "argus_reply_start", "id": req.id, "mode": req.mode, "ocr": ocr,
                         "route": prompt_key})

    rate = ASSIST_TTS_RATE if assistive else TTS_RATE
    with vlm_lock:
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt").to(vlm.device)
        streamer = TextIteratorStreamer(processor.tokenizer, skip_prompt=True, skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False)
        gen_kwargs = dict(**inputs, streamer=streamer, do_sample=False,
                          repetition_penalty=1.25 if req.guide else 1.1,
                          **({"no_repeat_ngram_size": 3} if req.guide else {}),
                          max_new_tokens=(GUIDE_MAX_NEW_TOKENS if req.guide else
                                          OCR_MAX_NEW_TOKENS if ocr else MAX_NEW_TOKENS),
                          stopping_criteria=StoppingCriteriaList([CancelCriteria()]))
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

        full, pending, seq, n_chunks = "", "", 0, 0
        for chunk in streamer:
            if n_chunks == 0:
                latency.mark(req.id, "first_token_ms")
            n_chunks += 1
            full += chunk
            if dialogue_cut(full) is not None:  # the model started writing a fake dialogue: stop there
                cancel_generation.set()
                pending += chunk
                break
            if not req.guide:
                send_reply(req, {"event": "argus_reply_delta", "id": req.id, "text": chunk})
            pending += chunk
            # speak each finished sentence while the rest is still being generated
            while True:
                m = SENTENCE_END.match(pending)
                if not m or not req.stream_audio:
                    break
                sentence = clean_reply(m.group(1))
                pending = pending[m.end():]
                if sentence and not cancel_generation.is_set():
                    if seq == 0:
                        latency.mark(req.id, "first_sentence_ms")
                    speak(sentence, req, rate=rate, seq=seq)
                    seq += 1
        worker.join()
        latency.mark(req.id, "generation_done_ms")
        latency.mark(req.id, "new_tokens", value=n_chunks)
        del inputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if gen_error:
        print("[VLM ERROR]", "".join(traceback.format_exception(gen_error[0])))
    interrupted = cancel_generation.is_set() and dialogue_cut(full) is None
    if interrupted:
        latency.finish(req.id)
        return

    if req.guide:
        finish_guide_update(req, full, rate)
        return
    answer = clean_reply(full)
    if is_bare_warning(answer):
        answer = ""  # a bare "stop" with no reason helps no one; ask again instead
        pending = ""
    if not answer:
        print(f"[VLM] Empty answer after cleanup. Raw model output: {full!r}")
    answer = answer or "Sorry, I didn't get a clear answer. Please ask me again."
    tail = clean_reply(pending)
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
    if origin == "pc":
        set_pc_mode("assistive")
    with guide_lock:
        guide.update(on=True, origin=origin, requester=requester, last_done=0.0, last_text="",
                     clear_said=0.0, in_flight=False, target="", resume_guide=False, dark_count=0)
    obstacle_watcher.start()
    log_event("GUIDE", "Walking guidance on.")
    _guide_status(True, origin, requester)
    if announce:
        speak("Guiding you. Hold the camera at chest height, pointing ahead. Say stop guiding when you arrive.",
              origin=origin, requester=requester, rate=ASSIST_TTS_RATE)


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


GUIDE_FIELD = re.compile(r"^\s*[-*]?\s*(LEFT|AHEAD|MIDDLE|CENTER|CENTRE|FRONT|RIGHT)\s*(?:SIDE)?\s*[:=-]\s*(.*)$",
                         re.IGNORECASE | re.MULTILINE)
# Things worth warning a blind walker about. People are left out on purpose: they see the user and make way.
HAZARD_WORDS = re.compile(
    r"\b(cars?|bus(?:es)?|trucks?|lorry|lorries|vans?|rickshaws?|cngs?|auto rickshaws?|motorbikes?|motorcycles?|"
    r"bikes?|bicycles?|scooters?|vehicles?|jeeps?|dogs?|cats?|cows?|goats?|animals?|horses?|tables?|chairs?|"
    r"benches?|stools?|shel(?:f|ves)|poles?|posts?|pillars?|columns?|trees?|tree trunk|walls?|stairs?|staircase|"
    r"steps?|kerb|curb|holes?|drains?|pothole|barriers?|fences?|bollards?|boxes?|bins?|dustbins?|"
    r"railings?|construction|ladder|bags?)\b", re.IGNORECASE)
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
    part = " ".join(part.split()[:GUIDE_PART_WORDS])
    if part[:1].isupper() and not part[:2].isupper():
        part = part[0].lower() + part[1:]
    return part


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


def parse_guidance(raw):
    fields = {}
    for key, val in GUIDE_FIELD.findall(raw or ""):
        key = key.upper()
        key = "AHEAD" if key in ("MIDDLE", "CENTER", "CENTRE", "FRONT") else key
        if key not in fields:
            fields[key] = _tidy(val)
    return fields if fields.get("AHEAD") or fields.get("LEFT") or fields.get("RIGHT") else None


def compose_guidance(fields, confirm=None):
    """Turn the model's left / ahead / right into what to say. Returns (text, urgent).

    The server, not the model, decides when to warn: only for hazard words straight ahead, never people,
    and every warning says what it is and which way to go around it. A door is not a hazard (it is where
    people walk through). `confirm(word)` is the obstacle detector's check: False means it sees no such
    thing in the path, so the model imagined it and there is no warning."""
    left, ahead, right = (fields.get(k, "") for k in ("LEFT", "AHEAD", "RIGHT"))
    h_left, h_ahead, h_right = hazards_in(left), hazards_in(ahead), hazards_in(right)
    if confirm is not None:
        unconfirmed = [h for h in h_ahead if confirm(h) is False]
        if unconfirmed:
            print(f"[GUIDE] The detector doesn't see {', '.join(unconfirmed)} ahead: no warning for it.")
        h_ahead = [h for h in h_ahead if h not in unconfirmed]
    road_left = bool(re.search(r"\b(road|street|traffic|lane)\b", left, re.IGNORECASE))
    road_right = bool(re.search(r"\b(road|street|traffic|lane)\b", right, re.IGNORECASE))

    def worth_saying(part):
        return bool(part) and not EMPTY_PART.search(part) and not BORING_PART.match(part)

    ahead_clear = not ahead or EMPTY_PART.search(ahead) or BORING_PART.match(ahead)
    # Short, and what is ahead first: a long sentence is still playing while the walker has moved on.
    scene = ["The way ahead is clear." if ahead_clear else f"Ahead, {ahead}."]
    if worth_saying(left):
        scene.append(f"On your left, {left}.")
    if worth_saying(right):
        scene.append(f"On your right, {right}.")

    if not h_ahead and CLOSED_DOOR.search(ahead or ""):
        word = "gate" if re.search(r"\bgate\b", ahead, re.IGNORECASE) else "door"
        if re.search(r"\b(?:handle|knob)", left or "", re.IGNORECASE):
            reach = "The handle is on your left."
        elif re.search(r"\b(?:handle|knob)", right or "", re.IGNORECASE):
            reach = "The handle is on your right."
        else:
            reach = "Reach out for the handle."
        return f"Careful! There is a closed {word} ahead of you. {reach}", True

    if h_ahead:
        thing = h_ahead[0]
        if VEHICLE_WORDS.search(thing) and re.search(r"\b(moving|coming|driving|approach)", ahead, re.IGNORECASE):
            how = "Stand still until it passes."
        else:
            left_ok = not h_left and not road_left
            right_ok = not h_right and not road_right
            if left_ok and (not right_ok or EMPTY_PART.search(left)):
                how = "Move a little to your left to go around it."
            elif right_ok:
                how = "Move a little to your right to go around it."
            else:
                how = "Slow down and stand still, I will check again."
        if how.startswith("Stand still until"):
            what = _a(thing)
            return f"Careful! {what[0].upper() + what[1:]} is coming toward you. {how}", True
        return f"Careful! There is {_a(thing)} ahead of you. {how}", True

    if road_left or road_right:
        scene.append(f"The road is on your {'left' if road_left else 'right'}, keep to the "
                     f"{'right' if road_left else 'left'}.")
    return " ".join(scene), False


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
# A calm description that took longer than this to make is about a place the walker has already left.
GUIDE_STALE_S = env_float("ARGUS_GUIDE_STALE", 5.0)
SPEECH_START_S = 3.0  # a guidance sentence takes up to this long to be made into speech and start playing


def guide_speech_slot(priority, now, text, calm_after_warning=8.0):
    """One guidance sentence at a time, so they don't cut each other off. Call with guide_lock held.
    priority: 3 "Stop." (about one step) or a vehicle coming, 2 other warnings, 1 calm descriptions and
    finding updates. A sentence may cut off one of lower priority, never one of the same or higher;
    warnings come at least GUIDE_WARN_GAP_S apart (unless more urgent), and calm talk waits a while after
    a warning. Returns True (and books the slot) when it may be said now."""
    talking = listener_talking(guide["origin"], guide["requester"])
    busy = now < guide.get("said_until", 0.0) and (talking or now - guide.get("said_at", 0.0) < SPEECH_START_S)
    if busy and priority <= guide.get("said_pri", 0):
        return False
    since_warning = now - guide.get("warn_at", 0.0)
    if priority >= 2:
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


def finish_guide_update(req, raw, rate):
    """Speak a guidance update: warnings at once (with the reason), the same calm description at most every
    GUIDE_REPEAT_S. The server decides when to say stop, so the model can't just repeat 'Stop'."""
    print("[GUIDE RAW] " + " | ".join(l.strip() for l in (raw or "").splitlines() if l.strip()))
    fields = parse_guidance(raw)
    if fields is not None:
        answer, urgent = compose_guidance(fields, obstacle_watcher.confirms)
    else:  # the model didn't answer in the pattern: say nothing rather than speak garbage
        answer, urgent = "", False
    now = time.time()
    clean = normalize_command_text(answer)
    with guide_lock:
        guide["in_flight"] = False
        guide["last_done"] = now
        if not guide["on"] or guide["target"] or not answer:
            return
        if not urgent and listener_talking(req.origin, req.requester):
            return  # still answering the user's question (or the last update): a calm update can wait
        if not urgent and now - req.t0 > GUIDE_STALE_S and now - guide["clear_said"] < 15.0:
            print(f"[GUIDE] Update took {now - req.t0:.1f} s: the walker has moved on, not said.")
            return
        similar = SequenceMatcher(None, clean, guide["last_text"]).ratio() > (0.95 if urgent else 0.6)
        hold = 12.0 if urgent else GUIDE_REPEAT_S  # the model's same warning at most every 12 s
        if similar and now - guide["clear_said"] < hold:
            return
        if not guide_speech_slot(2 if urgent else 1, now, answer):
            return
        guide["last_text"] = clean
        guide["clear_said"] = now  # time of the last spoken update
    announce_guidance(req, answer, urgent, rate)


def announce_guidance(req, answer, urgent, rate):
    """Say a guidance sentence (in the listener's language) and show it in the apps."""
    if urgent and req.origin == "pc":
        play_hazard_alert()  # beep first so the warning is noticed (the phone vibrates)
    say, say_lang = answer, "en"
    if reply_language(req.origin, req.requester) == "bn":
        bangla = argus_language.to_bangla(answer)
        if bangla:
            say, say_lang = bangla, "bn"
    with guide_lock:
        if req.guide and not guide["on"]:
            return  # guiding was stopped (or the phone left) while this was being translated
    speak(say, req, lang=say_lang, rate=rate, seq=0)
    remember(req.origin, "argus", answer)
    last_said[req.origin] = (say, say_lang)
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


def obstacle_warning(text, kind):
    """The detector saw something close in the path (or a vehicle coming): say it at once, unless ARGUS is
    still saying an equally urgent warning. Returns False when it wasn't said (the detector tries again)."""
    with guide_lock:
        if not guide["on"]:
            return True
        if not guide_speech_slot(3 if kind in ("stop", "vehicle") else 2, time.time(), text):
            return False
        origin, requester = guide["origin"], guide["requester"]
        guide["last_text"] = normalize_command_text(text)
        guide["clear_said"] = guide["detector_at"] = time.time()
    print(f"[OBSTACLES] {text}")
    req = PromptRequest(text, origin, requester, "assistive", stream_audio=False, guide=True)
    announce_guidance(req, text, True, ASSIST_TTS_RATE)
    return True


def on_obstacle_state(state):
    if state == "ready":
        log_event("GUIDE", "Fast obstacle warnings are on.")
    elif state == "missing":
        log_event("GUIDE", "Fast obstacle warnings are off: install them with  pip install ultralytics")


obstacle_watcher = argus_obstacles.ObstacleWatcher(obstacle_warning, argus_language.MODELS_DIR, on_obstacle_state)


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
    if steps is None:
        return ""
    if steps <= 1:
        return "within arm's reach"
    if steps <= 1.5:
        return "about one step away"
    n = int(round(steps))
    return f"about {['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'][min(n, 10)]} steps away"


def compose_find(target, found):
    """A parsed answer -> (sentence, reached). 'The door is a little to your right, about three steps away.'"""
    parts = [found["where"]]
    if found["height"] and found["height"] not in ("at chest height",):
        parts.append(found["height"])
    steps = _steps_phrase(found["steps"])
    if steps:
        parts.append(steps)
    sentence = f"The {target} is " + ", ".join(p for p in parts if p) + "."
    near = found["near"].lower().strip(" .")
    if near and len(near.split()) <= 6:
        if near.startswith(("on ", "next to ", "near ", "under ", "above ", "in ", "behind ", "beside ")):
            sentence += f" It is {near}."
        else:
            sentence += f" It is next to the {re.sub(r'^(?:the|a|an|my|your|some) ', '', near)}."
    reached = found["steps"] is not None and found["steps"] <= 1
    return sentence, reached


def find_instruction(where, reached):
    if reached:
        return "Reach out slowly, it is right in front of you."
    if where == "straight ahead":
        return "Walk slowly toward it, I will keep telling you."
    if "left" in where:
        return "Turn a little to your left, then walk slowly toward it."
    return "Turn a little to your right, then walk slowly toward it."


def start_find(origin, requester, target):
    now = time.time()
    with guide_lock:
        resume = guide["on"] and not guide["target"] and guide["origin"] == origin and \
            (origin != "phone" or guide["requester"] is requester)
        guide.update(on=True, origin=origin, requester=requester, target=target, target_since=now, misses=0,
                     seen=False, resume_guide=resume, last_done=now, in_flight=False, last_text="",
                     clear_said=0.0)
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
            size = max(det.x2 - det.x1, det.y2 - det.y1)
            steps = 1 if size >= 0.6 else 1.5 if size >= 0.35 else 2 if size >= 0.2 else 3.5 if size >= 0.1 else 5
            height = "on the floor" if det.y1 > 0.75 else "above your head" if det.y2 < 0.2 else ""
            return {"seen": True, "where": where, "height": height, "steps": steps, "near": "",
                    "detector": True}, sentence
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
    return parse_find_reply(raw), raw


def find_step(req, frame, target):
    """One look for `target`: the answer to the user's question, or an automatic update while finding."""
    found, _raw = locate_target(req, frame, target)
    now = time.time()
    rate = ASSIST_TTS_RATE
    if found and found["seen"]:
        sentence, reached = compose_find(target, found)
        answer = f"{sentence} {find_instruction(found['where'], reached)}"
    else:
        sentence, reached, answer = "", False, ""

    if not req.guide:  # the user's own question: always answered
        if not answer:
            answer = (f"I can't see the {target} yet. Turn slowly to your right, and I will tell you when I see it.")
        send_reply(req, {"event": "argus_reply_start", "id": req.id, "mode": req.mode, "ocr": False, "route": "find"})
        latency.start(req, ocr=0, image_px=MAX_IMAGE_PX, queue_ms=int((now - req.t0) * 1000))
        speak(answer, req, rate=rate, seq=0)
        send_reply(req, {"event": "argus_reply", "id": req.id, "text": answer, "mode": req.mode, "ocr": False,
                         "route": "find"})
        remember(req.origin, "user", req.text)
        remember(req.origin, "argus", answer)
        last_said[req.origin] = (answer, "en")
        log_event("FIND", answer)
        latency.done(req.id, "text")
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
            end_find(f"I couldn't find the {target} here. Try another room, or ask me again.", rate)
            return
        if seen_before and misses == 1:
            answer = f"I lost sight of the {target}. Turn slowly back."
        elif misses in (4, 9, 14):
            answer = f"Keep turning slowly. I still can't see the {target}."
        else:
            return
    if listener_talking(req.origin, req.requester):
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
        if origin == "pc" and tts_playing.is_set():
            continue  # wait until ARGUS has finished talking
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

    while system_is_running:
        try:
            if not mic_enabled:
                time.sleep(0.2)
                continue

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

            stt_start = time.time()
            bangla = BANGLA_STT != "off" and reply_language("pc") == "bn"
            bn_future = None
            if bangla and assistant_state != "idle" and (not overlapped or clip_s <= 3.0):
                # Awake: every phrase may be Bangla. While ARGUS talks only short phrases ("থামো") are sent.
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
                    if not english_command:  # English "okay stop" still works as it is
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
            if overlapped and (BARGE_IN != "all" or reply_language("pc") == "bn"):
                # ARGUS_BARGE_IN=stop: only "stop" / "goodbye" interrupt. The same holds while ARGUS speaks
                # Bangla: the echo filter compares English text, so it can't tell ARGUS's Bangla voice apart.
                continue

            if assistant_state == "idle":
                is_wake, remainder = detect_wake_call(heard)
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

            if is_hallucination(heard):
                continue

            if overlapped and pc_busy():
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
            mode = ws_manager.pc_mode if ws_manager.pc_mode != "slt" else "live"
            prompt_queue.put(PromptRequest(heard, "pc", None, mode, ocr=False,
                                           t0=speech_end, stt_ms=stt_ms))
        except Exception as e:
            print(f"[AUDIO WORKER ERROR] {type(e).__name__}: {e}")
            time.sleep(0.2)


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
ARGUS_BUILD = "2026-11-29 closed door build"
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
        "features": ["camera_source", "phone_screen", "language", "find", "audio_state", "obstacles",
                     "speech_audio"],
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
        client.speaking = bool(data.get("playing"))
        client.speaking_at = time.time()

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
        prompt_queue.put(PromptRequest(text, origin, ws if origin == "phone" else None, mode, ocr, image,
                                       stream_audio=origin == "pc" or client.audio_queue))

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
