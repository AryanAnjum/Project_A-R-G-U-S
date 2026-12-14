"""Text-to-speech for ARGUS.

Bangla (the default language) has ONE voice: an adult male voice that runs on this PC's processor, with or
without internet (models/voice/bn_male, about 115 MB; no graphics memory). There is no second Bangla voice
to switch to: a walk test heard the online voice and the offline one take turns, like two people talking.
    The voice is Coqui TTS's "bn/custom/vits-male" (Mobassir Hossen, comprehensive-bangla-tts, Apache 2.0),
    converted to ONNX for ARGUS and run with onnxruntime (installed with piper-tts). See
    models/voice/bn_male/README.txt.

English and German:
    piper  (default) runs on this PC, no internet needed. Voices are .onnx files
           from https://huggingface.co/rhasspy/piper-voices, downloaded once into
           models/piper/ on first use (or placed there by hand).
    edge   Microsoft Edge's online read-aloud voices through edge-tts. Needs
           internet and waits for the whole clip, so it is slower.
Pick one with ARGUS_TTS=piper|edge. If Piper is not installed or has no voice
for a language, ARGUS falls back to edge-tts for that reply and logs why.

synthesize() returns (audio_bytes, mime_type); the server plays the bytes on the
PC or sends them to the phone.
"""

import asyncio
import io
import json
import os
import re
import threading
import time
import unicodedata
import urllib.request
import wave

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA_ROOT = os.path.abspath(os.getenv("ARGUS_HOME", REPO_ROOT))
ENGINE = os.getenv("ARGUS_TTS", "piper").lower()
PIPER_DIR = os.getenv("ARGUS_PIPER_DIR", os.path.join(DATA_ROOT, "models", "piper"))
VOICE_BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

# language -> (piper voice name, edge-tts voice). Bangla has its own voice (below).
VOICES = {
    "en": (os.getenv("ARGUS_PIPER_VOICE_EN", "en_US-ryan-medium"), "en-US-GuyNeural"),
    "de": (os.getenv("ARGUS_PIPER_VOICE_DE", "de_DE-thorsten-medium"), "de-DE-ConradNeural"),
}
BN_VOICE_DIR = os.getenv("ARGUS_BN_VOICE_DIR", os.path.join(DATA_ROOT, "models", "voice", "bn_male"))
BN_THREADS = int(os.getenv("ARGUS_BN_VOICE_THREADS", "4"))

# allnew sets this to show a message on the dashboard (once), e.g. when the Bangla voice files are missing.
on_problem = None
_told = set()

_piper_voices = {}
_piper_lock = threading.Lock()
_piper_missing_reported = set()


def _tell_once(key, message):
    if key in _told:
        return
    _told.add(key)
    print(f"[TTS] {message}")
    if on_problem is not None:
        try:
            on_problem(message)
        except Exception:
            pass


def _voice_url(name):
    # en_US-ryan-medium -> en/en_US/ryan/medium/en_US-ryan-medium.onnx
    locale, speaker, quality = name.split("-", 2)
    return f"{VOICE_BASE_URL}/{locale.split('_')[0]}/{locale}/{speaker}/{quality}/{name}.onnx"


def _load_piper(lang):
    name = VOICES.get(lang, VOICES["en"])[0]
    if not name:
        return None
    with _piper_lock:
        if name in _piper_voices:
            return _piper_voices[name]
        from piper import PiperVoice  # pip install piper-tts
        path = os.path.join(PIPER_DIR, name + ".onnx")
        if not os.path.isfile(path) or not os.path.isfile(path + ".json"):
            os.makedirs(PIPER_DIR, exist_ok=True)
            url = _voice_url(name)
            print(f"[TTS] Downloading Piper voice {name} (one time)...")
            urllib.request.urlretrieve(url + ".json", path + ".json")
            urllib.request.urlretrieve(url, path)
        voice = PiperVoice.load(path)
        _piper_voices[name] = voice
        print(f"[TTS] Piper voice ready: {name}")
        return voice


def _rate_to_length_scale(rate):
    # edge-tts style "+12%" -> Piper length_scale (smaller is faster)
    try:
        pct = float(rate.strip().rstrip("%"))
    except (AttributeError, ValueError):
        return 1.0
    return max(0.5, min(2.0, 1.0 / (1.0 + pct / 100.0)))


def _piper_wav(voice, text, rate):
    buf = io.BytesIO()
    length_scale = _rate_to_length_scale(rate)
    with wave.open(buf, "wb") as wav:
        if hasattr(voice, "synthesize_wav"):  # piper-tts 1.3+
            try:
                from piper import SynthesisConfig
                voice.synthesize_wav(text, wav, syn_config=SynthesisConfig(length_scale=length_scale))
            except ImportError:
                voice.synthesize_wav(text, wav)
        else:  # piper-tts 1.2
            voice.synthesize(text, wav, length_scale=length_scale)
    return buf.getvalue()


def _edge_mp3(text, lang, rate):
    import edge_tts

    async def run():
        communicate = edge_tts.Communicate(text, VOICES.get(lang, VOICES["en"])[1], rate=rate)
        out = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                out.extend(chunk["data"])
        return bytes(out)

    return asyncio.run(run())


# ---- the Bangla voice ----------------------------------------------------------------------------------

MISSING_MSG = ("The Bangla voice is missing on this PC, so ARGUS speaks English. Copy the folder "
               "models\\voice\\bn_male from the ARGUS zip (or from the PC where Bangla speaks) into the ARGUS "
               "folder, then start ARGUS again.")

# Latin capitals in a Bangla sentence (PC, TV, AC) are read letter by letter; other Latin words are skipped
# (the voice only knows Bangla letters).
_LETTERS_BN = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                       ["এ", "বি", "সি", "ডি", "ই", "এফ", "জি", "এইচ", "আই", "জে", "কে", "এল", "এম", "এন", "ও",
                        "পি", "কিউ", "আর", "এস", "টি", "ইউ", "ভি", "ডাবলিউ", "এক্স", "ওয়াই", "জেড"]))
_WORDS_BN = {"argus": "আর্গাস", "hey": "হেই", "ok": "ওকে", "okay": "ওকে", "wifi": "ওয়াইফাই", "wi-fi": "ওয়াইফাই",
             "google": "গুগল", "taka": "টাকা", "zebra": "জেব্রা"}
_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z\-]*")
_SENTENCE_END = re.compile(r"(?<=[।!?])\s+")
_MAX_PIECE = 220  # characters per model call (longer text is said in pieces, with a short pause)


class _BanglaVoice:
    def __init__(self, folder):
        import onnxruntime as ort  # installed with piper-tts
        with open(os.path.join(folder, "voice.json"), encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.ids = {}
        with open(os.path.join(folder, "tokens.txt"), encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if line:
                    char, _, num = line.rpartition(" ")
                    self.ids[char if char else " "] = int(num)
        self.blank = self.ids["<BLNK>"]
        self.rate = int(self.cfg.get("sample_rate", 22050))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, BN_THREADS)
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(os.path.join(folder, self.cfg.get("model", "model.onnx")), opts,
                                            providers=["CPUExecutionProvider"])
        self.lock = threading.Lock()  # one sentence at a time (the processor is shared with the server)

    def prepare(self, text):
        """The text as the voice can read it: digits as words, Latin capitals letter by letter."""
        from argus_language import spell_numbers_bn
        text = unicodedata.normalize("NFC", text or "")
        text = spell_numbers_bn(text)

        def latin(m):
            word = m.group(0)
            if word.lower() in _WORDS_BN:
                return _WORDS_BN[word.lower()]
            if word.isupper() and len(word) <= 5:
                return " ".join(_LETTERS_BN[c] for c in word)
            return " "
        text = _LATIN_WORD.sub(latin, text)
        text = text.replace("॥", "।").replace(";", ",").replace(":", ",").replace("…", ",")
        text = " ".join(text.split())
        if text and text[-1] not in "।!?":
            text += "।"  # (it learned to end a sentence on the danda)
        return text

    def _ids(self, text):
        seq = [self.ids[c] for c in text if c in self.ids]
        if self.cfg.get("add_blank", True):
            out = [self.blank] * (2 * len(seq) + 1)
            out[1::2] = seq
            return out
        return seq

    def _run(self, text, length_scale):
        import numpy as np
        ids = self._ids(text)
        if not any("\u0985" <= c <= "\u09e3" for c in text):  # (Bangla letters, not just punctuation)
            raise ValueError("no Bangla text to speak")
        x = np.array([ids], dtype=np.int64)
        scales = np.array([self.cfg.get("noise_scale", 0.667), length_scale,
                           self.cfg.get("noise_scale_dp", 1.0)], dtype=np.float32)
        with self.lock:
            y = self.session.run(None, {"input": x, "input_lengths": np.array([x.shape[1]], dtype=np.int64),
                                        "scales": scales})[0]
        return y.reshape(-1).astype(np.float32)

    def wav(self, text, rate):
        import numpy as np
        text = self.prepare(text)
        length_scale = _rate_to_length_scale(rate) * float(self.cfg.get("length_scale", 1.0))
        pieces, cur = [], ""
        for part in _SENTENCE_END.split(text):
            if cur and len(cur) + len(part) > _MAX_PIECE:
                pieces.append(cur)
                cur = part
            else:
                cur = f"{cur} {part}".strip()
        if cur:
            pieces.append(cur)
        gap = np.zeros(int(0.18 * self.rate), dtype=np.float32)
        audio = []
        for piece in pieces:
            for chunk in [piece[i:i + _MAX_PIECE] for i in range(0, len(piece), _MAX_PIECE)]:
                try:
                    audio.append(_tidy(self._run(chunk, length_scale), self.rate))
                    audio.append(gap)
                except ValueError:
                    continue
        if not audio:
            raise ValueError("no Bangla text to speak")
        y = np.concatenate(audio[:-1])
        # the same loudness for every sentence (about -19 dBFS), never clipped
        rms = float(np.sqrt(np.mean(y[np.abs(y) > 0.02] ** 2))) if np.any(np.abs(y) > 0.02) else 0.0
        gain = 0.11 / rms if rms > 0 else 1.0
        peak = float(np.max(np.abs(y))) or 1.0
        gain = min(gain, 0.93 / peak, 4.0)
        pcm = (np.clip(y * gain, -1.0, 1.0) * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.rate)
            w.writeframes(pcm.tobytes())
        return buf.getvalue()


def _tidy(y, rate):
    """Silence trimmed (a little kept), and a 6 ms fade at both ends so a sentence never starts with a click."""
    import numpy as np
    loud = np.flatnonzero(np.abs(y) > 0.015)
    if loud.size:
        start = max(0, loud[0] - int(0.04 * rate))
        end = min(len(y), loud[-1] + int(0.10 * rate))
        y = y[start:end].copy()
    fade = min(len(y) // 2, int(0.006 * rate))
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]
    return y


class BanglaVoiceUnavailable(RuntimeError):
    """The Bangla voice cannot start on this PC (files missing, onnxruntime missing or broken). Unlike a
    sentence that failed once, every Bangla sentence would fail the same way, so ARGUS speaks English instead."""


_bn = {}
_bn_lock = threading.Lock()
BN_RETRY_S = 20.0  # a missing voice is looked for again this often (it may have been copied in meanwhile)
_BN_FILES = ("voice.json", "tokens.txt", "model.onnx")
VC_REDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"

# What the app shows about the Bangla voice: unknown (not tried yet), ready, missing, broken.
_bn_status = {"state": "unknown", "message": ""}
# allnew sets this to update the apps when the voice's state changes.
on_voice_change = None


def _set_bn_status(state, message=""):
    changed = (_bn_status["state"], _bn_status["message"]) != (state, message)
    _bn_status.update(state=state, message=message)
    if changed and on_voice_change is not None:
        try:
            on_voice_change(dict(_bn_status))
        except Exception as exc:
            print(f"[TTS] Voice state update failed ({type(exc).__name__}: {exc}).")


def bangla_voice_status():
    """{"state": unknown | ready | missing | broken, "message": what to do}. Never waits."""
    return dict(_bn_status)


def bangla_voice_broken():
    """True when the Bangla voice was tried and cannot start on this PC (so English is spoken instead)."""
    return _bn_status["state"] in ("missing", "broken")


def _bn_problem():
    """Why the Bangla voice cannot start, or None if its files are all there."""
    missing = [n for n in _BN_FILES if not os.path.isfile(os.path.join(BN_VOICE_DIR, n))]
    if missing:
        return "missing", f"{MISSING_MSG} (Looked in {BN_VOICE_DIR}; not found: {', '.join(missing)}.)"
    size = os.path.getsize(os.path.join(BN_VOICE_DIR, "model.onnx"))
    if size < 50 * 1024 * 1024:  # the real file is 114 MB: a copy that stopped part way
        return "broken", (f"The Bangla voice file model.onnx is only {size // (1024 * 1024)} MB (it should be "
                          f"about 109 MB), so it was not copied completely. Copy models\\voice\\bn_male again.")
    return None


def _bangla_voice():
    with _bn_lock:
        if "voice" in _bn:
            return _bn["voice"]
        failed = _bn.get("failed")
        if failed and time.time() - failed[0] < BN_RETRY_S:
            raise BanglaVoiceUnavailable(failed[1])
        problem = _bn_problem()
        if problem:
            state, message = problem
            _bn["failed"] = (time.time(), message)
            _tell_once(f"bn-{state}", message)
            _set_bn_status(state, message)
            raise BanglaVoiceUnavailable(message)
        start = time.time()
        try:
            _bn["voice"] = _BanglaVoice(BN_VOICE_DIR)
        except Exception as exc:
            if isinstance(exc, ImportError) and "dll" in str(exc).lower():
                key, message = "bn-dll", (
                    "onnxruntime is installed but Windows could not start it, so the Bangla voice cannot speak. "
                    f"Install the Microsoft Visual C++ Redistributable (x64) from {VC_REDIST_URL} and restart "
                    f"the PC. ({exc})")
            elif isinstance(exc, ImportError):
                key, message = "bn-ort", ("The Bangla voice needs onnxruntime. Close ARGUS, turn the venv on and "
                                          "run: pip install onnxruntime")
            else:
                key, message = "bn-load", (f"The Bangla voice could not load ({type(exc).__name__}: {exc}). Copy "
                                           "models\\voice\\bn_male again from the ARGUS zip.")
            _bn["failed"] = (time.time(), message)
            _tell_once(key, message)
            _set_bn_status("broken", message)
            raise BanglaVoiceUnavailable(message) from exc
        _bn.pop("failed", None)
        print(f"[TTS] Bangla voice ready ({_bn['voice'].cfg.get('name', 'bn_male')}, "
              f"{time.time() - start:.1f} s to load).")
        _set_bn_status("ready")
        return _bn["voice"]


def _bangla(text, rate):
    start = time.time()
    audio = _bangla_voice().wav(text, rate)
    print(f"[TTS] Bangla voice: {int((time.time() - start) * 1000)} ms")
    return audio, "audio/wav"


def prepare_bangla():
    """Called when Bengali is chosen: load the Bangla voice now, so the first sentence is not slowed by it."""
    try:
        _bangla_voice()
    except Exception as exc:
        print(f"[TTS] Bangla voice not ready ({type(exc).__name__}: {exc}).")


# Sentences ARGUS says again and again ("সামনের পথ পরিষ্কার।", "Torch on.", the same guidance while standing
# still) are made into sound once and kept in memory, so they play at once.
_AUDIO_CACHE = {}
_AUDIO_CACHE_MAX = 600
_audio_cache_lock = threading.Lock()
_live = [0]                   # sentences being made for someone right now (the warm-up waits for them)
_live_lock = threading.Lock()


def _remember(key, result):
    with _audio_cache_lock:
        _AUDIO_CACHE[key] = result
        while len(_AUDIO_CACHE) > _AUDIO_CACHE_MAX:
            _AUDIO_CACHE.pop(next(iter(_AUDIO_CACHE)))


def cached(text, lang="en", rate="+8%"):
    """The sound for a sentence if it was made before, else None."""
    key = (text, lang, rate)
    with _audio_cache_lock:
        hit = _AUDIO_CACHE.pop(key, None)
        if hit is not None:
            _AUDIO_CACHE[key] = hit  # most recently used last
        return hit


def synthesize(text, lang="en", rate="+8%", offline_ok=True):
    """Return (audio_bytes, mime_type) for text, or raise if it could not be spoken. (offline_ok is kept for
    older callers: Bangla has one voice, so there is nothing to switch to.)"""
    hit = cached(text, lang, rate)
    if hit is not None:
        return hit
    with _live_lock:
        _live[0] += 1
    try:
        result = _synthesize(text, lang, rate)
    finally:
        with _live_lock:
            _live[0] -= 1
    if len(text) <= 300:
        _remember((text, lang, rate), result)
    return result


_warm_lock = threading.Lock()


def warm(texts, lang="en", rate="+8%"):
    """Make the sentences said again and again ("থামুন!", "সামনে দেয়াল।") into sound in the background and
    keep them, so even the first warning starts at once. Waits while a sentence is being made for someone
    (it must not hold that up)."""
    def run():
        if not _warm_lock.acquire(blocking=False):
            return  # already warming
        made, start = 0, time.time()
        try:
            for text in texts:
                if cached(text, lang, rate) is not None:
                    continue
                while _live[0] > 0:
                    time.sleep(0.05)
                try:
                    synthesize(text, lang, rate)
                    made += 1
                except (FileNotFoundError, BanglaVoiceUnavailable):
                    return  # (said once on the dashboard)
                except Exception as exc:
                    print(f"[TTS] Could not prepare \"{text}\" ({type(exc).__name__}: {exc}).")
        finally:
            if made:
                print(f"[TTS] {made} guidance sentences made into sound in {time.time() - start:.0f} s.")
            _warm_lock.release()

    threading.Thread(target=run, daemon=True, name="tts-warm").start()


def _synthesize(text, lang, rate):
    if lang == "bn":
        return _bangla(text, rate)
    if ENGINE == "piper":
        try:
            voice = _load_piper(lang)
            if voice is not None:
                return _piper_wav(voice, text, rate), "audio/wav"
        except Exception as exc:
            key = (lang, type(exc).__name__)
            if key not in _piper_missing_reported:
                _piper_missing_reported.add(key)
                print(f"[TTS] Piper unavailable for '{lang}' ({type(exc).__name__}: {exc}); using edge-tts.")
    return _edge_mp3(text, lang, rate), "audio/mpeg"


def warm_up(lang="en"):
    """Load the voice at startup so the first reply isn't slowed by loading it."""
    if lang == "bn":
        try:
            _bangla_voice().wav("প্রস্তুত।", "+0%")  # the first sentence also sets up onnxruntime
        except Exception as exc:
            print(f"[TTS] Bangla voice not loaded ({type(exc).__name__}: {exc}).")
        return
    if ENGINE == "piper":
        try:
            voice = _load_piper(lang)
            if voice is not None:
                _piper_wav(voice, "Ready.", "+0%")  # first synthesis also initialises ONNX Runtime
        except Exception as exc:
            print(f"[TTS] Piper voice not loaded ({type(exc).__name__}: {exc}). Replies will use edge-tts.")
