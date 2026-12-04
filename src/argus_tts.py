"""Text-to-speech for ARGUS.

Engines:

    piper  (default) runs on this PC, no internet needed. Voices are .onnx files
           from https://huggingface.co/rhasspy/piper-voices, downloaded once into
           models/piper/ on first use (or placed there by hand).
    edge   Microsoft Edge's online read-aloud voices through edge-tts. Needs
           internet and waits for the whole clip, so it is slower.
    mms    Meta's MMS voice (facebook/mms-tts-ben), used for Bangla without
           internet. Runs on this PC through transformers, downloaded once.

Pick one with ARGUS_TTS=piper|edge. If Piper is not installed or has no voice
for a language, ARGUS falls back to edge-tts for that reply and logs why.

Bangla: Piper has no Bangla voice, so ARGUS_TTS_BN decides how Bangla is spoken:
    auto  (default) the online Edge voice, and the offline MMS voice when there
          is no internet,
    edge  the online voice only,
    mms   the offline voice only (nothing leaves this PC).

synthesize() returns (audio_bytes, mime_type); the server plays the bytes on the
PC or sends them to the phone.
"""

import asyncio
import hashlib
import io
import os
import threading
import time
import urllib.request
import wave

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA_ROOT = os.path.abspath(os.getenv("ARGUS_HOME", REPO_ROOT))
ENGINE = os.getenv("ARGUS_TTS", "piper").lower()
PIPER_DIR = os.getenv("ARGUS_PIPER_DIR", os.path.join(DATA_ROOT, "models", "piper"))
VOICE_BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

# language -> (piper voice name, edge-tts voice)
VOICES = {
    "en": (os.getenv("ARGUS_PIPER_VOICE_EN", "en_US-ryan-medium"), "en-US-GuyNeural"),
    "de": (os.getenv("ARGUS_PIPER_VOICE_DE", "de_DE-thorsten-medium"), "de-DE-ConradNeural"),
    # Piper has no Bangla voice yet: Bangla uses edge-tts when online and MMS when offline.
    "bn": (os.getenv("ARGUS_PIPER_VOICE_BN", ""), os.getenv("ARGUS_EDGE_VOICE_BN", "bn-BD-PradeepNeural")),
}
BN_ENGINE = os.getenv("ARGUS_TTS_BN", "auto").lower()   # auto | edge | mms
MMS_MODEL_BN = os.getenv("ARGUS_MMS_VOICE_BN", "facebook/mms-tts-ben")
MMS_DEVICE = os.getenv("ARGUS_MMS_DEVICE", "cpu").lower()  # the voice is small; the CPU keeps VRAM free

_piper_voices = {}
_piper_lock = threading.Lock()
_piper_missing_reported = set()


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


_mms = {}
_mms_lock = threading.Lock()
_edge_down_until = 0.0


_MMS_FILES = dict(required=["config.json", "vocab.json"], optional=["tokenizer_config.json", "special_tokens_map.json"],
                  weights=["model.safetensors", "pytorch_model.bin"])


def _mms_source():
    """Folder (or cached model id) of the offline Bangla voice. ARGUS downloads it into models/ itself,
    so it does not depend on the Hugging Face cache or on that library's offline mode."""
    if os.path.isdir(MMS_MODEL_BN):
        return MMS_MODEL_BN, {}
    from argus_language import fetch_model
    try:
        return fetch_model(MMS_MODEL_BN, **_MMS_FILES), {}
    except Exception as exc:
        print(f"[TTS] Could not download the offline Bangla voice ({type(exc).__name__}: {exc}).")
        return MMS_MODEL_BN, {"local_files_only": True}


def prepare_bangla():
    """Called when Bengali is chosen: fetch the offline Bangla voice while there is internet, so it is
    there when the internet is not. With ARGUS_TTS_BN=mms it is also loaded right away."""
    if VOICES["bn"][0] or BN_ENGINE == "edge":
        return
    try:
        if BN_ENGINE == "mms":
            _load_mms()
        elif not os.path.isdir(MMS_MODEL_BN):
            from argus_language import fetch_model
            fetch_model(MMS_MODEL_BN, **_MMS_FILES)
    except Exception as exc:
        print(f"[TTS] Offline Bangla voice not ready ({type(exc).__name__}: {exc}).")


def _load_mms():
    with _mms_lock:
        if "model" not in _mms:
            import torch
            from transformers import AutoTokenizer, VitsModel
            print(f"[TTS] Loading the offline Bangla voice {MMS_MODEL_BN} (one-time download, about 150 MB)...")
            source, extra = _mms_source()
            tok = AutoTokenizer.from_pretrained(source, **extra)
            if getattr(tok, "is_uroman", False):
                raise RuntimeError(f"{MMS_MODEL_BN} needs romanised text, which ARGUS does not produce")
            device = MMS_DEVICE if MMS_DEVICE != "cuda" or torch.cuda.is_available() else "cpu"
            model = VitsModel.from_pretrained(source, **extra).to(device).eval()
            _mms.update(model=model, tok=tok, device=device, torch=torch)
            print(f"[TTS] Offline Bangla voice ready ({device}).")
        return _mms


def _mms_wav(text, rate):
    """Bangla speech from MMS (VITS). It cannot read digits, so numbers are spelled out first."""
    import numpy as np
    from argus_language import spell_numbers_bn

    m = _load_mms()
    torch, model, tok = m["torch"], m["model"], m["tok"]
    inputs = tok(spell_numbers_bn(text), return_tensors="pt").to(m["device"])
    if inputs["input_ids"].shape[1] < 2:
        raise ValueError("no Bangla text to speak")
    with _mms_lock, torch.inference_mode():
        model.speaking_rate = 1.0 / _rate_to_length_scale(rate)
        wave_f = model(**inputs).waveform[0].float().cpu().numpy()
    peak = float(np.abs(wave_f).max()) or 1.0
    pcm = (wave_f / max(1.0, peak) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(model.config.sampling_rate))
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


# After the online voice fails because the internet is down, the offline voice is used directly for this
# long, then the online one is tried again. (It was two minutes, and one odd failure in a home test left
# ARGUS on the slow offline voice, 1.5-2.5 s a sentence, for the rest of the walk.)
EDGE_RETRY_S = float(os.getenv("ARGUS_TTS_EDGE_RETRY", "20"))
EDGE_TIMEOUT_S = float(os.getenv("ARGUS_TTS_EDGE_TIMEOUT", "6"))
_edge_failures = 0
# allnew sets this to show a message on the dashboard. Called once when Microsoft refuses this PC's edge-tts
# (HTTP 403: the edge-tts package is too old), because then every Bangla line uses the offline voice.
on_problem = None
_told = set()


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


REFUSED_MSG = ("The online Bangla voice is refused on this PC (edge-tts is too old), so ARGUS uses the "
               "offline voice. Close ARGUS, turn the venv on and run: pip install -U edge-tts")


def _refused(exc):
    """Microsoft refused the connection itself (an old edge-tts gets HTTP 403), not the internet."""
    text = f"{type(exc).__name__} {exc}"
    return "403" in text or "Handshake" in type(exc).__name__


def _edge_bn(text, rate):
    """The online Bangla voice, with a time limit (a stalled connection must not hold up a warning)."""
    import concurrent.futures
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(_edge_mp3, text, "bn", rate).result(timeout=EDGE_TIMEOUT_S)
    finally:
        pool.shutdown(wait=False)  # a stalled request finishes (or fails) on its own


def _bangla(text, rate, offline_ok=True):
    """Bangla: the online Edge voice first (it sounds better and is faster), the offline MMS voice when
    there is no internet. "No audio was received" is about that one sentence (the service sometimes
    refuses a text), so it is tried once more and only that sentence uses the offline voice. A network
    failure switches to the offline voice for EDGE_RETRY_S, then the online voice is tried again.
    offline_ok=False (calm walking guidance): no offline voice; raise instead, and the line is left out. A
    walk test heard a different voice for a few seconds in the middle of the guidance, again and again."""
    global _edge_down_until, _edge_failures
    start = time.time()
    if BN_ENGINE != "mms" and time.time() >= _edge_down_until:
        for attempt in (1, 2):
            try:
                audio = _edge_bn(text, rate)
                if audio:
                    _edge_failures = 0
                    print(f"[TTS] Bangla voice: online, {int((time.time() - start) * 1000)} ms")
                    return audio, "audio/mpeg"
                raise RuntimeError("the online voice returned no audio")
            except Exception as exc:
                if BN_ENGINE == "edge" and attempt == 2:
                    raise
                one_sentence = "NoAudioReceived" in type(exc).__name__ or "no audio" in str(exc).lower()
                if attempt == 1 and not _refused(exc):
                    # once more, on a new connection: it usually works the second time. (A walk test switched
                    # to the offline voice for 26 s after one stalled request, and the answer to "কি কালারের
                    # গাড়ি?" came in another voice.)
                    continue
                if not one_sentence:
                    _edge_failures += 1
                    _edge_down_until = time.time() + EDGE_RETRY_S * min(_edge_failures, 3)
                if _refused(exc):
                    _tell_once("refused", REFUSED_MSG)
                this_one = "this sentence uses the offline voice." if offline_ok else "this sentence is left out."
                print(f"[TTS] Online Bangla voice failed ({type(exc).__name__}: {exc}); "
                      + (this_one if one_sentence else
                         f"offline voice for {int(_edge_down_until - time.time())} s, then online again. "
                         "If this PC has internet, run: pip install -U edge-tts"))
                break
    if not offline_ok:
        raise RuntimeError("the online Bangla voice is not available now (left out, no other voice)")
    start = time.time()
    audio = _mms_wav(text, rate)
    print(f"[TTS] Bangla voice: offline, {int((time.time() - start) * 1000)} ms")
    return audio, "audio/wav"


# Sentences ARGUS says again and again ("সামনের পথ পরিষ্কার।", "Torch on.", the same guidance while standing
# still) are made into sound once: the online voice takes 1-3.5 s per sentence. Short Bangla sentences from
# the online voice are also kept on disk (models/voice_cache), so after the first run every walking-guidance
# line plays at once, in the same voice, with or without internet.
_AUDIO_CACHE = {}
_AUDIO_CACHE_MAX = 600
_audio_cache_lock = threading.Lock()
CACHE_DIR = os.getenv("ARGUS_VOICE_CACHE", os.path.join(DATA_ROOT, "models", "voice_cache"))
DISK_CACHE_MAX_CHARS = 60
_live = [0]                   # sentences being made for someone right now (the warm-up waits for them)
_live_lock = threading.Lock()


def _disk_path(text, lang, rate):
    voice = VOICES.get(lang, VOICES["en"])[1]
    digest = hashlib.sha1(f"{voice}|{rate}|{text}".encode("utf-8")).hexdigest()[:24]
    return os.path.join(CACHE_DIR, voice, digest + ".mp3")


def _disk_get(text, lang, rate):
    if lang != "bn" or VOICES["bn"][0] or len(text) > DISK_CACHE_MAX_CHARS:
        return None
    try:
        with open(_disk_path(text, lang, rate), "rb") as f:
            data = f.read()
        return (data, "audio/mpeg") if data else None
    except OSError:
        return None


def _disk_put(text, lang, rate, result):
    audio, mime = result
    if lang != "bn" or VOICES["bn"][0] or mime != "audio/mpeg" or not audio or len(text) > DISK_CACHE_MAX_CHARS:
        return  # only the online voice's Bangla (the offline voice is a different voice)
    path = _disk_path(text, lang, rate)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            f.write(audio)
        os.replace(tmp, path)
    except OSError as exc:
        print(f"[TTS] Could not keep the voice on disk ({type(exc).__name__}: {exc}).")


def _remember(key, result):
    with _audio_cache_lock:
        _AUDIO_CACHE[key] = result
        while len(_AUDIO_CACHE) > _AUDIO_CACHE_MAX:
            _AUDIO_CACHE.pop(next(iter(_AUDIO_CACHE)))


def cached(text, lang="en", rate="+8%"):
    """The sound for a sentence if it was made before (in memory or on disk), else None."""
    key = (text, lang, rate)
    with _audio_cache_lock:
        hit = _AUDIO_CACHE.pop(key, None)
        if hit is not None:
            _AUDIO_CACHE[key] = hit  # most recently used last
            return hit
    hit = _disk_get(text, lang, rate)
    if hit is not None:
        _remember(key, hit)
    return hit


def synthesize(text, lang="en", rate="+8%", offline_ok=True):
    """Return (audio_bytes, mime_type) for text, or raise if no engine could speak it. offline_ok=False: no
    offline Bangla voice for this sentence (raise instead)."""
    hit = cached(text, lang, rate)
    if hit is not None:
        return hit
    with _live_lock:
        _live[0] += 1
    try:
        result = _synthesize(text, lang, rate, offline_ok)
    finally:
        with _live_lock:
            _live[0] -= 1
    if len(text) <= 300 and (lang != "bn" or result[1] == "audio/mpeg" or VOICES["bn"][0]):
        _remember((text, lang, rate), result)  # (the offline voice's Bangla isn't kept: next time, online)
        _disk_put(text, lang, rate, result)
    return result


_warm_lock = threading.Lock()


def warm(texts, lang="en", rate="+8%"):
    """Make the sentences said again and again ("থামুন!", "সামনে দেয়াল।") into sound in the background and
    keep them, so even the first warning starts at once. Sentences made before are read from disk. Waits
    while a sentence is being made for someone (it must not hold that up). A sentence the online voice
    refuses ("NoAudioReceived", it happens to single sentences) is tried once more and then skipped; no
    internet stops the warm-up (the sentences are made when said)."""
    def run():
        if not _warm_lock.acquire(blocking=False):
            return  # already warming
        made, skipped = 0, []
        in_a_row = 0
        try:
            for text in texts:
                if cached(text, lang, rate) is not None:
                    continue
                for attempt in (1, 2):
                    while _live[0] > 0:
                        time.sleep(0.1)
                    try:
                        if lang == "bn" and not VOICES["bn"][0]:
                            # online voice only: the offline one runs on the processor and would hold up
                            # the sentences being said right now, and it is a different voice
                            if BN_ENGINE == "mms" or time.time() < _edge_down_until:
                                return
                            audio = _edge_bn(text, rate)
                            if not audio:
                                raise RuntimeError("no audio")
                            result = audio, "audio/mpeg"
                            _remember((text, lang, rate), result)
                            _disk_put(text, lang, rate, result)
                        else:
                            synthesize(text, lang, rate)
                        made += 1
                        in_a_row = 0
                        break
                    except Exception as exc:
                        one_sentence = "NoAudioReceived" in type(exc).__name__ or "no audio" in str(exc).lower()
                        stalled = isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__
                        if not one_sentence and not stalled:
                            if _refused(exc):
                                _tell_once("refused", REFUSED_MSG)
                            print(f"[TTS] Could not prepare \"{text}\" ({type(exc).__name__}); later sentences "
                                  "are made when said.")
                            return
                        if attempt == 2:
                            skipped.append(text)
                            if stalled:
                                in_a_row += 1
                                if in_a_row >= 3:  # the connection is too slow now: made when said
                                    print("[TTS] The online voice is very slow now; later sentences are made "
                                          "when said.")
                                    return
                        continue
        finally:
            if made:
                print(f"[TTS] {made} guidance sentences made into sound and kept.")
            if skipped:
                print(f"[TTS] The online voice refused {len(skipped)} sentence(s), made when said: "
                      + " | ".join(skipped[:5]))
            _warm_lock.release()

    threading.Thread(target=run, daemon=True, name="tts-warm").start()


def _synthesize(text, lang, rate, offline_ok=True):
    if lang == "bn" and not VOICES["bn"][0]:
        return _bangla(text, rate, offline_ok)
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
    if lang == "bn" and not VOICES["bn"][0]:
        if BN_ENGINE == "mms":
            try:
                _mms_wav("প্রস্তুত।", "+0%")
            except Exception as exc:
                print(f"[TTS] Offline Bangla voice not loaded ({type(exc).__name__}: {exc}).")
        return
    if ENGINE == "piper":
        try:
            voice = _load_piper(lang)
            if voice is not None:
                _piper_wav(voice, "Ready.", "+0%")  # first synthesis also initialises ONNX Runtime
        except Exception as exc:
            print(f"[TTS] Piper voice not loaded ({type(exc).__name__}: {exc}). Replies will use edge-tts.")
