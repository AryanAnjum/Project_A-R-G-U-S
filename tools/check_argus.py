"""Checks one PC for everything ARGUS needs and says what to copy or install.

    Double-click CHECK_ARGUS.bat in the ARGUS folder
    (or, with the ARGUS venv on:  python tools/check_argus.py)

It looks at the ARGUS files, the Bangla voice (and plays a test sentence), the English voice, the AI models,
the Python packages, the speakers and microphone, the internet that Bangla listening needs, and the ARGUS_
settings of this PC. Nothing is changed or installed.

The list is also saved as ARGUS_check_<PC name>.txt and .json in the ARGUS folder. Copy the .json from a PC
where everything works into this PC's ARGUS folder and run the check again: it then also lists every item
that works there and not here.

    --quiet        do not play the Bangla test sentence
    --no-internet  skip the internet check
"""
import argparse
import glob
import hashlib
import importlib
import json
import os
import platform
import socket
import sys
import time

for _name in ("stdout", "stderr"):
    try:
        getattr(sys, _name).reconfigure(errors="backslashreplace")
    except Exception:
        pass

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "src")
DATA_ROOT = os.path.abspath(os.getenv("ARGUS_HOME", ROOT))
MODELS = os.path.join(DATA_ROOT, "models")
BUILD = "2026-12-14 showcase build 3"  # the build this checker came with
PC_NAME = os.getenv("COMPUTERNAME") or platform.node() or "this-PC"
WIN = sys.platform == "win32"
VC_REDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"

results = []  # dicts: status, section, name, detail, fix
_section = [""]
_lines = []


def out(text=""):
    print(text, flush=True)
    _lines.append(text)


def section(title):
    _section[0] = title
    out("")
    out(f"==== {title} ====")


def item(status, name, detail="", fix=""):
    """status: OK, WARN (works, but something is off) or MISS (ARGUS cannot do something)."""
    results.append({"status": status, "section": _section[0], "name": name, "detail": detail, "fix": fix})
    tag = {"OK": "[ OK ]", "WARN": "[WARN]", "MISS": "[MISS]"}[status]
    out(f"{tag} {name}" + (f": {detail}" if detail else ""))
    if fix and status != "OK":
        out(f"         FIX: {fix}")


def rel(path):
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:
        return path


def mb(path):
    return os.path.getsize(path) / (1024 * 1024)


def file_hash(path):
    """sha256 of a file; text files with Windows line ends hash the same as with Linux ones."""
    h = hashlib.sha256()
    text = os.path.splitext(path)[1].lower() in (".py", ".html", ".txt", ".json", ".bat", ".md", ".sh", ".css", ".js")
    with open(path, "rb") as f:
        if text:
            h.update(f.read().replace(b"\r\n", b"\n"))
        else:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


def read_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


# ---------------------------------------------------------------------------------------------------------
def check_files():
    section("1. ARGUS files")
    for name in ("src/allnew.py", "src/new.html", "src/argus_desktop.py", "ARGUS.bat"):
        path = os.path.join(ROOT, name)
        if os.path.isfile(path):
            item("OK", name)
        else:
            item("MISS", name, "not found", "Copy the whole ARGUS zip into this folder again.")
    import re
    server = re.search(r'ARGUS_BUILD = "([^"]+)"', read_text(os.path.join(SRC, "allnew.py")))
    dash = re.search(r'const DASHBOARD_BUILD = "([^"]+)"', read_text(os.path.join(SRC, "new.html")))
    server, dash = (server.group(1) if server else "unknown"), (dash.group(1) if dash else "unknown")
    if server == dash == BUILD:
        item("OK", "Build", server)
    else:
        item("WARN", "Build", f"server {server}, dashboard {dash}, this checker {BUILD}",
             "The PCs must run the same build: copy the newest ARGUS zip over this folder (Replace the files).")

    manifest_path = os.path.join(ROOT, "tools", "argus_manifest.json")
    try:
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        item("WARN", "File list", "tools/argus_manifest.json not found, so the files were not compared")
        return
    changed, missing = [], []
    for name, digest in sorted(manifest.get("files", {}).items()):
        if name.startswith("models/"):
            continue  # (the Bangla voice is checked below)
        path = os.path.join(ROOT, *name.split("/"))
        if not os.path.isfile(path):
            missing.append(name)
        elif file_hash(path) != digest:
            changed.append(name)
    total = len([n for n in manifest.get("files", {}) if not n.startswith("models/")])
    if not changed and not missing:
        item("OK", "Program files", f"all {total} files are exactly those of {manifest.get('build', BUILD)}")
    else:
        if missing:
            item("MISS", "Program files", "missing: " + ", ".join(missing),
                 "Copy the whole ARGUS zip over this folder again (Replace the files).")
        if changed:
            item("WARN", "Program files", "different from the build: " + ", ".join(changed),
                 "These files are older or edited. Copy the whole ARGUS zip over this folder again.")


# ---------------------------------------------------------------------------------------------------------
def check_bangla_voice(quiet):
    section("2. Bangla voice (ARGUS speaks Bangla with it)")
    folder = os.path.abspath(os.getenv("ARGUS_BN_VOICE_DIR", os.path.join(MODELS, "voice", "bn_male")))
    copy_fix = (f"Copy the folder models\\voice\\bn_male (4 files, about 109 MB) from the ARGUS zip "
                f"ARGUS_PC_*_full.zip, or from the PC where Bangla speaks, to {folder}")
    missing = [n for n in ("voice.json", "tokens.txt", "model.onnx") if not os.path.isfile(os.path.join(folder, n))]
    model = os.path.join(folder, "model.onnx")
    ok_files = False
    if missing:
        item("MISS", "Bangla voice files", f"{', '.join(missing)} not in {rel(folder)}", copy_fix)
    elif mb(model) < 50:
        item("MISS", "Bangla voice files", f"model.onnx is only {mb(model):.0f} MB (should be about 109 MB)",
             "It was not copied completely. " + copy_fix)
    else:
        ok_files = True
        item("OK", "Bangla voice files", f"voice.json, tokens.txt, model.onnx {mb(model):.1f} MB in {rel(folder)}")
    try:
        import onnxruntime
        item("OK", "onnxruntime (runs the Bangla voice)", onnxruntime.__version__)
    except ImportError as exc:
        if "dll" in str(exc).lower():
            item("MISS", "onnxruntime (runs the Bangla voice)", f"installed but Windows cannot start it ({exc})",
                 f"Install the Microsoft Visual C++ Redistributable (x64) from {VC_REDIST_URL}, restart the PC.")
        else:
            item("MISS", "onnxruntime (runs the Bangla voice)", "not installed",
                 "With the ARGUS venv on:  pip install onnxruntime")
        return
    if not ok_files:
        return
    try:
        sys.path.insert(0, SRC)
        import argus_tts
        start = time.time()
        audio, _ = argus_tts.synthesize("আমি আর্গাস। বাংলা কণ্ঠ ঠিক আছে।", "bn", "+0%")
        ms = int((time.time() - start) * 1000)
        wav = os.path.join(ROOT, "ARGUS_check_bangla.wav")
        with open(wav, "wb") as f:
            f.write(audio)
        item("OK", "Bangla voice speaks", f"a test sentence was made in {ms} ms ({rel(wav)})")
    except Exception as exc:
        item("MISS", "Bangla voice speaks", f"{type(exc).__name__}: {exc}", copy_fix)
        return
    if quiet:
        return
    try:
        import pygame
        pygame.mixer.init()
        sound = pygame.mixer.Sound(wav)
        out("         Playing it now: you should hear a man say in Bangla \"Ami ARGUS. Bangla kontho thik ache.\"")
        sound.play()
        time.sleep(sound.get_length() + 0.3)
        pygame.mixer.quit()
    except Exception as exc:
        item("WARN", "Playing the Bangla test sentence", f"{type(exc).__name__}: {exc}",
             "See section 6 (speakers).")


# ---------------------------------------------------------------------------------------------------------
def check_english_voice():
    section("3. English voice")
    piper_dir = os.path.abspath(os.getenv("ARGUS_PIPER_DIR", os.path.join(MODELS, "piper")))
    name = os.getenv("ARGUS_PIPER_VOICE_EN", "en_US-ryan-medium")
    try:
        importlib.import_module("piper")
        item("OK", "piper-tts (English voice on this PC)")
    except Exception as exc:
        item("WARN", "piper-tts (English voice on this PC)", f"{type(exc).__name__}: {exc}",
             "With the ARGUS venv on:  pip install piper-tts   (without it English needs internet: edge-tts)")
    path = os.path.join(piper_dir, name + ".onnx")
    if os.path.isfile(path) and os.path.isfile(path + ".json"):
        item("OK", f"English voice {name}", f"{mb(path):.0f} MB")
    else:
        item("WARN", f"English voice {name}", f"not in {rel(piper_dir)} yet",
             "It is downloaded the first time ARGUS starts with internet. Or copy the folder models\\piper "
             "from the PC where English speaks.")


# ---------------------------------------------------------------------------------------------------------
def hf_cached(repo):
    """Size in GB of a Hugging Face model in this PC's download cache, or None."""
    try:
        from huggingface_hub import scan_cache_dir
        for r in scan_cache_dir().repos:
            if r.repo_id == repo:
                return r.size_on_disk / 1024 ** 3
    except Exception:
        return None
    return None


def check_models():
    section("4. AI models")
    adapter = os.path.abspath(os.getenv("ARGUS_ADAPTER_PATH",
                                        os.path.join(DATA_ROOT, "argus_phased_adapters", "part_5_adapter")))
    weights = [p for p in glob.glob(os.path.join(adapter, "adapter_model.*"))]
    if os.path.isfile(os.path.join(adapter, "adapter_config.json")) and weights:
        item("OK", "ARGUS fine-tune (adapter)", f"{rel(adapter)}, {mb(weights[0]):.0f} MB")
    else:
        item("MISS", "ARGUS fine-tune (adapter)", f"no adapter_config.json + adapter_model in {rel(adapter)}",
             "Copy argus_phased_adapters\\part_5_adapter from the working PC (ARGUS does not start without it).")

    base = os.getenv("ARGUS_BASE_MODEL", "Qwen/Qwen2-VL-2B-Instruct")
    size = hf_cached(base)
    if os.path.isdir(base) or size:
        item("OK", f"Base model {base}", f"{size:.1f} GB downloaded" if size else base)
    else:
        item("WARN", f"Base model {base}", "not downloaded yet (about 4.5 GB)",
             "Downloaded the first time ARGUS starts: start it once with internet before the event.")

    whisper = os.getenv("ARGUS_WHISPER_MODEL", "small.en")
    repo = whisper if "/" in whisper else f"Systran/faster-whisper-{whisper}"
    size = hf_cached(repo)
    if os.path.isdir(whisper) or size:
        item("OK", f"Speech recognition (Whisper {whisper})", f"{size:.1f} GB downloaded" if size else whisper)
    else:
        item("WARN", f"Speech recognition (Whisper {whisper})", "not downloaded yet",
             "Downloaded the first time ARGUS starts: start it once with internet before the event.")

    optional = [
        (os.path.join(MODELS, "Depth-Anything-V2-Small-hf", ".complete"), "Depth model (walls and poles while guiding)",
         "Downloaded the first time guiding starts with internet."),
        (os.path.join(MODELS, os.getenv("ARGUS_OBSTACLE_MODEL", "yolo11s.pt")), "Obstacle detector (YOLO)",
         "With the ARGUS venv on:  python install_obstacles.py   then start ARGUS once with internet."),
        (os.getenv("ARGUS_HAND_MODEL", os.path.join(MODELS, "hand_landmarker.task")), "Finger counting model",
         "Downloaded the first time ARGUS starts with internet, or copy models\\hand_landmarker.task."),
        (os.path.join(MODELS, "nllb-200-distilled-600M", ".complete"), "Offline Bangla translation (NLLB backup)",
         "Only needed without internet; downloaded (2.5 GB) the first time online translation fails."),
    ]
    for path, label, fix in optional:
        if os.path.isfile(path):
            item("OK", label)
        else:
            item("WARN", label, "not here yet", fix)

    for code, label, names in (("bn", "Bangla sign language model", ["bansign_signer_pose_s0", "bansign_signer_s0",
                                                                       "bansign_sentence_pose_s0", "bansign_sentence_s0"]),
                               ("de", "German sign language model", ["ablation_pose_only",
                                                                       "ablation_small_decoder_s1"])):
        override = os.getenv(f"ARGUS_SLT_{code.upper()}_CKPT")
        folders = [override] if override else [os.path.join(DATA_ROOT, "runs", n, "best") for n in names]
        found = [f for f in folders if os.path.isfile(os.path.join(f, "model.pt"))]
        if found:
            item("OK", label, rel(found[0]))
        else:
            item("WARN", label, "no runs\\...\\best\\model.pt", "Sign mode needs it: copy the runs folder from "
                 "the working PC. Everything else works without it.")


# ---------------------------------------------------------------------------------------------------------
PACKAGES = [  # pip name, import name, needed (MISS) or optional (WARN), why
    ("transformers", "transformers", True, "the AI model"),
    ("peft", "peft", True, "the ARGUS fine-tune"),
    ("accelerate", "accelerate", True, "the AI model"),
    ("qwen-vl-utils", "qwen_vl_utils", True, "the AI model"),
    ("einops", "einops", True, "the AI model"),
    ("pillow", "PIL", True, "pictures"),
    ("numpy", "numpy", True, "everything"),
    ("opencv-python", "cv2", True, "cameras"),
    ("faster-whisper", "faster_whisper", True, "English listening"),
    ("SpeechRecognition", "speech_recognition", True, "Bangla listening"),
    ("pyaudio", "pyaudio", True, "the microphone"),
    ("onnxruntime", "onnxruntime", True, "the Bangla voice"),
    ("piper-tts", "piper", False, "the English voice offline"),
    ("edge-tts", "edge_tts", False, "the English voice online"),
    ("pygame", "pygame", True, "the speakers"),
    ("fastapi", "fastapi", True, "the server"),
    ("uvicorn", "uvicorn", True, "the server"),
    ("websockets", "websockets", True, "the phone connection"),
    ("segno", "segno", False, "the phone QR code"),
    ("zeroconf", "zeroconf", False, "phones finding this PC"),
    ("pywebview", "webview", True, "the ARGUS window"),
    ("mss", "mss", True, "Screen mode"),
    ("nvidia-ml-py", "pynvml", False, "GPU temperature"),
    ("mediapipe", "mediapipe", False, "finger counting and sign language"),
    ("sentencepiece", "sentencepiece", False, "sign language"),
    ("protobuf", "google.protobuf", False, "sign language"),
    ("huggingface_hub", "huggingface_hub", True, "downloading the models"),
] + ([("dxcam", "dxcam", False, "fast Screen mode"), ("pygrabber", "pygrabber", False, "camera names")] if WIN else []) \
  + [("ultralytics", "ultralytics", False, "fast obstacle warnings")]


def version_of(pip_name):
    from importlib.metadata import version
    for name in (pip_name, pip_name + "-headless", pip_name.replace("-python", "-contrib-python")):
        try:
            return version(name)
        except Exception:
            continue
    return "?"


def check_packages():
    section("5. Python packages")
    out(f"       Python {platform.python_version()} at {sys.executable}")
    try:
        import torch
        cuda = torch.cuda.is_available()
        if cuda:
            props = torch.cuda.get_device_properties(0)
            item("OK", "PyTorch with the graphics card", f"torch {torch.__version__}, {props.name}, "
                 f"{props.total_memory / 1024 ** 3:.0f} GB")
        else:
            item("MISS", "PyTorch with the graphics card", f"torch {torch.__version__} cannot use a GPU "
                 f"(CUDA build: {torch.version.cuda})",
                 "Reinstall the CUDA build:  pip install --force-reinstall torch --index-url "
                 "https://download.pytorch.org/whl/cu128   (then: python install_obstacles.py)")
    except Exception as exc:
        item("MISS", "PyTorch", f"{type(exc).__name__}: {exc}",
             "pip install torch --index-url https://download.pytorch.org/whl/cu128")
    for pip_name, module, needed, why in PACKAGES:
        if pip_name == "onnxruntime":
            continue  # (section 2)
        try:
            importlib.import_module(module)
        except Exception as exc:
            fix = ("python install_obstacles.py" if pip_name == "ultralytics"
                   else f"With the ARGUS venv on:  pip install {pip_name}")
            item("MISS" if needed else "WARN", f"{pip_name} ({why})", f"{type(exc).__name__}: {exc}"[:200], fix)
            continue
        ver = version_of(pip_name)
        if pip_name == "transformers" and ver != "4.56.1":
            item("WARN", f"{pip_name} ({why})", f"{ver}, ARGUS is tested with 4.56.1",
                 "pip install transformers==4.56.1")
        elif pip_name == "peft" and ver[:2] not in ("0.", "?"):
            item("WARN", f"{pip_name} ({why})", f"{ver}, needs a version below 1.0", 'pip install "peft<1.0"')
        elif pip_name == "edge-tts" and ver[:1].isdigit() and int(ver.split(".")[0]) < 7:
            item("WARN", f"{pip_name} ({why})", f"{ver} is refused by Microsoft", "pip install -U edge-tts")
        else:
            item("OK", f"{pip_name} ({why})", ver)


# ---------------------------------------------------------------------------------------------------------
def check_sound():
    section("6. Speakers and microphone")
    try:
        import pygame
        pygame.mixer.init()
        freq, _, channels = pygame.mixer.get_init()
        item("OK", "Speakers", f"sound works ({freq} Hz, {channels} channels)")
        pygame.mixer.quit()
    except ImportError as exc:
        item("MISS", "Speakers", f"{type(exc).__name__}: {exc}", "With the ARGUS venv on:  pip install pygame")
    except Exception as exc:
        item("MISS", "Speakers", f"{type(exc).__name__}: {exc}",
             "Plug in or turn on speakers/headphones and choose them as the Windows default output.")
    try:
        import pyaudio
        pa = pyaudio.PyAudio()
        inputs = [pa.get_device_info_by_index(i) for i in range(pa.get_device_count())
                  if pa.get_device_info_by_index(i).get("maxInputChannels", 0) > 0]
        try:
            default = pa.get_default_input_device_info().get("name", "?")
            item("OK", "Microphone", f"default: {default} ({len(inputs)} inputs)")
        except Exception:
            item("MISS", "Microphone", "no default microphone",
                 "Plug in the microphone and set it as the Windows default input (Sound settings).")
        pa.terminate()
    except ImportError as exc:
        item("MISS", "Microphone", f"{type(exc).__name__}: {exc}", "With the ARGUS venv on:  pip install pyaudio")
    except Exception as exc:
        item("MISS", "Microphone", f"{type(exc).__name__}: {exc}",
             "Plug in the microphone and set it as the Windows default input (Sound settings).")


# ---------------------------------------------------------------------------------------------------------
def reachable(host, port=443, timeout=4.0):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def check_internet():
    section("7. Internet (Bangla listening needs it)")
    for host, why in (("www.google.com", "Bangla speech recognition (Google)"),
                      ("translate.googleapis.com", "fast Bangla translation (Google Translate)"),
                      ("speech.platform.bing.com", "English online voice (edge-tts)")):
        if reachable(host):
            item("OK", why, f"{host} reachable")
        else:
            item("WARN", why, f"{host} not reachable",
                 "Connect this PC to the internet (Wi-Fi or phone hotspot). Without it ARGUS cannot understand "
                 "Bangla speech, and translation falls back to the slower offline model.")


# ---------------------------------------------------------------------------------------------------------
def check_settings():
    section("8. Settings on this PC")
    keys = sorted(k for k in os.environ if k.startswith(("ARGUS_", "HF_", "PYTORCH_", "CUDA_VISIBLE")))
    if not keys:
        out("       No ARGUS_ settings: everything uses the defaults.")
    for k in keys:
        out(f"       {k}={os.environ[k]}")
    out(f"       PC {PC_NAME} | {platform.platform()} | ARGUS folder {ROOT}")


# ---------------------------------------------------------------------------------------------------------
def compare_with_other_pcs(mine_path):
    others = [p for p in glob.glob(os.path.join(ROOT, "ARGUS_check_*.json")) if os.path.abspath(p) != mine_path]
    for path in others:
        try:
            with open(path, encoding="utf-8") as f:
                other = json.load(f)
        except (OSError, ValueError):
            continue
        mine = {(r["section"], r["name"]): r for r in results}
        diffs = [(o, mine.get((o["section"], o["name"]))) for o in other.get("results", [])
                 if o["status"] == "OK" and mine.get((o["section"], o["name"]), {}).get("status") != "OK"]
        section(f"Compared with {other.get('pc', os.path.basename(path))}")
        if not diffs:
            out(f"       Everything that works on {other.get('pc')} also works here.")
        for o, m in diffs:
            out(f"[DIFF] {o['name']}: works on {other.get('pc')} ({o['detail']}), here: "
                f"{(m or {}).get('detail') or 'not checked'}")
            if m and m.get("fix"):
                out(f"         FIX: {m['fix']}")


def make_manifest():
    """(For whoever builds an ARGUS zip.) Write tools/argus_manifest.json: the hash of every program file and of
    the Bangla voice, so check_argus can tell which files on a PC are missing or from another build."""
    names = []
    for folder, dirs, files in os.walk(SRC):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        names += [os.path.relpath(os.path.join(folder, f), ROOT).replace(os.sep, "/") for f in files
                  if not f.endswith(".pyc")]
    names += [n for n in ("ARGUS.bat", "CHECK_ARGUS.bat", "requirements.txt", "install_obstacles.py",
                          "tools/check_argus.py") if os.path.isfile(os.path.join(ROOT, n))]
    voice = os.path.join(MODELS, "voice", "bn_male")
    if os.path.isdir(voice):
        names += [f"models/voice/bn_male/{f}" for f in sorted(os.listdir(voice))]
    files = {n: file_hash(os.path.join(ROOT, *n.split("/"))) for n in sorted(set(names))}
    path = os.path.join(ROOT, "tools", "argus_manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"build": BUILD, "files": files}, f, indent=1)
    print(f"Wrote {rel(path)}: {len(files)} files of {BUILD}")


def main():
    parser = argparse.ArgumentParser(description="Check this PC for everything ARGUS needs.")
    parser.add_argument("--quiet", action="store_true", help="do not play the Bangla test sentence")
    parser.add_argument("--no-internet", action="store_true", help="skip the internet check")
    parser.add_argument("--make-manifest", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.make_manifest:
        make_manifest()
        return 0
    out(f"ARGUS check of PC {PC_NAME} ({time.strftime('%Y-%m-%d %H:%M')}), checker for {BUILD}")
    out(f"ARGUS folder: {ROOT}")
    for step in (check_files, lambda: check_bangla_voice(args.quiet), check_english_voice, check_models,
                 check_packages, check_sound, (lambda: None) if args.no_internet else check_internet,
                 check_settings):
        try:
            step()
        except Exception as exc:  # one broken check must not hide the others
            item("WARN", "The check itself", f"{type(exc).__name__}: {exc}")

    mine_json = os.path.abspath(os.path.join(ROOT, f"ARGUS_check_{PC_NAME}.json"))
    compare_with_other_pcs(mine_json)

    problems = [r for r in results if r["status"] == "MISS"]
    warnings = [r for r in results if r["status"] == "WARN"]
    section("Summary")
    if not problems:
        out("Nothing needed is missing." + (f" {len(warnings)} warning(s) above." if warnings else ""))
    else:
        out(f"{len(problems)} problem(s) to fix, most important first:")
        fixes = {}
        for r in problems:  # one line per fix ("pip install pygame" fixes the speakers and pygame)
            fixes.setdefault(r["fix"] or r["detail"], []).append(r["name"])
        for n, (fix, names) in enumerate(fixes.items(), 1):
            out(f"  {n}. {' + '.join(names)}: {fix}")
        if sum("pip install" in r["fix"] for r in problems) >= 3:
            out("  Easiest for the packages: turn the ARGUS venv on, go to the ARGUS folder and run")
            out("     pip install -r requirements.txt")
        if warnings:
            out(f"Also {len(warnings)} warning(s) above.")
    txt = os.path.join(ROOT, f"ARGUS_check_{PC_NAME}.txt")
    try:
        with open(txt, "w", encoding="utf-8") as f:
            f.write("\n".join(_lines) + "\n")
        with open(mine_json, "w", encoding="utf-8") as f:
            json.dump({"pc": PC_NAME, "build": BUILD, "time": time.strftime("%Y-%m-%d %H:%M"), "results": results},
                      f, indent=1)
        out("")
        out(f"Saved: {rel(txt)} and {rel(mine_json)}")
    except OSError as exc:
        out(f"(Could not save the report: {exc})")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
