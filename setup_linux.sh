#!/usr/bin/env bash
# A.R.G.U.S. server: one-time setup on Linux (made for the newest Ubuntu; Debian, Fedora and Arch work too).
#
#   bash setup_linux.sh          # asks before each optional step
#   bash setup_linux.sh --yes    # says yes to every optional step
#
# What it does:
#   1. installs the few system packages the server needs (asks for the sudo password)
#   2. checks the NVIDIA driver and picks the matching PyTorch build
#   3. makes the Python environment "venv" with Python 3.12, whatever Python the system has
#      (new Ubuntu ships 3.13+, which MediaPipe and some audio packages do not support yet)
#   4. installs PyTorch and requirements.txt, then checks that the GPU is usable
#   5. lists the model files you still have to copy from the Windows PC
#   6. optional: Tailscale (phones on other networks), firewall, no sleep, start with the PC
#
# Safe to run again: finished steps are skipped or repeated harmlessly.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT" || exit 1
PY_VERSION="${ARGUS_PYTHON:-3.12}"
VENV="${ARGUS_VENV:-$ROOT/venv}"
PORT="${ARGUS_PORT:-8000}"
ASSUME_YES=0
[ "${1:-}" = "--yes" ] || [ "${1:-}" = "-y" ] && ASSUME_YES=1

bold() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[33m[!] %s\033[0m\n' "$*"; }
fail() { printf '\033[31m[X] %s\033[0m\n' "$*"; exit 1; }
ask() {  # ask "question" -> 0 for yes
    [ "$ASSUME_YES" = 1 ] && return 0
    local reply
    read -r -p "$1 [Y/n] " reply
    [ -z "$reply" ] || [[ "$reply" =~ ^[Yy] ]]
}

[ -f "$ROOT/src/allnew.py" ] || fail "Run this from the Project_A-R-G-U-S folder (src/allnew.py not found)."
[ "$(id -u)" = 0 ] && fail "Run it as your normal user, not with sudo. It asks for the password itself."

# ---------------------------------------------------------------- 1. system packages
bold "1/6  System packages"
if command -v apt-get >/dev/null; then
    sudo apt-get update -q
    sudo apt-get install -y git curl build-essential portaudio19-dev pkg-config || fail "apt-get install failed."
    # OpenCV / MediaPipe libraries. Names changed in Ubuntu 24.04 (t64), so try both.
    sudo apt-get install -y libgl1 libegl1 libgles2 || true  # MediaPipe needs libGLESv2
    sudo apt-get install -y libglib2.0-0t64 2>/dev/null || sudo apt-get install -y libglib2.0-0 || true
elif command -v dnf >/dev/null; then
    sudo dnf install -y git curl gcc gcc-c++ make portaudio-devel mesa-libGL mesa-libEGL mesa-libGLES glib2 || fail "dnf install failed."
elif command -v pacman >/dev/null; then
    sudo pacman -S --needed --noconfirm git curl base-devel portaudio mesa libglvnd glib2 || fail "pacman failed."
else
    warn "Unknown package manager. Install by hand: git, curl, a C compiler, PortAudio headers, libGL, glib."
fi

# ---------------------------------------------------------------- 2. NVIDIA driver -> PyTorch build
bold "2/6  NVIDIA GPU"
TORCH_INDEX="${ARGUS_TORCH_INDEX:-}"
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    DRIVER_MAJOR="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)"
    if [ -z "$TORCH_INDEX" ]; then
        if [ "$DRIVER_MAJOR" -ge 570 ]; then
            TORCH_INDEX="https://download.pytorch.org/whl/cu128"
        elif [ "$DRIVER_MAJOR" -ge 525 ]; then
            TORCH_INDEX="https://download.pytorch.org/whl/cu126"
            warn "Driver $DRIVER_MAJOR is older than 570: using the CUDA 12.6 PyTorch build (fine for RTX 20/30/40)."
            warn "An RTX 50-series card needs driver 570+: sudo ubuntu-drivers install, then reboot."
        else
            fail "NVIDIA driver $DRIVER_MAJOR is too old. Run: sudo ubuntu-drivers install   then reboot and run this again."
        fi
    fi
else
    warn "nvidia-smi does not work, so the NVIDIA driver is missing or not loaded."
    warn "On Ubuntu: sudo ubuntu-drivers install   then reboot and run this script again."
    ask "Continue anyway (ARGUS would run on the CPU, far too slow for real use)?" || exit 1
    TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"
fi
echo "PyTorch build: $TORCH_INDEX"

# ---------------------------------------------------------------- 3. Python 3.12 environment
bold "3/6  Python $PY_VERSION environment in $VENV"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    echo "Installing uv (a fast Python installer that can also fetch Python $PY_VERSION)..."
    curl -LsSf https://astral.sh/uv/install.sh | sh || fail "Could not install uv."
    export PATH="$HOME/.local/bin:$PATH"
fi
if [ -x "$VENV/bin/python" ]; then
    HAVE="$("$VENV/bin/python" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null)"
    if [ "$HAVE" != "$PY_VERSION" ]; then
        warn "$VENV has Python $HAVE; moving it to ${VENV}.old-$HAVE and making a new one."
        mv "$VENV" "${VENV}.old-$HAVE-$(date +%s)"
    fi
fi
if [ ! -x "$VENV/bin/python" ]; then
    uv venv --seed --python "$PY_VERSION" "$VENV" || fail "Could not make the environment."
fi
PY="$VENV/bin/python"
"$PY" --version

# ---------------------------------------------------------------- 4. packages
bold "4/6  PyTorch and the ARGUS packages (several GB the first time)"
uv pip install --python "$PY" torch torchvision --index-url "$TORCH_INDEX" || fail "PyTorch install failed."
uv pip install --python "$PY" -r requirements.txt || fail "requirements.txt install failed (see the error above)."

# faster-whisper needs the cuDNN / cuBLAS that came with PyTorch; run_argus.sh points it there too.
NV_LIBS="$(find "$VENV"/lib/python3*/site-packages/nvidia -maxdepth 2 -type d -name lib 2>/dev/null | paste -sd: -)"
export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$PY" - <<'EOF'
import importlib, torch
print("torch", torch.__version__, "| CUDA build", torch.version.cuda, "| GPU usable:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GB")
missing = []
for mod in ("transformers", "peft", "qwen_vl_utils", "faster_whisper", "mediapipe", "piper", "fastapi",
            "uvicorn", "pygame", "speech_recognition", "cv2", "edge_tts", "segno", "zeroconf", "mss"):
    try:
        importlib.import_module(mod)
    except Exception as exc:
        missing.append(f"{mod} ({type(exc).__name__}: {exc})")
print("All packages import." if not missing else "PROBLEM, these do not import: " + "; ".join(missing))
try:
    import ultralytics
    print("Fast obstacle warnings: on (ultralytics", ultralytics.__version__ + ")")
except Exception as exc:
    print("Fast obstacle warnings: OFF,", exc, "| fix: venv/bin/python install_obstacles.py")
EOF

# ---------------------------------------------------------------- 5. files that are not on GitHub
bold "5/6  Model files from the Windows PC"
ADAPTER="${ARGUS_ADAPTER_PATH:-$ROOT/argus_phased_adapters/part_5_adapter}"
TODO=0
if [ -f "$ADAPTER/adapter_model.safetensors" ] && [ -f "$ADAPTER/adapter_config.json" ]; then
    echo "OK  fine-tune: $ADAPTER"
elif [ -f "$ADAPTER/adapter_model.safetensors" ]; then
    warn "fine-tune has no adapter_config.json: copy it from part_4_adapter into $ADAPTER"; TODO=1
else
    warn "fine-tune missing: copy the argus_phased_adapters folder (at least part_5_adapter) into $ROOT"; TODO=1
fi
N_SLT="$(find "$ROOT/runs" -path '*/best/model.pt' 2>/dev/null | wc -l)"
if [ "$N_SLT" -gt 0 ]; then
    echo "OK  sign language checkpoints: $N_SLT"
else
    warn "sign language checkpoints missing: copy the runs folder (the */best/model.pt files) into $ROOT"
    warn "(ARGUS still runs without them; only Sign mode is off.)"
fi
echo "    The models folder is optional: voices and the MediaPipe model download on first start."
echo "    Qwen2-VL-2B (about 4.5 GB) and Whisper download from Hugging Face on the first start."
echo "    Copy with the same folder names: Linux treats Part_5 and part_5 as different folders."

# ---------------------------------------------------------------- 6. optional server steps
bold "6/6  Optional: use from other networks, firewall, always on"
chmod +x "$ROOT/run_argus.sh" 2>/dev/null || true

if ask "Install Tailscale, so a phone on another network (mobile data, home Wi-Fi) can reach this PC?"; then
    command -v tailscale >/dev/null || curl -fsSL https://tailscale.com/install.sh | sh
    if command -v tailscale >/dev/null; then
        tailscale ip -4 >/dev/null 2>&1 || sudo tailscale up
        TS_IP="$(tailscale ip -4 2>/dev/null | head -1)"
        [ -n "$TS_IP" ] && echo "Tailscale address of this PC: $TS_IP  (type it in the phone app's server address)"
    fi
fi

if command -v tailscale >/dev/null && ask "Firewall: allow ARGUS (port $PORT) only from Tailscale, not from the rest of the network?"; then
    if ! command -v ufw >/dev/null; then
        command -v apt-get >/dev/null && sudo apt-get install -y ufw
    fi
    if command -v ufw >/dev/null; then
        systemctl is-active --quiet ssh 2>/dev/null || systemctl is-active --quiet sshd 2>/dev/null \
            && sudo ufw allow OpenSSH
        sudo ufw allow in on tailscale0 to any port "$PORT" proto tcp
        sudo ufw deny "$PORT"/tcp
        sudo ufw --force enable
        sudo ufw status | grep -E "$PORT|OpenSSH" || true
    else
        warn "ufw is not available; skipped."
    fi
fi

if ask "Keep this PC from sleeping (needed when it is a server 24/7)?"; then
    sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target >/dev/null \
        && echo "Sleep and suspend are off. Undo: sudo systemctl unmask sleep.target suspend.target hibernate.target hybrid-sleep.target"
fi

if command -v systemctl >/dev/null && ask "Start ARGUS by itself when the PC starts, and restart it if it ever stops?"; then
    mkdir -p "$HOME/.config/systemd/user"
    cat > "$HOME/.config/systemd/user/argus.service" <<EOF
[Unit]
Description=A.R.G.U.S. server
After=network-online.target

[Service]
Type=simple
WorkingDirectory=$ROOT
ExecStart=$ROOT/run_argus.sh --once
Restart=always
RestartSec=5
Environment=ARGUS_PORT=$PORT

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload
    systemctl --user enable argus.service >/dev/null
    sudo loginctl enable-linger "$USER"  # keep it running when nobody is logged in
    echo "Installed. Start now: systemctl --user start argus   Log: journalctl --user -u argus -f"
    echo "Stop: systemctl --user stop argus   Remove: systemctl --user disable argus"
fi

bold "Done"
[ "$TODO" = 1 ] && warn "Copy the missing model files listed in step 5 before starting."
echo "Start ARGUS:  ./run_argus.sh      then open http://localhost:$PORT on this PC."
