# A.R.G.U.S. server on Linux

Run the ARGUS server on a Linux PC with an NVIDIA GPU and use it from the phone apps,
also from another network (for example a user at home on mobile data). Made for the newest
Ubuntu; Debian, Fedora and Arch work too. Only the server runs here: no desktop window, the
dashboard opens in a browser.

## 1. Get the code and the model files

```bash
git clone https://github.com/AryanAnjum/Project_A-R-G-U-S.git
cd Project_A-R-G-U-S
```

Copy these from the Windows project folder into this folder (USB stick or Google Drive),
with exactly the same folder names, because Linux treats `Part_5` and `part_5` as different:

| Folder | What it is | Needed? |
| --- | --- | --- |
| `argus_phased_adapters/part_5_adapter/` | The ARGUS fine-tune. Must contain `adapter_config.json` and `adapter_model.safetensors` | Yes |
| `runs/` | Sign language models (`runs/<name>/best/model.pt`) | For Sign mode |
| `models/` | Voices, MediaPipe, Bangla backups | No, downloaded on first start |

Do **not** copy the Windows `venv` folder: it does not work on Linux. The setup makes a new one.

## 2. Set up (once)

```bash
bash setup_linux.sh
```

It asks for the sudo password and takes 10-20 minutes (several GB of downloads). It:

1. installs the system packages (PortAudio, OpenCV libraries),
2. checks the NVIDIA driver and picks the PyTorch build (CUDA 12.8 with driver 570+, else 12.6),
3. makes `venv` with **Python 3.12**, even when the system has a newer Python (new Ubuntu ships
   3.13 or later, which MediaPipe does not support yet),
4. installs PyTorch and `requirements.txt` and checks that the GPU works,
5. tells you which model files are still missing,
6. offers Tailscale, the firewall rule, "never sleep" and start-with-the-PC (answer y/n).

No NVIDIA driver yet? `sudo ubuntu-drivers install`, reboot, and run the setup again.

## 3. Start

```bash
./run_argus.sh
```

In VS Code: File, Open Folder, pick this folder, then run `./run_argus.sh` in the terminal.
The dashboard is at <http://localhost:8000>. The first start downloads Qwen2-VL-2B (about 4.5 GB)
and Whisper. If the server crashes it restarts by itself after 5 seconds; Ctrl+C stops it.

If you chose "start with the PC" during setup, it already runs in the background:

```bash
systemctl --user status argus      # is it running?
journalctl --user -u argus -f      # live log
systemctl --user restart argus     # after changing the code
systemctl --user stop argus        # stop it (needed before ./run_argus.sh, they share the port)
```

## 4. Connect the phone from another network (Tailscale)

Tailscale makes a private, encrypted network between this PC and the phone over the internet.
No router or university firewall changes, no open ports.

1. On this PC: the setup installs it, or `curl -fsSL https://tailscale.com/install.sh | sh` then
   `sudo tailscale up` and sign in. Use an account made only for ARGUS.
2. `tailscale ip -4` shows this PC's address, for example `100.101.102.103`.
3. On the phone: install **Tailscale** from the Play Store / App Store, sign in to the same account,
   and leave it switched on.
4. In the ARGUS app: Settings, server address, type the `100.x.y.z` address. Port 8000 is added
   for you.

If you turned on the firewall rule, port 8000 only answers over Tailscale, so phones on the same
Wi-Fi as the PC must use the Tailscale address too. The dashboard on this PC (localhost) always works.

## Problems

| What you see | Fix |
| --- | --- |
| `No audio output on this PC` warning | Normal over SSH or with no speakers. Phones still get spoken replies. |
| `Could not load library libcudnn_ops.so.9` | Start with `./run_argus.sh` (it sets the library path), not `python allnew.py` directly. Or `ARGUS_WHISPER_DEVICE=cpu ./run_argus.sh`. |
| `Port 8000 is already in use` | The auto-start service is running: `systemctl --user stop argus`. |
| Screen mode on the PC dashboard is black | Wayland blocks screen capture. Log in with "Ubuntu on Xorg". Phone Screen mode is not affected. |
| Phone says it cannot connect | Tailscale on in both places? `tailscale status` on the PC lists the phone. |
| `libGLESv2.so.2: cannot open shared object file` (Sign mode) | `sudo apt install libgles2` |
| `$'\r': command not found` | The script got Windows line endings on the way: `sed -i 's/\r$//' *.sh` |
| `pyaudio` fails to install | `sudo apt install portaudio19-dev` and run the setup again. Without it only the PC microphone is off. |
