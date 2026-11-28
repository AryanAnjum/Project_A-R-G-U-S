"""Installs the fast obstacle detector for walking guidance (ultralytics YOLO) without touching PyTorch.

    python install_obstacles.py

Run it inside the ARGUS Python environment. `pip install ultralytics` on its own can pull a
torchvision from PyPI that replaces the CUDA build of PyTorch with a CPU one, which makes
ARGUS very slow. This script first installs the torchvision that matches the PyTorch already
installed, from the same PyTorch download index, and only then ultralytics.
"""
import importlib.util
import re
import subprocess
import sys


def pip(*args):
    cmd = [sys.executable, "-m", "pip", "install", *args]
    print(">", " ".join(cmd), flush=True)
    return subprocess.call(cmd) == 0


def main():
    try:
        import torch
    except ImportError:
        print("PyTorch is not installed in this environment. Install ARGUS first (README, Setup).")
        return 1
    version = torch.__version__.split("+")[0]
    m = re.match(r"^2\.(\d+)\.(\d+)", version)
    cuda = torch.version.cuda
    tag = "cpu" if not cuda else "cu" + cuda.replace(".", "")
    index = f"https://download.pytorch.org/whl/{tag}"
    print(f"PyTorch {torch.__version__} | CUDA build {cuda} | GPU usable: {torch.cuda.is_available()}")

    if importlib.util.find_spec("torchvision") is None:
        if not m:
            print(f"PyTorch {version} is too old or unknown. Install torchvision by hand from {index}, "
                  "then run: pip install ultralytics")
            return 1
        vision = f"0.{int(m.group(1)) + 15}.{m.group(2)}"  # torch 2.7.1 -> torchvision 0.22.1
        if not pip(f"torchvision=={vision}", "--index-url", index):
            print(f"Could not install torchvision {vision} from {index}.")
            return 1
    else:
        import torchvision
        print(f"torchvision {torchvision.__version__} is already installed.")

    if not pip("ultralytics"):
        print("Could not install ultralytics.")
        return 1

    now = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"],
                         capture_output=True, text=True).stdout.strip()
    if now != torch.__version__:  # should not happen; say so plainly if it did
        print(f"WARNING: PyTorch changed from {torch.__version__} to {now}. Reinstall it with the command "
              f"in the README (pip install torch --index-url {index}).")
    code = ("import torch, ultralytics; print('ultralytics', ultralytics.__version__, '| torch', torch.__version__,"
            " '| GPU usable:', torch.cuda.is_available())")
    subprocess.call([sys.executable, "-c", code])
    print("Done. Start ARGUS again: walking guidance now warns about chairs, tables, cars and other "
          "obstacles within a fraction of a second. The detector (yolo11s.pt, about 20 MB) downloads "
          "into the models folder the first time guidance starts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
