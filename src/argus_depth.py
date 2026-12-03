"""Close obstacles from a depth model, for walking guidance.

The object detector (argus_obstacles) only knows about 80 kinds of things. A walk-test video showed what it
misses: a pole straight ahead, a brick pillar, the counter of a food stall, a glass door, a kiosk, a wall.
None of these are detector classes, and the vision-language model, looking every few seconds, named some of
them wrongly ("steps ahead" at a pillar, "tables ahead" at a pole).

A small depth model (Depth Anything V2 Small, about 100 MB, about 15 ms a picture on the GPU) tells how far
every part of the picture is, whatever the thing is. From that:

  * near: something stands in the walker's way within about two metres (an upright thing in the middle of
    the picture as close as the floor at the bottom of the picture, or the bottom of the picture itself is
    upright, like the front of a counter one step ahead);
  * which side is more open, for "Go left." / "Go right.";
  * clear: nothing in the way for about four metres, so "Path clear, walk straight." is true.

The model gives relative distance only (no metres), so everything is measured against the floor at the
bottom of the picture, which is about two metres ahead for a camera held at chest height. The numbers were
tuned on the walk-test video (head-height camera in a university courtyard, corridors and stairs) frame by
frame: the pole, the pillar, the stall table, the glass door and people close ahead all count as near, a wall
running alongside and the open courtyard do not.

Needs only torch and transformers (already there for the main model). The model is downloaded once into
models/Depth-Anything-V2-Small-hf. Set ARGUS_DEPTH=0 to switch it off.
"""
import os
import threading
import time
from dataclasses import dataclass

import numpy as np

ENABLED = os.getenv("ARGUS_DEPTH", "1") != "0"
MODEL_REPO = os.getenv("ARGUS_DEPTH_MODEL", "depth-anything/Depth-Anything-V2-Small-hf")
SHORT_SIDE = 280          # model input: short side in pixels (a multiple of 14), the long side up to 504
LONG_SIDE_MAX = 504
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

# Geometry, for a camera at chest or head height pointing ahead
FOCAL_PER_LONG_SIDE = 0.755  # a phone's main camera sees about 67 degrees across the long side
Z_REF = 2.0       # metres to the floor at the bottom of the picture
BODY = 0.35       # metres either side of the walker's middle that must be free
NEAR_M = 2.5      # closer than this in the way: near
CLEAR_M = 4.0     # nothing in the way closer than this: the path is clear
MIN_COLS = 0.025  # share of the picture's width something must cover to count (a pole one step ahead)


@dataclass
class View:
    """What the depth model sees in one picture."""
    ok: bool = True           # False: no usable view ahead (pointing at the ceiling)
    near: bool = False        # something in the way within about two metres
    dist: float = 99.0        # its rough distance in metres
    x0: float = 0.0           # where it is across the picture (0 = left edge, 1 = right edge)
    x1: float = 0.0
    tall: bool = False        # close from high up too (a pole, a person, a wall), not only low (a table)
    narrow: bool = False      # thin: a pole or a post
    flat_bottom: bool = False  # the bottom of the picture is upright: something within a step
    left: float = 0.0         # how blocked each side is (higher = more in the way)
    right: float = 0.0
    clear: bool = True        # nothing in the way for about four metres
    why: str = ""

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2


def analyze(disparity, aspect=None):
    """A View from the depth model's output (relative inverse depth, larger = closer). `aspect` is the
    camera picture's width / height (the depth map has the same shape)."""
    d = np.asarray(disparity, np.float32)
    H, W = d.shape
    aspect = aspect or W / H
    v = View()
    ref = float(np.median(d[int(H * 0.85):, int(W * 0.2):int(W * 0.8)]))
    if not np.isfinite(ref) or ref <= 1e-6:
        v.ok, v.why = False, "no depth"
        return v
    r = d / ref
    top = float(np.median(r[:int(H * 0.12)]))
    if top > 3.0:  # the top of the picture far closer than the bottom: pointing at the ceiling
        v.ok, v.why = False, "ceiling"
        return v
    # per column: how close the thing at body height is (rows 15-60 %), and low things like a table top
    # (rows 40-75 %, where the floor itself is fairly close, so it counts a little less)
    mid = np.percentile(r[int(H * 0.15):int(H * 0.6)], 60, axis=0)
    low = np.percentile(r[int(H * 0.4):int(H * 0.75)], 60, axis=0) * 0.85
    s = np.maximum(mid, low)
    x = (np.arange(W) + 0.5) / W
    z = Z_REF / np.maximum(s, 1e-3)
    tan2 = min(aspect, 1.0) / FOCAL_PER_LONG_SIDE  # 2 x tan(half the view across the picture)
    lateral = (x - 0.5) * tan2 * z
    hit = (z < NEAR_M) & (np.abs(lateral) < BODY)
    c0, c1 = int(W * 0.38), int(W * 0.62)
    upper = r[int(H * 0.70):int(H * 0.74), c0:c1].mean(axis=0)
    bottom = r[int(H * 0.95):, c0:c1].mean(axis=0)
    v.flat_bottom = bool((upper >= 0.93 * bottom).mean() >= 0.6)  # the floor gets closer toward the bottom
    if hit.sum() >= max(3, int(MIN_COLS * W)):
        idx = np.where(hit)[0]
        v.near = True
        v.dist = float(np.percentile(z[idx], 20))
        v.x0, v.x1 = float(x[idx[0]]), float(x[idx[-1]])
        v.tall = bool((r[int(H * 0.05):int(H * 0.35), idx] >= 0.75 * s[idx]).mean() >= 0.6)
        v.narrow = v.tall and len(idx) <= 0.13 * W and v.x1 - v.x0 <= 0.16
    elif v.flat_bottom:
        v.near, v.dist, v.x0, v.x1, v.why = True, 0.8, 0.38, 0.62, "upright at the bottom"
    v.clear = not v.near and not ((z < CLEAR_M) & (np.abs(lateral) < BODY + 0.15)).any()
    v.left = float(s[(x >= 0.03) & (x <= 0.33)].mean())
    v.right = float(s[(x >= 0.67) & (x <= 0.97)].mean())
    return v


def free_side(view, keep=None):
    """"left", "right" or None (both blocked): the more open side to step around what is ahead. `keep` is
    the side said last time for the same thing: it stays while that side is still open, so the advice does
    not flip between left and right."""
    left_ok, right_ok = view.left < 0.9, view.right < 0.9
    if keep == "left" and left_ok:
        return "left"
    if keep == "right" and right_ok:
        return "right"
    if not left_ok and not right_ok:
        return None
    if left_ok and right_ok and abs(view.left - view.right) <= 0.08:
        return "left" if view.cx >= 0.5 else "right"  # pass on the side away from it
    if left_ok and (not right_ok or view.left < view.right):
        return "left"
    return "right"


def box_depth(disparity, x0, x1, y0, y1):
    """How close the thing in a detector box is (fractions of the picture), relative to the floor. The
    upper quarter of the values, as a box also holds some background (between a person's legs)."""
    d = np.asarray(disparity, np.float32)
    H, W = d.shape
    ref = float(np.median(d[int(H * 0.85):, int(W * 0.2):int(W * 0.8)])) or 1.0
    part = d[max(0, int(H * y0)):max(1, int(H * y1)), max(0, int(W * x0)):max(1, int(W * x1))]
    return float(np.percentile(part, 75)) / ref if part.size else 0.0


class DepthModel:
    """Depth Anything V2 Small, loaded in the background the first time walking guidance starts."""

    def __init__(self, on_state=None):
        self.on_state = on_state or (lambda state: None)
        self.state = "off" if ENABLED else "disabled"
        self.error = ""
        self._model = None
        self._torch = None
        self._device = "cpu"
        self._dtype = None
        self._loader = None
        self._lock = threading.Lock()
        self.failures = 0

    @property
    def ready(self):
        return self._model is not None

    def load(self):
        if not ENABLED or self._model is not None or (self._loader and self._loader.is_alive()):
            return
        self._loader = threading.Thread(target=self._load, daemon=True, name="argus-depth-load")
        self._loader.start()

    def _load(self):
        self.state = "loading"
        self.on_state(self.state)
        try:
            import torch
            from transformers import AutoModelForDepthEstimation
            from argus_language import fetch_model
            folder = fetch_model(MODEL_REPO, required=["config.json"], optional=["preprocessor_config.json"],
                                 weights=["model.safetensors", "pytorch_model.bin"])
            cuda = torch.cuda.is_available()
            dtype = torch.float16 if cuda else torch.float32
            model = AutoModelForDepthEstimation.from_pretrained(folder, torch_dtype=dtype)
            model = model.to("cuda" if cuda else "cpu").eval()
            self._torch, self._device, self._dtype = torch, "cuda" if cuda else "cpu", dtype
            with self._lock:
                self._model = model
            self.estimate(np.zeros((360, 640, 3), np.uint8))  # warm up
            self.state = "ready"
            print(f"[DEPTH] Depth model ready ({MODEL_REPO.split('/')[-1]} on {'GPU' if cuda else 'CPU'}).")
        except ImportError as exc:
            self.state, self.error = "missing", f"{exc}"
            print(f"[DEPTH] Depth model off: {exc}. Update transformers: pip install -U transformers")
        except Exception as exc:
            self.state, self.error = "error", f"{type(exc).__name__}: {exc}"
            with self._lock:
                self._model = None
            print(f"[DEPTH] Depth model could not load ({self.error}); obstacle warnings use the detector only.")
        self.on_state(self.state)

    def failed(self, exc):
        """A picture could not be measured. Three in a row (out of graphics memory, a driver error): the depth
        model is switched off and obstacle warnings use the detector alone."""
        self.failures += 1
        print(f"[DEPTH] Depth failed ({type(exc).__name__}: {exc})")
        if self.failures >= 3:
            with self._lock:
                self._model = None
            self.state, self.error = "error", f"{type(exc).__name__}: {exc}"
            print("[DEPTH] Depth model switched off; obstacle warnings use the detector only.")
            try:
                self._torch.cuda.empty_cache()
            except Exception:
                pass
            self.on_state(self.state)

    def estimate(self, bgr):
        """Relative inverse depth (larger = closer) for a BGR picture, at half the model's input size,
        or None when the model isn't ready."""
        with self._lock:
            model = self._model
        if model is None or bgr is None:
            return None
        import cv2
        h, w = bgr.shape[:2]
        if w >= h:
            sh = SHORT_SIDE
            sw = min(LONG_SIDE_MAX, int(round(w * SHORT_SIDE / h / 14)) * 14)
        else:
            sw = SHORT_SIDE
            sh = min(LONG_SIDE_MAX, int(round(h * SHORT_SIDE / w / 14)) * 14)
        rgb = cv2.cvtColor(cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        x = ((rgb.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)[None]
        torch = self._torch
        with torch.inference_mode():
            t = torch.from_numpy(x).to(self._device, dtype=self._dtype)
            out = model(pixel_values=t).predicted_depth[0].float().cpu().numpy()
        return cv2.resize(out, (sw // 2, sh // 2), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":  # python argus_depth.py picture.jpg : what the depth model sees in one picture
    import sys
    import cv2
    m = DepthModel()
    m._load()
    for path in sys.argv[1:]:
        img = cv2.imread(path)
        t0 = time.time()
        dm = m.estimate(img)
        print(path, f"{(time.time() - t0) * 1000:.0f} ms", analyze(dm, img.shape[1] / img.shape[0]))
