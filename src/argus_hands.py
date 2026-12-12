"""How many fingers are held up, counted from each hand's 21 joints (MediaPipe), for "how many fingers?".

The vision model guesses finger counts: a test held up four fingers and heard "6", "7", "6", and ten fingers were
"7". MediaPipe finds the joints of up to two hands; a finger counts as up when it is straight and its tip is
farther from the wrist than its middle joint, and the thumb when it is straight and away from the palm.

Models, in this order (the first one that loads is used):
1. MediaPipe's hand landmarker, models/hand_landmarker.task (downloaded once, 7.8 MB),
2. the hand model inside older MediaPipe versions (mp.solutions.hands, nothing to download),
3. the holistic landmarker that Sign mode already uses (models/holistic_landmarker.task; it finds hands only
   when the shoulders are in the picture too).
"""

import os
import re
import threading
import unicodedata

import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA_ROOT = os.path.abspath(os.getenv("ARGUS_HOME", REPO_ROOT))
HAND_TASK = os.getenv("ARGUS_HAND_MODEL", os.path.join(DATA_ROOT, "models", "hand_landmarker.task"))
HAND_TASK_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
                 "float16/latest/hand_landmarker.task")
HOLISTIC_TASK = os.getenv("ARGUS_SLT_HOLISTIC", os.path.join(DATA_ROOT, "models", "holistic_landmarker.task"))

# ------------------------------------------------------------------
# The question
# ------------------------------------------------------------------
FINGER_Q = re.compile(r"\bhow many fingers?\b|\bcount (?:my |the |these )?fingers\b|\bnumber of fingers\b|"
                      r"\bfingers? (?:am i|do i|i am|im|are) (?:holding|showing|raising|up)\b|"
                      r"\bhow many (?:am i|im|i am) (?:holding up|showing)\b")
_FINGER_BN = re.compile(r"(?:আঙুল|আঙ্গুল|আংগুল)")
_HOW_MANY_BN = re.compile(r"(?:কয়|কয়|কত|কটা|কটি|কতগুলো|কতগুলি|গুন|গুণ)")


def is_finger_question(*texts):
    """True for "how many fingers?" in English, or a Bangla question with আঙুল and কয়টা / কত."""
    for text in texts:
        if not text:
            continue
        t = unicodedata.normalize("NFC", text).lower()
        if _FINGER_BN.search(t) and _HOW_MANY_BN.search(t):
            return True
        clean = re.sub(r"[^a-z0-9 ]+", " ", t.replace("'", ""))
        if FINGER_Q.search(" ".join(clean.split())):
            return True
    return False


# ------------------------------------------------------------------
# Counting from the joints
# ------------------------------------------------------------------
WRIST = 0
FINGERS = ((8, 7, 6, 5), (12, 11, 10, 9), (16, 15, 14, 13), (20, 19, 18, 17))  # tip, dip, pip, mcp
THUMB = (4, 3, 2, 1)  # tip, ip, mcp, cmc


def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 1e-9 and nb > 1e-9 else 0.0


def fingers_up(points):
    """points: (21, 2 or 3) joints of one hand, in any units. Returns five booleans: thumb, index ... little."""
    p = np.asarray(points, np.float32)
    wrist = p[WRIST]
    palm = np.linalg.norm(p[9] - wrist) or 1.0  # wrist to the middle finger's base: the hand's size
    up = []
    for tip, dip, pip, mcp in FINGERS:
        straight = _cos(p[pip] - p[mcp], p[tip] - p[pip]) > 0.5 and _cos(p[dip] - p[pip], p[tip] - p[dip]) > 0.3
        far = np.linalg.norm(p[tip] - wrist) > 1.15 * np.linalg.norm(p[pip] - wrist)
        up.append(bool(straight and far))
    # The thumb is up when its tip sticks out beyond the palm: folded across the palm or tucked beside the
    # index finger, its tip stays near the palm's centre or the index finger's base.
    tip, ip, mcp, cmc = THUMB
    centre = p[[0, 5, 9, 13, 17]].mean(axis=0)
    out = np.linalg.norm(p[tip] - centre)
    away = (out > 0.75 * palm and out > np.linalg.norm(p[ip] - centre) and
            np.linalg.norm(p[tip] - p[5]) > 0.45 * palm)
    straight = _cos(p[ip] - p[mcp], p[tip] - p[ip]) > 0.5
    return [bool(straight and away)] + up


_WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def _n(k):
    return _WORDS[k] if 0 <= k < len(_WORDS) else str(k)


def describe(counts):
    """[4] -> 'I see four fingers.'; [5, 2] -> 'I see seven fingers, five on one hand and two on the other.'"""
    if not counts:
        return NO_HAND
    total = sum(counts)
    if total == 0:
        return FIST
    noun = "finger" if total == 1 else "fingers"
    if len(counts) == 1 or 0 in counts:
        return f"I see {_n(total)} {noun}."
    a, b = sorted(counts, reverse=True)
    if a == b:
        return f"I see {_n(total)} fingers, {_n(a)} on each hand."
    return f"I see {_n(total)} fingers, {_n(a)} on one hand and {_n(b)} on the other."


NO_HAND = "I can't see a hand clearly. Hold your hand up in front of the camera, palm facing it."
FIST = "I can see your hand, but no fingers are up."


# ------------------------------------------------------------------
# MediaPipe
# ------------------------------------------------------------------
class _Hands:
    def __init__(self):
        self.lock = threading.Lock()
        self.kind = None      # "task", "legacy", "holistic", or "" when nothing could be loaded
        self.model = None
        self.error = ""

    def _load(self):
        try:
            import mediapipe as mp
        except Exception as exc:
            self.error = f"MediaPipe is not installed ({type(exc).__name__})"
            return ""
        try:  # 1. the hand landmarker task
            from mediapipe.tasks.python import BaseOptions, vision
            if not os.path.isfile(HAND_TASK):
                import urllib.request
                os.makedirs(os.path.dirname(HAND_TASK), exist_ok=True)
                print("[HANDS] Downloading MediaPipe's hand model (one time, 8 MB)...")
                urllib.request.urlretrieve(HAND_TASK_URL, HAND_TASK + ".part")
                os.replace(HAND_TASK + ".part", HAND_TASK)
            options = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=HAND_TASK),
                                                   running_mode=vision.RunningMode.IMAGE, num_hands=2,
                                                   min_hand_detection_confidence=0.4,
                                                   min_hand_presence_confidence=0.4)
            self.model = vision.HandLandmarker.create_from_options(options)
            return "task"
        except Exception as exc:
            self.error = f"hand model: {type(exc).__name__}: {exc}"
        try:  # 2. older MediaPipe with its own hand model
            self.model = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2,
                                                  min_detection_confidence=0.4)
            return "legacy"
        except Exception:
            pass
        try:  # 3. Sign mode's holistic model
            from mediapipe.tasks.python import BaseOptions, vision
            if os.path.isfile(HOLISTIC_TASK):
                options = vision.HolisticLandmarkerOptions(base_options=BaseOptions(model_asset_path=HOLISTIC_TASK),
                                                           running_mode=vision.RunningMode.IMAGE)
                self.model = vision.HolisticLandmarker.create_from_options(options)
                return "holistic"
        except Exception as exc:
            self.error += f"; holistic: {type(exc).__name__}"
        return ""

    def ready(self):
        with self.lock:
            if self.kind is None:
                self.kind = self._load()
                if self.kind:
                    print(f"[HANDS] Finger counting ready ({self.kind}).")
                else:
                    print(f"[HANDS] Finger counting is off ({self.error}); the model answers instead.")
            return bool(self.kind)

    def hands(self, frame_bgr):
        """List of (21, 3) joint arrays (in pixels, so a hand isn't squashed by the picture's shape), or None."""
        if not self.ready():
            return None
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, 1280.0 / max(h, w))
        if scale < 1.0:
            frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        def arr(landmarks):
            return np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in landmarks], np.float32)

        with self.lock:
            if self.kind == "task":
                import mediapipe as mp
                result = self.model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                return [arr(hand) for hand in (result.hand_landmarks or [])]
            if self.kind == "legacy":
                result = self.model.process(rgb)
                return [arr(hand.landmark) for hand in (result.multi_hand_landmarks or [])]
            import mediapipe as mp
            result = self.model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            return [arr(hand) for hand in (result.left_hand_landmarks, result.right_hand_landmarks) if hand]


_hands = _Hands()


def warm_up():
    """Load the hand model in the background at start, so the first finger question is answered at once."""
    threading.Thread(target=_hands.ready, name="hands-warm-up", daemon=True).start()


def count_fingers(frame_bgr):
    """Fingers up on each hand seen, e.g. [5, 2]; [] when no hand is seen; None when MediaPipe isn't there."""
    try:
        found = _hands.hands(frame_bgr)
    except Exception as exc:
        print(f"[HANDS] Counting failed: {type(exc).__name__}: {exc}")
        return None
    if found is None:
        return None
    return [sum(fingers_up(points)) for points in found[:2]]


def finger_answer(frame_bgr):
    """The spoken answer to "how many fingers?", or None when the model should answer instead."""
    counts = count_fingers(frame_bgr)
    if counts is None:
        return None
    print(f"[HANDS] Fingers up per hand: {counts}")
    return describe(counts)
