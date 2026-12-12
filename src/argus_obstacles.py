"""Fast obstacle warnings and object finding for a blind user, from an object detector (YOLO).

The vision-language model describes the scene every few seconds. That is too slow for a chair one
step ahead, so while walking guidance (or finding something) is on, this detector looks at every
camera picture the phone sends (two to four a second) and warns at once when something the user
could walk into is close and in their path, or a vehicle is coming toward them:

    "Careful! Chair ahead. Go left."
    "Stop! Table ahead. Go right."
    "Stop! Car coming. Stand still."

Short on purpose (a blind tester asked for "thamo, shamne deyal" style warnings): a long sentence is
still playing when the walker has already moved on. The sentences use the same wording as the
model-based guidance, so they have fixed Bangla translations (argus_language) and need no
translation model: "থামুন! সামনে টেবিল। ডানে এগোন।"

It also finds everyday things for "where is the chair / my cup / the bottle" (`locate`), with a
direction and a rough distance from the box, which is more exact than the language model's guess.

How close is close: the camera is held or worn at chest height, pointing ahead. Something whose box
reaches the bottom of the picture stands within about two to three steps; when it also fills more
than half of the picture it is about one step away. Only the middle of the picture (the walking
corridor) counts as "in the path". People are counted and followed from picture to picture (PeopleWatch):
walking away from the walker they get no warning, walking toward the walker they are told about from about
four metres ("Careful! Two people coming toward you. Go left."), standing in the way about one step ahead
"Stop! One person standing right in front of you.", and once the way is free "Way clear now. You can walk."

A depth model (argus_depth) runs on the same pictures. It sees what the detector has no class for: a pole,
a pillar, a wall, a glass door, the counter of a stall. With it, "close in the path" comes from depth (how
far things really are), and the detector only names what is there ("Person ahead." instead of "Obstacle
ahead."). People get a moment to step aside: "Stop! Person ahead." first, and only if they are still there
about two seconds later, "Go left." Stairs are told by the vision-language model ("Careful! Stairs ahead,
going down."), and while the walker is on or by stairs, walls and railings close by are expected and not
warned about.

Needs the `ultralytics` package for the detector. Without it (and without the depth model) ARGUS works as
before, with the model-based guidance only.

Settings (environment variables):
    ARGUS_OBSTACLES        1 (default) or 0 to switch the detector off
    ARGUS_OBSTACLE_MODEL   detector weights, default yolo11s.pt (downloaded once into models/)
    ARGUS_OBSTACLE_CONF    minimum confidence, default 0.45
"""
import math
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass

import argus_depth
import argus_scene

ENABLED = os.getenv("ARGUS_OBSTACLES", "1") != "0"
MODEL_NAME = os.getenv("ARGUS_OBSTACLE_MODEL", "yolo11s.pt")
CONF = float(os.getenv("ARGUS_OBSTACLE_CONF", "0.45"))
MIN_INTERVAL_S = 0.2  # at most five pictures a second

# Detector class -> the word ARGUS says. Only things a walker can bump into, or that move toward them.
OBSTACLES = {
    "bicycle": "bicycle", "car": "car", "motorcycle": "motorbike", "bus": "bus", "truck": "truck",
    "bench": "bench", "dog": "dog", "cat": "cat", "horse": "horse", "sheep": "sheep", "cow": "cow",
    "chair": "chair", "couch": "sofa", "bed": "bed", "dining table": "table", "potted plant": "plant pot",
    "toilet": "toilet", "refrigerator": "fridge", "suitcase": "suitcase", "oven": "oven",
}
VEHICLES = {"bicycle", "car", "motorbike", "bus", "truck"}

# Things a user may ask for ("where is ...") -> detector classes that show it.
FINDABLE = {
    "chair": ["chair"], "chairs": ["chair"], "seat": ["chair", "couch", "bench"],
    "sofa": ["couch"], "couch": ["couch"], "bed": ["bed"], "table": ["dining table"],
    "dining table": ["dining table"], "desk": ["dining table"],
    "cup": ["cup"], "mug": ["cup"], "glass": ["cup", "wine glass"], "glass of water": ["cup", "wine glass", "bottle"],
    "water": ["bottle", "cup", "wine glass"], "water bottle": ["bottle"], "bottle": ["bottle"],
    "phone": ["cell phone"], "mobile": ["cell phone"], "mobile phone": ["cell phone"], "my phone": ["cell phone"],
    "remote": ["remote"], "tv remote": ["remote"], "remote control": ["remote"],
    "tv": ["tv"], "television": ["tv"], "laptop": ["laptop"], "computer": ["laptop", "tv"],
    "pc": ["tv", "laptop"], "monitor": ["tv"], "computer monitor": ["tv"], "desktop": ["tv", "laptop"],
    "computer screen": ["tv", "laptop"], "screen": ["tv", "laptop"],
    "keyboard": ["keyboard"], "mouse": ["mouse"], "book": ["book"], "books": ["book"], "clock": ["clock"],
    "toilet": ["toilet"], "sink": ["sink"], "basin": ["sink"], "fridge": ["refrigerator"],
    "refrigerator": ["refrigerator"], "oven": ["oven"], "microwave": ["microwave"],
    "plant": ["potted plant"], "bag": ["handbag", "backpack", "suitcase"], "backpack": ["backpack"],
    "handbag": ["handbag"], "suitcase": ["suitcase"], "umbrella": ["umbrella"], "bowl": ["bowl"],
    "plate": ["bowl"], "spoon": ["spoon"], "knife": ["knife"], "fork": ["fork"], "scissors": ["scissors"],
    "toothbrush": ["toothbrush"], "vase": ["vase"], "dog": ["dog"], "cat": ["cat"], "person": ["person"],
    "someone": ["person"], "somebody": ["person"], "people": ["person"], "car": ["car"],
}

CORRIDOR = (0.3, 0.7)  # the middle of the picture: where the user is about to walk
NEAR_BOTTOM = 0.9      # the box reaches the bottom tenth of the picture: within about two to three steps
VERY_NEAR = 0.55       # it also fills more than this share of the picture's height or width: about one step
REPEAT_S = 6.0         # the same warning again at most this often; while it stays, 12 s, then every 18 s
WARN_CONF = float(os.getenv("ARGUS_OBSTACLE_WARN_CONF", "0.5"))  # surer than this to warn about it
# Indoor-only things the detector also "sees" outside (a campus bench called a bed, a stall called an oven):
# it must be much surer of these before ARGUS names them.
UNLIKELY = {"bed", "toilet", "couch", "refrigerator", "oven"}
UNLIKELY_CONF = float(os.getenv("ARGUS_OBSTACLE_UNLIKELY_CONF", "0.75"))


def sure(d):
    """The detector is sure enough of this box to warn about it."""
    return d.conf >= (UNLIKELY_CONF if d.name in UNLIKELY else WARN_CONF)
FORGET_S = 4.0         # not seen close for this long: the next time it shows up is a new warning

# Words the vision-language model uses -> detector classes that show them. The detector double-checks
# these before the model's "Careful! There is a chair ahead" is spoken (the model sometimes imagines one).
WORD_CLASSES = {
    "chair": ["chair"], "stool": ["chair"], "table": ["dining table"], "bench": ["bench"], "bed": ["bed"],
    "sofa": ["couch"], "couch": ["couch"], "car": ["car"], "bus": ["bus"], "truck": ["truck"],
    "lorry": ["truck"], "motorbike": ["motorcycle"], "motorcycle": ["motorcycle"], "bike": ["bicycle", "motorcycle"],
    "bicycle": ["bicycle"], "dog": ["dog"], "cat": ["cat"], "cow": ["cow"], "horse": ["horse"],
}


@dataclass
class Det:
    name: str    # detector class, e.g. "dining table"
    x1: float    # box, as fractions of the picture's width / height (0 = left / top)
    y1: float
    x2: float
    y2: float
    conf: float

    @property
    def cx(self):
        return (self.x1 + self.x2) / 2

    @property
    def area(self):
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


def in_path(d):
    """The box covers the walking corridor (enough of it, or its middle)."""
    lo, hi = CORRIDOR
    overlap = max(0.0, min(d.x2, hi) - max(d.x1, lo))
    return overlap >= 0.35 * (hi - lo) or d.x1 <= 0.5 <= d.x2


def nearness(d):
    """0 = not close, 1 = within about two to three steps, 2 = about one step away."""
    if d.y2 < NEAR_BOTTOM:
        return 0
    if (d.y2 - d.y1) >= VERY_NEAR or (d.x2 - d.x1) >= VERY_NEAR:
        return 2
    return 1


def _side_blocked(dets, lo, hi, skip):
    return any(o is not skip and (o.name in OBSTACLES or o.name == "person") and nearness(o)
               and min(o.x2, hi) - max(o.x1, lo) > 0.05 for o in dets)


PERSON_MIN_H = 0.35  # a person's box at least this tall (not a hand or an arm at the bottom of the picture)


def people_ahead(dets):
    """People the walker is about to walk into, as one box: ("person", box) for one person about one step
    ahead in the path, ("people", box) for two or more close (two to three steps) in the path, else None."""
    close = [d for d in dets if d.name == "person" and d.conf >= WARN_CONF and in_path(d) and nearness(d)
             and d.y2 - d.y1 >= PERSON_MIN_H]
    if len(close) >= 2:
        # as wide as the group, as near as its nearest person
        nearest = max(close, key=lambda d: (nearness(d), d.y2 - d.y1))
        box = Det("people", min(d.x1 for d in close), nearest.y1, max(d.x2 for d in close), nearest.y2,
                  max(d.conf for d in close))
        return "people", box
    if close and nearness(close[0]) == 2:
        d = close[0]
        return "person", Det("person", d.x1, d.y1, d.x2, d.y2, d.conf)
    return None


# People, counted and followed from picture to picture. A walk test heard "থামুন! সামনে একজন মানুষ।" again and
# again while two or three people walked down the stairs ahead of the walker: the warning named one person and
# said "Stop!" for people who were walking away. Each person's box is followed over the last second and a half:
#   - getting further away: walking away ("Two people ahead, walking away."), no "Stop!" for them;
#   - getting closer faster than walking up to someone standing would: coming toward the walker;
#   - close and still getting closer (the walker walks up to them): standing right in front.
# The same distance all the time is someone walking the same way at the walker's pace, or both standing:
# then only how many ("Three people ahead."). The distance comes from the box (a person is about 1.65 m tall).
PEOPLE_MIN_H = 0.15      # a person this tall in the picture counts (smaller ones are far away)
TRACK_GAP_S = 0.8        # a person not seen this long is gone
MOTION_MIN_S = 0.6       # this much history before telling how someone moves
AWAY_SPEED_M = -0.35     # getting further away faster than this (metres a second): walking away
TOWARD_SPEED_M = 1.9     # getting closer faster than this (metres a second): coming toward the walker
                         # (walking up to someone who stands still is about 1.2 m/s)
STANDING_M = 1.8         # this close and not walking away: standing right in front
TOWARD_WARN_M = 4.0      # people coming toward the walker are told about from this far (not only when close)
PERSON_TALL_M = 1.65
SHOULDERS_M = 0.5
COUNT_WORDS = {1: "One person", 2: "Two people", 3: "Three people", 4: "Four people"}


def count_words(n):
    """1 -> 'One person', 3 -> 'Three people', 7 -> 'Many people'."""
    return COUNT_WORDS.get(n, "Many people")


def person_distance(d, aspect=16 / 9):
    """About how far a person's box is, in metres, from a person's usual height (or shoulder width when the
    box is cut by the bottom of the picture), for a camera seeing about 67 degrees across its long side."""
    long_over_h = max(aspect, 1.0)          # long side / picture height
    long_over_w = max(1.0, 1.0 / aspect)    # long side / picture width
    if d.y2 < 0.97 and d.y1 > 0.03:
        return max(0.3, FOCAL_PER_LONG_SIDE * PERSON_TALL_M * long_over_h / max(d.y2 - d.y1, 1e-3))
    return max(0.3, FOCAL_PER_LONG_SIDE * SHOULDERS_M * long_over_w / max(d.x2 - d.x1, 1e-3))


def _iou(a, b):
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


class PeopleWatch:
    """How many people are ahead and what they are doing, from the detector's boxes picture by picture."""

    def __init__(self):
        self.tracks = []
        self.aspect = 16 / 9

    def reset(self):
        self.tracks = []

    def update(self, dets, now=None, aspect=None):
        now = time.time() if now is None else now
        if aspect:
            self.aspect = aspect
        people = [d for d in dets if d.name == "person" and d.conf >= WARN_CONF and d.y2 - d.y1 >= PEOPLE_MIN_H
                  and 0.03 <= d.cx <= 0.97]
        self.tracks = [t for t in self.tracks if now - t["seen"] <= TRACK_GAP_S]
        pairs = sorted(((_iou(t["box"], d), i, j) for i, t in enumerate(self.tracks) for j, d in enumerate(people)),
                       reverse=True)
        used_t, used_d = set(), set()
        for score, i, j in pairs:
            if i in used_t or j in used_d:
                continue
            t, d = self.tracks[i], people[j]
            if score < 0.2 and abs(t["box"].cx - d.cx) > 0.12:
                continue
            used_t.add(i)
            used_d.add(j)
            t["box"], t["seen"] = d, now
            t["hist"].append((now, d))
        for j, d in enumerate(people):
            if j not in used_d:
                self.tracks.append({"box": d, "seen": now, "hist": deque([(now, d)], maxlen=12)})
        for t in self.tracks:
            while len(t["hist"]) > 2 and now - t["hist"][0][0] > 1.5:
                t["hist"].popleft()

    def closing(self, t):
        """How fast one followed person gets closer, in metres a second (< 0: further away), from their
        distance (the box: a person's height, or shoulders when cut off), or None without enough history."""
        hist = list(t["hist"])
        if len(hist) < 3 or hist[-1][0] - hist[0][0] < MOTION_MIN_S:
            return None
        first, last = hist[:2], hist[-2:]
        d0 = sum(person_distance(d, self.aspect) for _, d in first) / 2
        d1 = sum(person_distance(d, self.aspect) for _, d in last) / 2
        dt = (last[-1][0] + last[0][0]) / 2 - (first[-1][0] + first[0][0]) / 2
        if dt <= 0:
            return None
        return (d0 - d1) / dt

    def motion(self, t):
        """"away", "toward", "still" or None (can't tell, or the same distance) for one followed person."""
        closing = self.closing(t)
        if closing is None:
            return None
        d1 = person_distance(t["box"], self.aspect)
        if closing <= AWAY_SPEED_M:
            return "away"
        if closing >= TOWARD_SPEED_M:
            return "toward"
        if d1 <= STANDING_M and closing > 0.3 and in_path(t["box"]):
            return "still"
        return None

    def summary(self, now=None, fresh_s=0.45):
        """{"count", "motion" (of most of them, or None), "nearest_m", "boxes"} for the people in view now."""
        now = time.time() if now is None else now
        live = [t for t in self.tracks if now - t["seen"] <= fresh_s]
        if not live:
            return {"count": 0, "motion": None, "nearest_m": 99.0, "closing": None, "boxes": []}
        motions = [self.motion(t) for t in live]
        known = [m for m in motions if m]
        motion = None
        if known and len(known) * 2 >= len(live):
            top = max(set(known), key=known.count)
            if known.count(top) * 3 >= len(known) * 2:
                motion = top
        if any(m == "toward" for m in motions):
            motion = "toward"  # one person coming at the walker matters more than the others walking away
        nearest = min(live, key=lambda t: person_distance(t["box"], self.aspect))
        return {"count": len(live), "motion": motion, "nearest_m": person_distance(nearest["box"], self.aspect),
                "closing": self.closing(nearest), "boxes": [t["box"] for t in live]}


def people_line(summary):
    """'Two people ahead, walking away.' / 'One person coming toward you.' / 'Three people ahead.' or None."""
    n = summary.get("count", 0) if summary else 0
    if n <= 0:
        return None
    who = count_words(n)
    motion = summary.get("motion")
    if motion == "away":
        return f"{who} ahead, walking away."
    if motion == "toward":
        return f"{who} coming toward you."
    if motion == "still":
        return f"{who} standing right in front of you."
    return f"{who} ahead."


WAY_CLEAR = "Way clear now. You can walk."
CLEAR_AFTER_S = 12.0     # "Way clear now." only this soon after a warning about something in the way
CLEAR_HOLD_S = 0.6       # the way must look clear this long first


GO_LEFT, GO_RIGHT, STAND_STILL = "Go left.", "Go right.", "Stand still."


def warning(lead, thing, how):
    """'Stop!', 'table', 'Go right.' -> 'Stop! Table ahead. Go right.'"""
    return f"{lead} {thing[:1].upper() + thing[1:]} ahead. {how}"


def coming(thing):
    """'car' -> 'Stop! Car coming. Stand still.'"""
    return f"Stop! {thing[:1].upper() + thing[1:]} coming. {STAND_STILL}"


def way_around(target, dets, keep=None):
    """Which way to step around `target`: the side away from it, if that side is free. `keep` ("left" or
    "right") is the side said last time for the same thing: it stays while still free, so the advice
    doesn't flip between left and right when the thing sits in the middle."""
    left_free = not _side_blocked(dets, 0.0, 0.35, target)
    right_free = not _side_blocked(dets, 0.65, 1.0, target)
    if keep == "left" and left_free:
        return GO_LEFT
    if keep == "right" and right_free:
        return GO_RIGHT
    prefer_left = target.cx >= 0.5  # it sits more to the right: pass on the left
    if prefer_left and left_free or (not prefer_left and not right_free and left_free):
        return GO_LEFT
    if right_free:
        return GO_RIGHT
    return STAND_STILL


PERSON_WAIT_S = 2.0     # "Stop! Person ahead." and, if they are still there this much later, which way to go
PERSON_AGAIN_S = 12.0   # still walking behind the same person: say it again at most this often
HINT_FRESH_S = 4.0      # the vision-language model's word for what is ahead counts for this long
NEAR_PERSON_M = 1.8     # people move out of the way: warn about them only this close
AHEAD_GAP_S = 1.5       # depth model: the way ahead clear this long ends one encounter (the next is new)
STOP_M = 1.5            # depth model: "Stop!" this close, "Careful!" further away
AHEAD = "ahead"         # depth model: the key for the thing close in the way, whatever it is named
# Words the vision-language model uses for what is ahead -> the word ARGUS says when the depth model finds
# that thing close in the path (the detector names people, chairs, tables, benches... itself).
NEAR_WORDS = [
    (r"glass doors?|glass wall|glass panel|glass", "glass door"),
    (r"closed (?:door|gate)|doors?|doorway|gate", "door"),
    (r"pillars?|columns?", "pillar"),
    (r"street ?lights?|lamp ?posts?|light ?poles?|lamp ?poles?", "street light"),
    (r"traffic lights?|traffic signals?", "traffic light"),
    (r"poles?|posts?|bollards?|pipes?", "pole"),
    (r"walls?", "wall"),
    (r"tree trunks?|trees?", "tree"),
    (r"stalls?|counters?|kiosks?|booths?|shops?|stores?|carts?|food cart", "stall"),
    (r"tables?|desks?", "table"),
    (r"benches?", "bench"),
    (r"chairs?|stools?|seats?", "chair"),
    (r"railings?|handrails?|fences?|barriers?|barricades?", "railing"),
    (r"bins?|dustbins?|trash cans?|garbage", "dustbin"),
    (r"boxes|box|cartons?", "box"),
    (r"plants?|plant pots?|flower pots?|pots?", "plant pot"),
    (r"signs?|signboards?|boards?|banners?|posters?|stands?|standees?|screens?|displays?", "board"),
    (r"cars?|vehicles?|jeeps?|vans?", "car"),
    (r"rickshaws?|cngs?", "rickshaw"),
    (r"motorbikes?|motorcycles?|scooters?", "motorbike"),
    (r"bicycles?|bikes?|cycles?", "bicycle"),
]
_NEAR_RX = [(re.compile(rf"\b(?:{rx})\b", re.IGNORECASE), word) for rx, word in NEAR_WORDS]
_LOW_THINGS = {"table", "bench", "chair", "box", "plant pot", "dustbin"}
PERSON_WORDS = re.compile(r"\b(?:people|persons?|man|men|woman|women|boys?|girls?|child|children|kids?|students?|"
                          r"crowd|group|someone|somebody|pedestrians?|guard|lady|ladies|gentleman)\b", re.IGNORECASE)


def near_word(text):
    """The thing the vision-language model named ("a metal pole", "glass door") -> what to call it close
    by ("pole", "glass door"), or None."""
    for rx, word in _NEAR_RX:
        if rx.search(text or ""):
            return word
    return None


class Assessor:
    """Turns each picture's detections (and depth view) into at most one spoken warning. Keeps a little
    history: something has to be close in two of the last three pictures (one odd picture says nothing),
    and a vehicle counts as coming toward the user when its box grows quickly."""

    def __init__(self):
        self.recent = deque(maxlen=3)        # per picture: the set of names close and in the path (detector)
        self.near_hist = deque(maxlen=3)     # per picture: the depth model saw something near in the path
        self.vehicles = deque(maxlen=12)     # (time, name, area) of vehicles near the middle
        self.last = {}                       # name -> (time, level, how many times) of its warnings
        self.seen_at = {}                    # name -> when it was last close and in the path
        self.side = {}                       # name -> "left" / "right" said last time
        self.person = None                   # the person (or people) close ahead right now
        self.finding = False                 # looking for something: the user turns on the spot
        self.hint = ("", 0.0)                # the vision-language model's word for what is ahead, and when
        self.stairs_until = 0.0              # on or by stairs until then: walls and railings are expected
        self.people = PeopleWatch()          # how many people are in view and what they are doing
        self.clear_pending = 0.0             # when something in the way was warned about ("Way clear now." after)
        self.clear_since = 0.0               # since when the way ahead has looked clear
        self._undo = None
        self._undo_clear = None

    def reset(self):
        self.recent.clear()
        self.near_hist.clear()
        self.vehicles.clear()
        self.last.clear()
        self.seen_at.clear()
        self.side.clear()
        self.person = None
        self.hint = ("", 0.0)
        self.stairs_until = 0.0
        self.people.reset()
        self.clear_pending = self.clear_since = 0.0

    def _repeat(self, name, level, now, backoff=True):
        """True when this warning was said too recently. While the same thing stays close, the warnings
        come further apart (6, 12, then every 18 s); coming closer ("Stop!") is always said at once."""
        when, before, count = self.last.get(name, (0.0, 0, 0))
        gap = REPEAT_S * min(max(count, 1), 3) if backoff else REPEAT_S
        if level > before or now - when >= gap:
            self._undo = (name, self.last.get(name), self.side.get(name), self.person and dict(self.person))
            self.last[name] = (now, level, count + 1)
            return False
        return True

    def undo(self):
        """The last warning could not be spoken (ARGUS was still saying something): forget it was said,
        so it is said as soon as there is room."""
        if self._undo_clear is not None:
            self.clear_pending, self._undo_clear = self._undo_clear, None
            return
        if not self._undo:
            return
        name, last, side, person = self._undo
        self._undo = None
        if last is None:
            self.last.pop(name, None)
        else:
            self.last[name] = last
        if side is None:
            self.side.pop(name, None)
        else:
            self.side[name] = side
        self.person = person

    def not_said(self):
        """A warning was dropped before it was heard (its picture was too old by then): the thing is warned
        about again from the next picture that still shows it, keeping the side said before."""
        self.last.clear()
        if self.person:
            self.person = None

    def _forget(self, now):
        for name, t in list(self.seen_at.items()):
            if name == AHEAD and now - t > AHEAD_GAP_S:
                self.last.pop(name, None)  # the way was clear for a moment: the next thing is a new warning
            if now - t > FORGET_S:
                del self.seen_at[name]
                self.last.pop(name, None)
                self.side.pop(name, None)  # (the side is kept a little longer, so it does not flip)
        if self.person and now - self.person["last"] > FORGET_S:
            self.person = None

    def _coming(self, dets, now):
        """A vehicle near the middle whose box grew by a third within about a second and a half."""
        for d in dets:
            name = OBSTACLES[d.name]
            if name in VEHICLES and 0.15 <= d.cx <= 0.85:
                self.vehicles.append((now, name, d.area))
        while self.vehicles and now - self.vehicles[0][0] > 1.5:
            self.vehicles.popleft()
        for name in {v[1] for v in self.vehicles}:
            areas = [(t, a) for t, n, a in self.vehicles if n == name]
            if len(areas) >= 3 and areas[-1][1] >= 0.02 and areas[-1][1] >= 1.33 * min(a for _, a in areas[:-1]) \
                    and areas[-1][0] - areas[0][0] >= 0.4:
                if not self._repeat(name + " coming", 1, now, backoff=False):
                    return coming(name)
        return None

    def _name_near(self, view, dets, depth, now):
        """What the near thing the depth model found is: from the detector's boxes over it (at about the same
        distance), else the vision-language model's word for what is ahead, else its shape."""
        span = max(view.x1 - view.x0, 0.02)
        over = []
        for d in dets:
            if not sure(d) or d.y2 < 0.45 or (d.name not in OBSTACLES and d.name != "person"):
                continue
            overlap = max(0.0, min(d.x2, view.x1) - max(d.x1, view.x0))
            if overlap < 0.3 * min(span, d.x2 - d.x1) and not view.x0 <= d.cx <= view.x1:
                continue
            if depth is not None:  # the box must be about as close as what the depth model found
                close = argus_depth.box_depth(depth, d.x1, d.x2, d.y1, d.y2)
                if argus_depth.Z_REF / max(close, 1e-3) > view.dist * 1.6 + 0.5:
                    continue
            over.append(d)
        people = [d for d in over if d.name == "person" and d.y2 - d.y1 >= PERSON_MIN_H]
        if people:
            return "people" if len(people) >= 2 else "person"
        things = [d for d in over if d.name in OBSTACLES]
        if things:
            return OBSTACLES[max(things, key=lambda d: d.area).name]
        word, at = self.hint
        if word and now - at <= HINT_FRESH_S:
            if not (view.narrow and word in _LOW_THINGS):  # a thin upright thing is not a table
                return word
        return "pole" if view.narrow else "obstacle"

    def _way_clear(self, view, now):
        """"Way clear now. You can walk." once the thing that was warned about is out of the way (the walker
        stepped around it, or the person stepped aside): a blind tester wants to hear that they can walk on."""
        if not self.clear_pending or now - self.clear_pending > CLEAR_AFTER_S:
            self.clear_pending = self.clear_since = 0.0
            return None
        if self.person is not None or view is None or not (view.ok and view.clear):
            self.clear_since = 0.0
            return None
        if not self.clear_since:
            self.clear_since = now
            return None
        if now - self.clear_since < CLEAR_HOLD_S:
            return None
        self._undo_clear = self.clear_pending
        self.clear_pending = self.clear_since = 0.0
        return WAY_CLEAR, "clear"

    def _people_coming(self, view, everyone, now):
        """People walking toward the walker in front: told about at once, from up to about four metres, with
        the side to keep to ("Careful! Two people coming toward you. Go left.")."""
        crowd = self.people.summary(now)
        if crowd["motion"] != "toward" or crowd["nearest_m"] > TOWARD_WARN_M or self.finding:
            return None
        if self.person is not None and self.person.get("toward") and now - self.person["at"] <= PERSON_AGAIN_S:
            self.person["last"] = now
            return None
        ahead = [b for b in crowd["boxes"] if 0.2 <= b.cx <= 0.8]
        if not ahead:
            return None
        name = "people" if crowd["count"] >= 2 else "person"
        if view is not None and view.ok:
            side = argus_depth.free_side(view, self.side.get(name))
            how = GO_LEFT if side == "left" else GO_RIGHT if side == "right" else STAND_STILL
        else:
            group = Det(name, min(b.x1 for b in ahead), min(b.y1 for b in ahead), max(b.x2 for b in ahead),
                        max(b.y2 for b in ahead), 1.0)
            how = way_around(group, [d for d in everyone if d.name != "person"], self.side.get(name))
        self.seen_at[name] = now
        return self._person(name, how, now)

    def assess(self, dets, now=None, view=None, depth=None, aspect=None):
        """Returns (text, kind) for a warning to speak now, or None. kind is "vehicle", "stop" (close in the
        path), "obstacle" (two or three steps away, detector only) or "follow" (which way to go around a
        person who is still there; it belongs to the warning before it)."""
        now = time.time() if now is None else now
        self._undo = None
        self._undo_clear = None
        self.people.update(dets, now, aspect)
        everyone = [d for d in dets if (d.name in OBSTACLES or d.name == "person") and sure(d)]
        things = [d for d in dets if d.name in OBSTACLES and sure(d)]
        said = self._coming(things, now)
        if said:
            return said, "vehicle"
        said = self._people_coming(view, everyone, now)
        if said:
            return said

        if view is not None:  # the depth model decides what is close in the path
            near = bool(view.ok and view.near)
            self.near_hist.append(near)
            name = None
            if near and sum(self.near_hist) >= 2:
                name = self._name_near(view, dets, depth, now)
                if name in ("person", "people"):
                    if view.dist > NEAR_PERSON_M:
                        name = None
                elif now < self.stairs_until:
                    name = None  # on or by stairs: the wall and the railing beside the walker are expected
                if name and self.finding and view.dist > 1.2:
                    name = None  # turning on the spot to find something: only what is about one step away
            # Whatever it is named (the name can change from picture to picture: "obstacle", then "pole"),
            # it is one thing in the way until the way ahead is clear again: one warning, one side.
            key = name if name in ("person", "people") else AHEAD
            if name:
                self.seen_at[key] = now
            self._forget(now)
            if name is None:
                if self.person and now - self.person["last"] > 1.0:
                    self.person = None  # the person stepped aside
                return self._way_clear(view, now)
            self.clear_since = 0.0
            side = argus_depth.free_side(view, self.side.get(key))
            how = GO_LEFT if side == "left" else GO_RIGHT if side == "right" else STAND_STILL
            if key != AHEAD:
                return self._person(name, how, now)
            if self._repeat(AHEAD, 2, now):
                return None
            self.clear_pending = now
            stop = view.dist <= STOP_M
            if name in ("door", "glass door"):
                return warning("Stop!" if stop else "Careful!", name, "Reach for the handle."), \
                    "stop" if stop else "obstacle"
            self.side[AHEAD] = side
            return warning("Stop!" if stop else "Careful!", name, how), "stop" if stop else "obstacle"

        # the detector alone
        crowd = people_ahead(dets)
        close = [d for d in things if in_path(d) and nearness(d)]
        if crowd is not None:
            close.append(crowd[1])  # a person about one step ahead, or a crowd close in the path
        self.recent.append({OBSTACLES.get(d.name, d.name) for d in close})
        for d in close:
            self.seen_at[OBSTACLES.get(d.name, d.name)] = now
        self._forget(now)
        if not close:
            if self.person and now - self.person["last"] > 1.0:
                self.person = None
            return None
        # the closest one: the biggest box among the nearest level
        target = max(close, key=lambda d: (nearness(d), d.area))
        name = OBSTACLES.get(target.name, target.name)
        seen = sum(1 for s in self.recent if name in s)
        level = nearness(target)
        if seen < 2:
            return None  # seen once only: wait for the next picture (one stray box says nothing)
        if level < 2 and (seen < 3 or not CORRIDOR[0] <= target.cx <= CORRIDOR[1]):
            return None  # two or three steps away: only when it is straight ahead in three pictures running
        if self.finding and level < 2:
            return None  # turning on the spot to find something: only "Stop!" when about one step away
        how = way_around(target, [d for d in everyone if not _inside(d, target)], self.side.get(name))
        if name in ("person", "people"):
            return self._person(name, how, now)
        if self._repeat(name, level, now):
            return None
        self.side[name] = "left" if "left" in how else "right" if "right" in how else None
        return warning("Stop!" if level == 2 else "Careful!", name, how), "stop" if level == 2 else "obstacle"

    def _person(self, name, how, now):
        """People close ahead. Walking away from the walker: nothing to warn about. Coming toward the walker:
        "Careful! Two people coming toward you. Go left." Otherwise "Stop! Two people ahead." (or "standing
        right in front of you") first, and only if they are still there about two seconds later, which way
        to go ("Go left."), keeping that side. Always how many people there are, not "one person"."""
        crowd = self.people.summary(now)
        motion = crowd["motion"]
        if motion == "away":
            if self.person:
                self.person["last"] = now
            return None  # they walk ahead of the walker, the same way: no "Stop!"
        closing = crowd["closing"]
        if self.person is None and closing is None and crowd["nearest_m"] > 1.2 and crowd["count"]:
            return None  # just seen: a moment to tell whether they are walking away
        if closing is not None and closing < 0.3 and crowd["nearest_m"] > 0.9 and motion != "toward":
            if self.person:
                self.person["last"] = now
            return None  # they keep their distance (walking the same way at the walker's pace)
        who = count_words(max(crowd["count"], 2 if name == "people" else 1))
        p = self.person
        if p is None or now - p["at"] > PERSON_AGAIN_S or (motion == "toward" and not p.get("toward")):
            self._undo = (name, self.last.get(name), self.side.get(name), p and dict(p))
            self.person = {"at": now, "last": now, "side_said": False, "name": name, "toward": motion == "toward"}
            self.clear_pending = now
            if motion == "toward":
                self.person["side_said"] = True
                self.side[name] = "left" if "left" in how else "right" if "right" in how else None
                return f"Careful! {who} coming toward you. {how}", "stop"
            if motion == "still" or crowd["nearest_m"] <= 1.2:
                return f"Stop! {who} standing right in front of you.", "stop"
            return f"Stop! {who} ahead.", "stop"
        p["last"] = now
        if p["side_said"] or now - p["at"] < PERSON_WAIT_S:
            return None
        self._undo = (name, self.last.get(name), self.side.get(name), dict(p))
        p["side_said"] = True
        self.side[name] = "left" if "left" in how else "right" if "right" in how else None
        return how, "follow"


def _inside(d, box):
    """A person who is the one (or part of the group) being warned about, not something at its side."""
    return box.name in ("people", "person") and d.name == "person" and in_path(d) and nearness(d) > 0


def clock_words(cx):
    """Horizontal position of a box -> where to turn: 'on your left', 'a little to your left', 'straight ahead'..."""
    if cx < 0.2:
        return "on your left"
    if cx < 0.4:
        return "a little to your left"
    if cx <= 0.6:
        return "straight ahead"
    if cx <= 0.8:
        return "a little to your right"
    return "on your right"


def height_words(d):
    cy = (d.y1 + d.y2) / 2
    if cy < 0.3:
        return "above your chest"
    if cy > 0.75:
        return "low down"
    return ""


def steps_words(d):
    """Rough distance from how much of the picture the box fills (a camera at chest height)."""
    size = max(d.x2 - d.x1, d.y2 - d.y1)
    if size >= 0.6:
        return "within arm's reach"
    if size >= 0.35:
        return "about one step away"
    if size >= 0.2:
        return "about two steps away"
    if size >= 0.1:
        return "about three or four steps away"
    return "a few steps away"


# Usual real size of each kind of thing, in metres (height, width; None when it varies too much), for
# "how far is the PC?". A monitor or TV counts as about 0.4 m tall with its stand.
SIZES = {
    "person": (1.65, None), "chair": (0.9, 0.5), "couch": (0.85, None), "bed": (None, None),
    "dining table": (0.75, None), "tv": (0.4, 0.6), "laptop": (0.24, 0.33), "keyboard": (None, 0.45),
    "mouse": (None, 0.1), "cup": (0.1, 0.08), "wine glass": (0.18, 0.08), "bottle": (0.25, 0.08),
    "toilet": (0.75, 0.4), "sink": (None, 0.5), "refrigerator": (1.7, 0.7), "oven": (0.6, 0.6),
    "microwave": (0.3, 0.5), "potted plant": (0.5, None), "backpack": (0.45, 0.3), "handbag": (0.3, 0.35),
    "suitcase": (0.6, 0.4), "clock": (0.3, 0.3), "cell phone": (0.15, 0.07), "remote": (0.18, 0.05),
    "dog": (0.5, None), "cat": (0.25, None), "bench": (0.8, None), "car": (1.5, None), "bus": (3.0, None),
    "truck": (3.0, None), "motorcycle": (1.1, None), "bicycle": (1.0, None), "vase": (0.3, 0.15),
    "book": (0.24, None), "umbrella": (None, None), "bowl": (None, 0.15),
}
# A phone's main camera sees about 67 degrees across the long side of the picture: focal length in pixels
# = long side x 0.755. Webcams and head cameras are close enough to this.
FOCAL_PER_LONG_SIDE = 0.755
STEP_M = 0.65  # one walking step
EDGE = 0.01


def distance_m(d, width, height):
    """About how far a detected thing is, in metres, from its usual size and its size in the picture
    (width x height pixels). None for kinds of things whose size varies too much."""
    real_h, real_w = SIZES.get(d.name, (None, None))
    if real_h is None and real_w is None:
        return None
    focal = FOCAL_PER_LONG_SIDE * max(width, height)
    h_px, w_px = (d.y2 - d.y1) * height, (d.x2 - d.x1) * width
    cut_v = d.y1 <= EDGE or d.y2 >= 1 - EDGE  # cut by the top or bottom of the picture: looks smaller
    cut_h = d.x1 <= EDGE or d.x2 >= 1 - EDGE
    by_h = real_h * focal / h_px if real_h and h_px > 2 else None
    by_w = real_w * focal / w_px if real_w and w_px > 2 else None
    if by_h is not None and not cut_v:
        est = by_h
    elif by_w is not None and not cut_h:
        est = by_w
    else:  # cut on every side it could be measured by: closer than this
        est = min(v for v in (by_h, by_w) if v is not None) if (by_h or by_w) else None
    return None if est is None else max(0.3, min(est, 20.0))


def describe_location(thing, d):
    """'The chair is a little to your right, about two steps away.'"""
    parts = [clock_words(d.cx)]
    height = height_words(d)
    if height:
        parts.append(height)
    parts.append(steps_words(d))
    return f"The {thing} is " + ", ".join(parts) + "."


def findable_classes(target):
    """Detector classes for something the user asked for, or [] when the detector can't find it."""
    t = " ".join((target or "").lower().replace("my ", "").replace("the ", "").split())
    if t in FINDABLE:
        return FINDABLE[t]
    for word in reversed(t.split()):  # "plastic chair", "blue water bottle"
        if word in FINDABLE:
            return FINDABLE[word]
    return []


class ObstacleWatcher:
    """Runs the detector and the depth model on the newest picture of the camera being watched, in its own
    thread."""

    def __init__(self, on_warning, models_dir, on_state=None, on_depth_state=None):
        self.on_warning = on_warning      # on_warning(text, kind)
        self.on_state = on_state or (lambda state: None)
        self.models_dir = models_dir
        self.model = None
        self.state = "off" if ENABLED else "disabled"
        self.error = ""
        self.watching = False
        self.assessor = Assessor()
        self._frame = None
        self._last_run = 0.0
        self.last_dets = []               # the newest picture's detections, for confirms()
        self.last_at = 0.0
        self.seen_names = {}              # detector class -> when it was last seen (for scene_hint)
        self.last_frame_at = 0.0          # when the picture of the newest warning check arrived
        self._frame_at = 0.0
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._loader = None
        self.depth = argus_depth.DepthModel(on_depth_state)
        self.last_view = None             # the depth model's view of the newest picture
        self.last_depth = None
        self.last_view_at = 0.0
        self.people_at = 0.0              # when people were last seen in or near the path (calm guidance)
        self.warned = None                # the newest warning's picture, for "what colour is the truck?"
        threading.Thread(target=self._loop, daemon=True, name="argus-obstacles").start()

    def remember_warning(self, text, kind, frame, dets, view, frame_at=None):
        """Keeps the picture of a warning and where its thing is in it: a question about it ("what colour is
        the truck?") comes some seconds later, when the truck is out of the picture (walk test)."""
        if kind == "follow" or frame is None:
            return  # ("Go left." belongs to the warning before it)
        words = set(re.findall(r"[a-z]+", text.lower()))
        name, box = "", None
        if words & {"person", "people"}:  # "Stop! Two people ahead.": all the people in view
            people = [d for d in dets if d.name == "person" and sure(d)]
            if people:
                name = "person" if len(people) == 1 else "people"
                box = (min(d.x1 for d in people), min(d.y1 for d in people), max(d.x2 for d in people),
                       max(d.y2 for d in people))
        for d in ([] if name else sorted(dets, key=lambda d: -d.area)):
            label = OBSTACLES.get(d.name, d.name)
            if sure(d) and set(label.split()) & words:
                name, box = label, (d.x1, d.y1, d.x2, d.y2)
                break
        if not name:  # "Stop! Pole ahead. Go right." -> pole, where the depth model found it
            m = re.match(r"\s*(?:stop|careful)!\s*(.+?)\s+(?:ahead|coming)\b", text, re.IGNORECASE)
            name = m.group(1).lower() if m else ""
            if view is not None and view.ok and view.near:
                box = (view.x0, 0.0, view.x1, 1.0)
        self.warned = {"text": text, "kind": kind, "name": name, "box": box, "frame": frame,
                       "at": frame_at or time.time()}

    # -- model --------------------------------------------------------------
    def load(self):
        """Load the detector and the depth model in the background (once). Safe to call often."""
        self.depth.load()
        if not ENABLED or self.model is not None or (self._loader and self._loader.is_alive()):
            return
        self._loader = threading.Thread(target=self._load, daemon=True, name="argus-obstacles-load")
        self._loader.start()

    def _load(self):
        self.state = "loading"
        self.on_state(self.state)
        try:
            from ultralytics import YOLO
            import torch
            os.makedirs(self.models_dir, exist_ok=True)
            path = os.path.join(self.models_dir, MODEL_NAME)
            here = os.getcwd()
            try:
                os.chdir(self.models_dir)  # a first download lands next to the other models
                model = YOLO(path if os.path.isfile(path) else MODEL_NAME)
            finally:
                os.chdir(here)
            self.device = 0 if torch.cuda.is_available() else "cpu"
            import numpy as np
            model.predict(np.zeros((480, 640, 3), np.uint8), device=self.device, verbose=False)  # warm up
            with self._model_lock:
                self.model = model
            self.state = "ready"
            print(f"[OBSTACLES] Detector ready ({MODEL_NAME} on {'GPU' if self.device == 0 else 'CPU'}).")
        except ImportError:
            self.state, self.error = "missing", "the ultralytics package is not installed"
            print("[OBSTACLES] Fast obstacle warnings are off: install them with  pip install ultralytics")
        except Exception as exc:
            self.state, self.error = "error", f"{type(exc).__name__}: {exc}"
            print(f"[OBSTACLES] Detector could not load ({self.error}); walking guidance uses the model only.")
        self.on_state(self.state)

    def detect(self, frame):
        """Detections in one BGR picture (all classes), or [] when the detector isn't ready."""
        with self._model_lock:
            model = self.model
        if model is None or frame is None:
            return []
        h, w = frame.shape[:2]
        result = model.predict(frame, conf=CONF, device=self.device, verbose=False, imgsz=640)[0]
        names = result.names
        out = []
        for (x1, y1, x2, y2), cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                               result.boxes.conf.tolist()):
            out.append(Det(names[int(cls)], x1 / w, y1 / h, x2 / w, y2 / h, float(conf)))
        return out

    def locate(self, frame, target):
        """(sentence, detection) for something the user asked for, if the detector sees it; else (None, None).
        Also (None, None) when the detector can't recognise that kind of thing at all."""
        classes = findable_classes(target)
        if not classes:
            return None, None
        hits = [d for d in self.detect(frame) if d.name in classes]
        if not hits:
            return None, None
        best = max(hits, key=lambda d: (d.conf, d.area))
        thing = " ".join(target.lower().replace("my ", "your ", 1).split()) or best.name
        thing = thing[4:] if thing.startswith("the ") else thing
        return describe_location(thing, best), best

    def confirms(self, word, max_age=2.0):
        """Does the detector see `word` ("chair", "cars") in the walking path right now? None when it
        can't tell: not loaded, no recent picture, or not a kind of thing it knows (wall, pole, stairs)."""
        w = word.lower().strip()
        if w not in WORD_CLASSES and w.endswith("es") and w[:-2] in WORD_CLASSES:
            w = w[:-2]
        elif w not in WORD_CLASSES and w.endswith("s") and w[:-1] in WORD_CLASSES:
            w = w[:-1]
        classes = WORD_CLASSES.get(w)
        if not classes or self.model is None or not self.watching or time.time() - self.last_at > max_age:
            return None
        return any(d.name in classes and in_path(d) and d.y2 >= 0.5 for d in self.last_dets)

    def note_seen(self, dets, now=None):
        now = time.time() if now is None else now
        for d in dets:
            if d.conf >= WARN_CONF:
                self.seen_names[d.name] = now

    def scene_hint(self, frame=None, window=8.0):
        """What the detector says about the place: "road" (a car, bus, truck, motorbike or traffic light seen
        in the last `window` seconds), "indoor" (a bed, sofa, toilet, TV, fridge...) or None. With `frame`
        and the detector not already watching, that picture is checked first (it takes a few milliseconds)."""
        if frame is not None and self.model is not None and (not self.watching or time.time() - self.last_at > 1.0):
            try:
                self.note_seen(self.detect(frame))
            except Exception as exc:
                print(f"[OBSTACLES] Scene check failed: {type(exc).__name__}: {exc}")
        now = time.time()
        return argus_scene.detector_hint(n for n, t in list(self.seen_names.items()) if now - t <= window)

    def saw(self, classes, window=10.0):
        now = time.time()
        return any(n in classes and now - t <= window for n, t in list(self.seen_names.items()))

    def path_state(self, max_age=1.5):
        """For calm guidance: "people" (people in or near the path), "blocked" (something in the way within
        about four metres), "clear" (nothing for about four metres), or None when it can't tell (no depth
        model or no recent picture). "Path clear, walk straight." is only said when this says "clear"."""
        now = time.time()
        if self.watching and now - self.people_at <= max_age:
            return "people"
        view = self.last_view
        if view is None or not self.watching or now - self.last_view_at > max_age or not view.ok:
            return None
        return "clear" if view.clear else "blocked"

    def people_summary(self, max_age=1.0):
        """How many people are in view and what most of them are doing (PeopleWatch.summary), or None when
        the detector isn't watching or has no recent picture."""
        if self.model is None or not self.watching or time.time() - self.last_at > max_age:
            return None
        return self.assessor.people.summary(self.last_at)

    def count_people(self, frame):
        """{"count", ...} for one picture, when the detector isn't watching (a question outside guidance)."""
        if self.model is None or frame is None:
            return None
        h, w = frame.shape[:2]
        people = [d for d in self.detect(frame) if d.name == "person" and d.conf >= WARN_CONF
                  and d.y2 - d.y1 >= 0.12]
        return {"count": len(people), "motion": None,
                "nearest_m": min((person_distance(d, w / max(h, 1)) for d in people), default=99.0),
                "closing": None, "boxes": people}

    def vlm_hint(self, ahead_text):
        """The vision-language model's description of what is ahead: its word names what the depth model
        finds close ("Stop! Pillar ahead." instead of "Obstacle ahead.")."""
        word = near_word(ahead_text)
        if word:
            self.assessor.hint = (word, time.time())

    def set_stairs(self, seconds):
        """On or by stairs for a while: the wall and the railing beside the walker are not warned about."""
        self.assessor.stairs_until = max(self.assessor.stairs_until, time.time() + seconds)

    def set_finding(self, on):
        """While looking for something, only warn about what is about one step away."""
        self.assessor.finding = bool(on)

    # -- watching ------------------------------------------------------------
    def start(self):
        self.load()
        if not self.watching:
            self.assessor.reset()
        self.watching = True

    def stop(self):
        self.watching = False
        self.assessor.finding = False
        with self._lock:
            self._frame = None

    @property
    def ready(self):
        """The detector or the depth model (or both) can check pictures."""
        return self.model is not None or self.depth.ready

    def push(self, frame):
        """A new picture from the watched camera (the newest one wins)."""
        if not self.watching or not self.ready:
            return
        with self._lock:
            self._frame = frame
            self._frame_at = time.time()
        self._wake.set()

    def _loop(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            wait = MIN_INTERVAL_S - (time.time() - self._last_run)
            if wait > 0:
                time.sleep(wait)
            with self._lock:
                frame, self._frame = self._frame, None
                frame_at = self._frame_at
            if frame is None or not self.watching:
                continue
            self.last_frame_at = frame_at
            self._last_run = time.time()
            try:
                dets = self.detect(frame)
                self.last_dets, self.last_at = dets, time.time()
                self.note_seen(dets, self.last_at)
                if any(d.name == "person" and d.conf >= WARN_CONF and d.y2 - d.y1 >= 0.18 and d.x2 >= 0.25
                       and d.x1 <= 0.75 for d in dets):
                    self.people_at = self.last_at
                depth = view = None
                if self.depth.ready:
                    try:
                        depth = self.depth.estimate(frame)
                        self.depth.failures = 0
                    except Exception as exc:  # (out of graphics memory...): the detector goes on alone
                        self.depth.failed(exc)
                    if depth is not None:
                        view = argus_depth.analyze(depth, frame.shape[1] / frame.shape[0])
                        self.last_depth, self.last_view, self.last_view_at = depth, view, time.time()
                found = self.assessor.assess(dets, view=view, depth=depth,
                                             aspect=frame.shape[1] / max(frame.shape[0], 1))
            except Exception as exc:
                print(f"[OBSTACLES] Detection failed: {type(exc).__name__}: {exc}")
                continue
            if found and self.watching:
                try:
                    said = self.on_warning(*found)
                    if said is False:
                        self.assessor.undo()  # ARGUS was still talking: say it when there is room
                    elif said:
                        self.remember_warning(found[0], found[1], frame, dets, view, frame_at)
                except Exception as exc:
                    print(f"[OBSTACLES] Warning could not be spoken: {exc}")
