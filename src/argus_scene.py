"""Where the user is: inside (which room) or outside, and whether a road is near.

A blind tester heard "No car coming, you can cross now." in a bedroom. ARGUS now keeps track of the place
the camera shows, so it only talks about roads, cars and crossing where there is a road, and says "You are
indoors, in the bedroom." instead.

Two things are used:
  * the vision-language model's answer to "Which room or place is this?" (a short look every few seconds
    while guiding, and before a walking or crossing question when the last look is old), and
  * the obstacle detector: a bed, a sofa, a toilet or a TV means inside; a car, a bus, a truck, a
    motorbike or a traffic light means a road may be near, which always wins (safety first).

A new room counts once two of the last three looks agree (or at once when nothing is known yet), so one
odd answer doesn't move the user from the bedroom to the kitchen and back. Going out counts at once: a
walker who steps out onto a road must hear about cars from the first look.
"""
import re
import time
from collections import deque

# Places from argus_language.ROOMS. Indoors there is no road: no road, car or crossing talk.
INDOOR = {"bathroom", "kitchen", "bedroom", "living room", "dining room", "corridor", "stairs", "balcony",
          "office", "study", "classroom", "shop", "lobby", "library", "canteen"}
OUTDOOR = {"outside", "road", "campus"}
HOME = {"bathroom", "kitchen", "bedroom", "living room", "dining room", "balcony"}

# Detector classes (COCO) that show the place.
INDOOR_CLASSES = {"bed", "couch", "toilet", "sink", "tv", "refrigerator", "oven", "microwave", "toaster",
                  "dining table", "laptop", "keyboard", "mouse", "remote", "hair drier", "toothbrush"}
ROAD_CLASSES = {"car", "bus", "truck", "motorcycle", "traffic light", "stop sign", "fire hydrant",
                "parking meter", "train"}

LOOK_EVERY_S = 6.0     # while guiding, a new look this often
MAX_AGE_S = 25.0       # an answer older than this is not trusted any more (the user may have walked out)


class SceneTracker:
    """The place one camera shows, from the model's looks (add) and the detector's hint."""

    def __init__(self, keep=3):
        self.looks = deque(maxlen=keep)   # (time, room or None) of the last looks
        self.room = None                  # the settled room (or "outside" / "road")
        self.at = 0.0                     # when the last look was made
        self.settled_at = 0.0

    def due(self, now=None, every=LOOK_EVERY_S):
        return (time.time() if now is None else now) - self.at >= every

    def add(self, room, now=None):
        """One look's answer (None: the model named no place). Returns the room when the settled room
        changed (to announce it), else None."""
        now = time.time() if now is None else now
        self.at = now
        self.looks.append((now, room))
        if room is None:
            return None
        if self.room is None or now - self.settled_at > MAX_AGE_S:
            new = room                    # nothing known (or it is old): take it at once
        elif room in OUTDOOR and self.room not in OUTDOOR:
            new = room                    # stepped out (perhaps onto a road): at once, for safety
        else:
            votes = sum(1 for _, r in self.looks if r == room)
            new = room if votes >= 2 else self.room
        changed = new != self.room
        self.room = new
        if new == room:
            self.settled_at = now
        return new if changed else None

    def last_seen(self):
        """The room the newest look named (it may not count yet), or None."""
        for _, room in reversed(self.looks):
            if room is not None:
                return room
        return None

    def current(self, now=None, max_age=MAX_AGE_S):
        """The settled room, or None when there is none or it is old."""
        now = time.time() if now is None else now
        if self.room is None or now - self.settled_at > max_age:
            return None
        return self.room

    def kind(self, hint=None, now=None, max_age=MAX_AGE_S):
        """"indoor", "outdoor" or None (can't tell). `hint` is the detector's: "road", "indoor" or None.
        A road hint always wins: a car or traffic light in view means road talk is allowed. "Indoor" comes
        only from the model's look at the place: the detector's things alone (a table, a laptop) can be at
        a roadside tea stall too, and "no road here" must never be said by mistake."""
        if hint == "road":
            return "outdoor"
        room = self.current(now, max_age)
        if room in INDOOR:
            return "indoor"
        if room in OUTDOOR:
            return "outdoor"
        return None


def detector_hint(names):
    """The detector's hint from the class names it saw lately: "road", "indoor" or None."""
    names = set(names)
    if names & ROAD_CLASSES:
        return "road"
    if names & INDOOR_CLASSES:
        return "indoor"
    return None


# Where a place is said: "in the bedroom", "on the stairs", "outside", "by a road".
_AT = {"stairs": "on the stairs", "balcony": "on the balcony", "outside": "outside", "road": "by a road",
       "campus": "on the campus"}


def at_place(room):
    return _AT.get(room, f"in the {room}")


def you_are(room, indoor_word=False):
    """"You are in the bedroom." / "You are indoors, in the bedroom." / "You are outside."."""
    if room is None:
        return "You are indoors." if indoor_word else ""
    if indoor_word and room in INDOOR:
        return f"You are indoors, {at_place(room)}."
    return f"You are {at_place(room)}."


# Talk about roads and traffic. Indoors such a sentence is dropped from an answer (the small model sometimes
# says "No car coming, you can cross now." looking at a bedroom floor).
ROAD_TALK = re.compile(
    r"\b(?:roads?|streets?|traffic|zebra|crosswalks?|crossings?|footpaths?|sidewalks?|pavements?|kerbs?|curbs?|"
    r"highways?|lanes?|(?:you can|safe to|ok to|okay to) cross\b(?! (?:the |this )?(?:room|hall|hallway|corridor|"
    r"floor|bed|space|doorway))|cross (?:now|safely)|(?:no|any) (?:cars?|vehicles?|buses|trucks?|rickshaws?)|"
    r"(?:cars?|vehicles?|bus|buses|trucks?|rickshaws?|cngs?|motorbikes?) (?:is |are )?"
    r"(?:coming|approaching|passing|moving|driving))\b", re.IGNORECASE)


def drop_road_talk(text, split):
    """Text without its sentences about roads and traffic; `split` splits sentences. Returns (kept, dropped)."""
    kept, dropped = [], []
    for s in split(text or ""):
        (dropped if ROAD_TALK.search(s) else kept).append(s)
    return " ".join(kept), dropped
