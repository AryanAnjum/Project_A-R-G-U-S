"""The PC microphone: when a spoken phrase starts and ends.

speech_recognition's own listen() raises its "is this speech?" level whenever it hears a steady sound
below that level. While guiding, ARGUS talks every few seconds through the loudspeakers, and the user's
own voice at normal loudness is a steady sound too: the level climbed above it, and only a shout started
a phrase (a walk test: "কয়জন মানুষ আমার সামনে" was heard only when shouted). Here:

  - the room level is measured only while ARGUS is quiet (and not in the moment just after it spoke),
    as a low percentile of the last few seconds, so neither ARGUS's voice nor the user's speech raises it;
  - while ARGUS's voice is playing, a phrase must be louder than ARGUS's own voice as the microphone
    hears it (measured the same way, from the playback times), and the moment ARGUS stops, the room
    level counts again;
  - the microphone stays open all the time (one stream, read in its own thread), so nothing is lost
    while the last phrase is being understood.

Pure numpy, no audio device needed for the Segmenter (tested with made-up buffers).
"""
import threading
import time
from collections import deque

import numpy as np

QUIET_WINDOW_S = 4.0     # the room level: from this many seconds of quiet
ECHO_WINDOW_S = 3.0      # ARGUS's voice level at the microphone: from this many seconds of its speech
TAIL_S = 0.35            # just after ARGUS's voice stops (echo in the room, audio buffers): not quiet yet
MIN_LEVEL = 120.0        # never treat anything quieter than this as speech (int16 RMS)
ECHO_MARGIN = 1.4        # while ARGUS talks, a phrase must be this much louder than its voice at the mic
HYSTERESIS = 0.7         # once speaking, this share of the start level still counts as speech
PRE_S = 0.5              # kept from before the start (the first syllable is often quiet)
KEEP_TAIL_S = 0.3        # silence kept at the end
MIN_SPEECH_S = 0.15      # shorter than this (a click, a knock) is not a phrase


def rms(buf, width=2):
    """Loudness of one buffer of 16-bit samples (the same scale as speech_recognition's energy)."""
    if width != 2 or not buf:
        return 0.0
    a = np.frombuffer(buf, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(a * a))) if a.size else 0.0


def louder(frames, width=2, target_peak=0.7, max_gain=8.0):
    """The clip made louder for speech recognition when it is quiet (normal speech from an arm's length
    can be a tenth of full scale; Whisper is then unsure and drops it). Never quieter, never clipped."""
    if width != 2 or not frames:
        return frames
    a = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    peak = float(np.max(np.abs(a))) if a.size else 0.0
    if peak <= 0:
        return frames
    gain = min(max_gain, target_peak * 32767.0 / peak)
    if gain <= 1.05:
        return frames
    return np.clip(a * gain, -32768, 32767).astype(np.int16).tobytes()


class Phrase:
    def __init__(self, frames, start, speech_end, end, during_audio, peak):
        self.frames = frames            # bytes, pre-roll + phrase
        self.start = start              # wall time the phrase started
        self.speech_end = speech_end    # wall time of the last loud buffer
        self.end = end                  # wall time the phrase was closed
        self.during_audio = during_audio  # ARGUS's voice was playing at some point during the phrase
        self.peak = peak                # loudest buffer level
        self.busy = False

    @property
    def seconds(self):
        return self.end - self.start


class Segmenter:
    """Feed it the microphone's buffers with push(); it returns finished phrases.

    `sensitivity`: the room level times this is where speech starts (lower = more sensitive).
    `fixed`: a fixed start level instead (ARGUS_MIC_THRESHOLD), 0 = measured."""

    def __init__(self, rate, width=2, sensitivity=2.0, fixed=0.0, pause_s=1.0, on_start=None, on_buffer=None,
                 on_near_miss=None):
        self.rate, self.width = rate, width
        self.sensitivity = max(1.1, sensitivity)
        self.fixed = fixed
        self.pause_s = pause_s
        self.on_start = on_start or (lambda audible: None)
        self.on_buffer = on_buffer or (lambda audible: None)
        self.on_near_miss = on_near_miss or (lambda level, need: None)
        self.max_s = 30.0
        self.quiet = deque()            # (time, level) while ARGUS is quiet and no phrase
        self.echo = None                # levels while ARGUS's voice plays and no phrase (kept between lines)
        self.pre = deque()
        self.last_audible = 0.0
        self.floor0 = None              # from the first second (calibrate)
        self._phrase = None
        self._near = deque()            # waiting: levels just under the start level (a quiet voice?)
        self.recent = deque()           # (time, level) of every buffer while ARGUS is quiet, phrases too
        self.last_level = 0.0           # the newest buffer's loudness (for the dashboard's voice blob)

    # -- levels ----------------------------------------------------------------
    def room(self):
        if len(self.quiet) >= 12:
            r = float(np.percentile([l for _, l in self.quiet], 30))
        else:
            r = self.floor0 if self.floor0 is not None else MIN_LEVEL / 2
        # The room got louder (a fan speeding up, traffic): then every buffer starts a phrase and the
        # quiet level is never measured again. The quietest tenth of everything heard lately is the room
        # too (speech has gaps between words, a fan has none).
        if len(self.recent) >= 2 and self.recent[-1][0] - self.recent[0][0] >= 3.0:
            r = max(r, float(np.percentile([l for _, l in self.recent], 10)))
        return r

    def quiet_level(self):
        if self.fixed:
            return self.fixed
        r = self.room()
        return max(MIN_LEVEL, r * self.sensitivity, r + 40.0)

    def talk_level(self):
        """The start level while ARGUS's voice plays."""
        q = self.quiet_level()
        if self.echo is not None and len(self.echo) >= 15:
            return max(q, float(np.percentile(list(self.echo), 90)) * ECHO_MARGIN)
        return q * 3.0  # not measured yet: careful

    def level(self, audible):
        return self.talk_level() if audible else self.quiet_level()

    def keep_level(self, audible):
        """Once a phrase has started: still speech above this (a little lower than the start level, but
        never ARGUS's own voice while it plays)."""
        if not audible:
            return HYSTERESIS * self.quiet_level()
        if self.echo is not None and len(self.echo) >= 15:
            return max(HYSTERESIS * self.talk_level(), float(np.percentile(list(self.echo), 90)) * 1.15)
        return HYSTERESIS * self.talk_level()

    def calibrate(self, levels):
        if levels:
            self.floor0 = float(np.percentile(levels, 50))

    # -- buffers ---------------------------------------------------------------
    def push(self, buf, now=None, audible=False):
        """One buffer of audio. Returns a finished Phrase or None. `audible`: ARGUS's voice is playing now."""
        now = time.time() if now is None else now
        sec = len(buf) / float(self.rate * self.width) if buf else 0.0
        if self.echo is None and sec > 0:
            self.echo = deque(maxlen=max(15, int(ECHO_WINDOW_S / sec)))
        e = rms(buf, self.width)
        self.last_level = e
        if audible:
            self.last_audible = now
        echoing = audible or now - self.last_audible < TAIL_S
        if not echoing:
            self.recent.append((now, e))
            while self.recent and now - self.recent[0][0] > 6.0:
                self.recent.popleft()
        if self._phrase is None:
            need = self.level(echoing)
            if e > need:
                self._phrase = {"bufs": list(self.pre) + [buf], "start": now - sec * (len(self.pre) + 1),
                                "speech_end": now, "loud_s": sec, "silent_s": 0.0, "len_s": sec,
                                "during": audible, "peak": e,
                                # ARGUS's voice not measured yet (its first line): this is almost surely
                                # that voice, so it is measured from this phrase too
                                "boot": echoing and (self.echo is None or len(self.echo) < 15)}
                self.pre.clear()
                self.on_start(echoing)
                return None
            self.pre.append(buf)
            while len(self.pre) > max(1, int(PRE_S / max(sec, 1e-3))):
                self.pre.popleft()
            # levels for the room and for ARGUS's voice (never from a phrase)
            if audible:
                if self.echo is not None:
                    self.echo.append(e)
            elif not echoing:
                self.quiet.append((now, e))
                while self.quiet and now - self.quiet[0][0] > QUIET_WINDOW_S:
                    self.quiet.popleft()
            if not echoing and e > 0.7 * need:
                self._near.append((now, e))
            while self._near and now - self._near[0][0] > 1.0:
                self._near.popleft()
            if len(self._near) * sec >= 0.6:
                self.on_near_miss(max(l for _, l in self._near), need)
                self._near.clear()
            return None

        p = self._phrase
        p["bufs"].append(buf)
        p["len_s"] += sec
        p["peak"] = max(p["peak"], e)
        if audible and p["boot"] and self.echo is not None:
            self.echo.append(e)
        loud = e > self.keep_level(echoing)
        if loud:
            p["loud_s"] += sec
            p["silent_s"] = 0.0
            p["speech_end"] = now
            p["during"] = p["during"] or audible  # (ARGUS starting in the pause after it does not count)
        else:
            p["silent_s"] += sec
        self.on_buffer(echoing)
        if p["silent_s"] < self.pause_s and p["len_s"] < self.max_s:
            return None
        self._phrase = None
        if p["loud_s"] < MIN_SPEECH_S:
            return None  # a click or a knock
        # drop the silence at the end, except a little
        keep = len(p["bufs"])
        extra = int(max(0.0, p["silent_s"] - KEEP_TAIL_S) / max(sec, 1e-3))
        keep = max(1, keep - extra)
        return Phrase(b"".join(p["bufs"][:keep]), p["start"], p["speech_end"], now, p["during"], p["peak"])

    @property
    def in_phrase(self):
        return self._phrase is not None


class MicListener:
    """Keeps one microphone stream open in its own thread and puts finished phrases in a queue.

    source_factory() returns a speech_recognition Microphone (used as a context manager: .stream, .CHUNK,
    .SAMPLE_RATE, .SAMPLE_WIDTH). enabled() -> bool (the mic button). audible() -> bool (ARGUS's voice is
    playing now). max_phrase_s() -> seconds for the next phrase."""

    def __init__(self, source_factory, phrases, enabled, audible, max_phrase_s, segmenter_kw=None, log=print,
                 busy=None, on_level=None):
        self.source_factory = source_factory
        self.phrases = phrases
        self.enabled = enabled
        self.audible = audible
        self.max_phrase_s = max_phrase_s
        self.segmenter_kw = segmenter_kw or {}
        self.log = log
        self.busy = busy or (lambda: False)
        self.on_level = on_level  # on_level(loudness, in_phrase, start_level): every buffer (the voice blob)
        self.seg = None
        self.running = True
        self.calibrated = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="argus-mic")

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        while self.running:
            if not self.enabled():
                time.sleep(0.2)
                continue
            try:
                with self.source_factory() as source:
                    self._read(source)
            except Exception as exc:
                self.log(f"[AUDIO] Microphone stream stopped ({type(exc).__name__}: {exc}); opening it again.")
                time.sleep(1.0)

    def _read(self, source):
        if self.seg is None:
            self.seg = Segmenter(source.SAMPLE_RATE, source.SAMPLE_WIDTH, **self.segmenter_kw)
            levels, t_end = [], time.time() + 1.0
            while time.time() < t_end:
                levels.append(rms(source.stream.read(source.CHUNK), source.SAMPLE_WIDTH))
            self.seg.calibrate(levels)
            self.log(f"[AUDIO] Microphone calibrated: room level {self.seg.room():.0f}, "
                     f"speech starts above {self.seg.quiet_level():.0f}.")
            self.calibrated.set()
        while self.running and self.enabled():
            buf = source.stream.read(source.CHUNK)
            if not self.seg.in_phrase:
                self.seg.max_s = self.max_phrase_s()
            phrase = self.seg.push(buf, time.time(), self.audible())
            if self.on_level is not None:
                try:
                    self.on_level(self.seg.last_level, self.seg.in_phrase, self.seg.quiet_level())
                except Exception:
                    pass
            if phrase is not None:
                phrase.busy = bool(self.busy())  # ARGUS answering or about to speak when it ended
                if self.phrases.full():
                    try:
                        self.phrases.get_nowait()  # (understanding fell behind: the oldest goes)
                    except Exception:
                        pass
                self.phrases.put((phrase, source.SAMPLE_RATE, source.SAMPLE_WIDTH))
