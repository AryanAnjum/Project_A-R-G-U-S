"""Record the phone apps' status sentences ("connected", "going to sleep", "torch on") in ARGUS's own voices.

The phones used to say these with the phone's own voice (Google's on Android, Apple's on the iPhone), so a
blind user heard two different people: the PC's voice for answers and the phone's for status. The apps now
play these recordings instead (StatusVoice.kt / StatusVoice.swift), in the same voice as the PC:
Bangla with models/voice/bn_male, English with the Piper voice the PC uses (en_US-ryan-medium).

    python tools/make_status_voice.py --apps ..\\A.R.G.U.S-Android

It reads every say("English", "Bangla") in the apps and writes:

    app/src/main/assets/status/bn/<key>.wav  and  .../status/en/<key>.wav      (Android)
    ios/ARGUS/StatusAudio/status-bn-<key>.wav  and  status-en-<key>.wav        (iPhone)

<key> is clip_key(english) (the same function as clipKey in the apps). Run it again after changing a sentence.
"""
import argparse
import glob
import io
import os
import re
import sys
import wave

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

# Sentences with a name in them (an app's name) use one recording without the name.
NAMED = {
    "app_not_found": ("I couldn't find that app on this phone.", "এই ফোনে অ্যাপটি পাইনি।"),
    "opening_app": ("Opening the app. To come back, open ARGUS again.", "অ্যাপটি খুলছি। ফিরে আসতে আবার আর্গাস খুলুন।"),
    "cant_open_app": ("I can't open that app on this iPhone. Ask Siri to open it.",
                      "এই আইফোনে আমি অ্যাপটি খুলতে পারি না। সিরিকে খুলতে বলুন।"),
    "app_not_installed": ("That app isn't installed on this iPhone.", "এই আইফোনে অ্যাপটি নেই।"),
}

_STR = r'"((?:[^"\\]|\\.)*)"'
_PAIR = re.compile(r"\bsay\(\s*" + _STR + r"\s*,\s*" + _STR, re.S)
_KT_IF = re.compile(r"\bsay\(\s*if \(\w+\) " + _STR + r" else " + _STR + r"\s*,\s*if \(\w+\) " + _STR + r" else " + _STR, re.S)
_SW_IF = re.compile(r"\bsay\(\s*\w+ \? " + _STR + r" : " + _STR + r"\s*,\s*\w+ \? " + _STR + r" : " + _STR, re.S)


def clip_key(english):
    """The same as clipKey() in StatusVoice.kt / StatusVoice.swift."""
    return re.sub(r"[^a-z0-9]+", "_", english.lower()).strip("_")[:48].rstrip("_")


def sentences(apps):
    found = {}
    files = glob.glob(os.path.join(apps, "app", "src", "main", "java", "**", "*.kt"), recursive=True)
    files += glob.glob(os.path.join(apps, "ios", "ARGUS", "*.swift"))
    for path in files:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        pairs = [m.groups() for m in _PAIR.finditer(text)]
        for m in list(_KT_IF.finditer(text)) + list(_SW_IF.finditer(text)):
            on_en, off_en, on_bn, off_bn = m.groups()
            pairs += [(on_en, on_bn), (off_en, off_bn)]
        for en, bn in pairs:
            if "$" in en or "\\(" in en:
                continue  # a name in it: one of NAMED
            found[clip_key(en)] = (en, bn)
    for key, pair in NAMED.items():
        found[key] = pair
    return found


def write(path, audio):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(audio)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apps", required=True, help="the A.R.G.U.S-Android repository (has app/ and ios/)")
    args = ap.parse_args()
    import argus_tts

    found = sentences(args.apps)
    android = os.path.join(args.apps, "app", "src", "main", "assets", "status")
    ios = os.path.join(args.apps, "ios", "ARGUS", "StatusAudio")
    for old in glob.glob(os.path.join(android, "*", "*.wav")) + glob.glob(os.path.join(ios, "*.wav")):
        os.remove(old)
    total = 0
    for key, (en, bn) in sorted(found.items()):
        for lang, text in (("bn", bn), ("en", en)):
            audio, mime = argus_tts.synthesize(text, lang, "+0%")
            if mime != "audio/wav":
                sys.exit(f"{lang} came from the online voice ({mime}); install Piper and its voice first.")
            with wave.open(io.BytesIO(audio)) as w:
                total += w.getnframes() / w.getframerate()
            write(os.path.join(android, lang, key + ".wav"), audio)
            write(os.path.join(ios, f"status-{lang}-{key}.wav"), audio)
        print(f"{key}: {en} | {bn}")
    print(f"{len(found)} sentences, {total:.0f} s of speech, in {android} and {ios}")


if __name__ == "__main__":
    main()
