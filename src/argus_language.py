"""Reply language for ARGUS: English or Bengali (Bangla).

The vision model, the walking guidance and the voice commands all work in English.
Bangla is the default language of every device and is used in every mode; pressing English
switches that device to English. Every sentence ARGUS is about to say to a Bangla listener is
turned into Bangla here, just before it is spoken:

    1. fixed sentences (mode names, guidance instructions, error messages) come from
       a hand-written table, so they are instant and always the same,
    2. obstacle warnings are built from a template and a small word list,
    3. everything else (the model's own answers) is translated online with Google Translate
       when the PC has internet (fast and accurate), otherwise by NLLB-200, a translation
       model that runs on this PC and is downloaded once.

Bangla questions (typed or spoken) are translated to English the same
way, so the model can answer them. Spoken Bangla commands ("থামো", "পথ দেখাও", ...) are
turned into the English commands by bangla_command(). "Hey Argus" is found in Bangla and English
speech in any spelling that sounds like it (find_wake()).

The translation model is downloaded by ARGUS itself into models/<model name>/ (about
2.5 GB, once, with a progress figure, and it resumes after an interruption). It does
not go through the Hugging Face cache, so it also works in the installed desktop app,
which runs the Hugging Face libraries in offline mode. A PC without internet can get
the folder copied from another PC.

Settings (environment variables):
    ARGUS_LANGUAGE            en | bn    language a device starts with (default en)
    ARGUS_TRANSLATE           auto | online | offline   (auto = online when it works, else NLLB)
    ARGUS_TRANSLATE_MODEL     Hugging Face id (default facebook/nllb-200-distilled-600M),
                              or the path of a folder that already holds the model
    ARGUS_TRANSLATE_DEVICE    auto | cuda | cpu   (auto = GPU when it has room, else the processor)
    ARGUS_TRANSLATE_BEAMS     beam size, 1 is fastest (default 2)
"""

import json
import os
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict

LANGUAGES = {"en": "English", "bn": "Bengali"}
NATIVE_NAMES = {"en": "English", "bn": "বাংলা"}
DEFAULT_LANGUAGE = os.getenv("ARGUS_LANGUAGE", "bn").lower()  # Bangla unless English is chosen
if DEFAULT_LANGUAGE in ("bangla", "bengali"):
    DEFAULT_LANGUAGE = "bn"
if DEFAULT_LANGUAGE not in LANGUAGES:
    DEFAULT_LANGUAGE = "bn"

MODEL_NAME = os.getenv("ARGUS_TRANSLATE_MODEL", "facebook/nllb-200-distilled-600M")
# auto: Google Translate while it answers (about 0.2 s a sentence, better Bangla), NLLB on this PC otherwise.
TRANSLATE_MODE = os.getenv("ARGUS_TRANSLATE", "auto").lower()
if TRANSLATE_MODE not in ("auto", "online", "offline"):
    TRANSLATE_MODE = "auto"
ONLINE_URL = os.getenv("ARGUS_TRANSLATE_URL", "https://translate.googleapis.com/translate_a/single")
ONLINE_TIMEOUT_S = 4.0
ONLINE_RETRY_S = 60.0  # after a failed online call, use the offline model this long before trying again
ONLINE_NAME = "online (Google Translate)"
DEVICE = os.getenv("ARGUS_TRANSLATE_DEVICE", "auto").lower()
BEAMS = max(1, int(os.getenv("ARGUS_TRANSLATE_BEAMS", "2")))
MIN_FREE_VRAM_GB = 1.8  # auto: less free VRAM than this and the translation model runs on the processor
NLLB_CODES = {"en": "eng_Latn", "bn": "ben_Beng", "de": "deu_Latn"}
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA_ROOT = os.path.abspath(os.getenv("ARGUS_HOME", REPO_ROOT))
MODELS_DIR = os.getenv("ARGUS_MODELS_DIR", os.path.join(DATA_ROOT, "models"))
HF_URL = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
# Files of an NLLB model on Hugging Face. The weights are whichever of the two exists.
NLLB_FILES = dict(required=["config.json", "tokenizer.json", "tokenizer_config.json"],
                  optional=["generation_config.json", "special_tokens_map.json", "sentencepiece.bpe.model"],
                  weights=["model.safetensors", "pytorch_model.bin"])

BENGALI_CHARS = re.compile("[\u0980-\u09FF]")  # the Bengali Unicode block
SWITCHED = {"bn": "ঠিক আছে, এখন থেকে আমি বাংলায় কথা বলব।", "en": "Okay, I will speak English now."}
SCOPE = "all"  # the chosen language is used in every mode (Screen, Live, Assistive and Sign)


def normalize_language(value):
    value = str(value or "").strip().lower()
    value = {"bangla": "bn", "bengali": "bn", "english": "en"}.get(value, value)
    return value if value in LANGUAGES else None


def has_bengali(text):
    """True when the text is written (mostly) in Bangla script."""
    letters = [c for c in text or "" if c.isalpha()]
    if not letters:
        return False
    return sum(1 for c in letters if BENGALI_CHARS.match(c)) >= 0.4 * len(letters)


# ------------------------------------------------------------------
# "Speak Bengali" / "speak English" (spoken or typed)
# ------------------------------------------------------------------
_BN_WORD = r"bangla|bengali|bangali|bangala|bengoli|bengal|bangladeshi"
_LANG = rf"(?P<lang>{_BN_WORD}|english)"
_WAKE = (r"(?:(?:hey|ok|okay|hi)\s+)?(?:argus\s+)?(?:(?:now|so|and|okay|ok|from now on|please)\s+)*"
         r"(?:can you\s+|could you\s+|will you\s+|i want you to\s+|lets\s+)?")
_TAIL = r"(?:\s+(?:language|mode|now|please|from now on|to me|only))*"
LANGUAGE_COMMAND = re.compile(
    rf"^{_WAKE}(?:"
    rf"(?:speak|talk|reply|answer|respond|say it|tell me)(?:\s+to me)?\s+(?:in\s+)?{_LANG}{_TAIL}"
    rf"|(?:switch|change|set|turn)\s+(?:the\s+|your\s+)?(?:language|voice|speech)\s+(?:to|into)\s+{_LANG.replace('lang', 'l2')}{_TAIL}"
    rf"|(?:switch|change|go)\s+(?:back\s+)?(?:to|into)\s+{_LANG.replace('lang', 'l3')}(?:\s+(?:language|voice|speech))?{_TAIL}"
    rf"|{_LANG.replace('lang', 'l4')}\s+(?:language|voice|speech|mode){_TAIL}"
    rf"|(?:in\s+)?{_LANG.replace('lang', 'l5')}\s+(?:please|now)(?:\s+(?:please|now))*"
    rf")$")


def parse_language_command(text):
    """'speak Bengali', 'switch language to English', 'Bangla language' -> "bn" / "en", else None.
    `text` is lower-case with punctuation removed (the server's normalize_command_text)."""
    m = LANGUAGE_COMMAND.match(" ".join((text or "").lower().split()))
    if not m:
        return None
    word = next(v for v in m.groupdict().values() if v)
    return "en" if word == "english" else "bn"


# ------------------------------------------------------------------
# Spoken Bangla commands (ARGUS listens in Bangla while Bangla is chosen)
# ------------------------------------------------------------------
# Speech recognition writes "Hey Argus" in Bangla letters, or keeps "Argus" in English letters.
ARGUS_BN = ["আর্গাস", "আরগাস", "আর্গুস", "আরগুস", "আর্গোস", "আরগোস", "আর্গস", "আরগস", "আর্গাছ", "আগাস",
            "আর্গাসকে", "আর্গাসের", "argus", "argas", "argos"]
WAKE_PREFIX_BN = ["হেই", "হে", "হাই", "হ্যালো", "হেলো", "ওকে", "ওহে", "এই", "hey", "hi", "hello", "ok", "okay"]
_POLITE_BN = ["প্লিজ", "দয়া করে", "দয়া করে", "একটু", "এখন", "please"]

# Bangla phrase -> the English command the rest of ARGUS understands.
_COMMANDS_BN = {
    "stop": ["থামো", "থামুন", "থাম", "থামাও", "থামান", "থেমে যাও", "থেমে যান", "চুপ", "চুপ করো", "চুপ করুন",
             "চুপ কর", "কথা বন্ধ করো", "কথা বন্ধ করুন", "বন্ধ করো", "বন্ধ করুন", "স্টপ", "ওকে স্টপ", "যথেষ্ট",
             "আর না", "অপেক্ষা করো", "অপেক্ষা করুন"],
    "goodbye": ["বিদায়", "বিদায়", "আল্লাহ হাফেজ", "আল্লাহ হাফিজ", "খোদা হাফেজ", "বাই", "বাই বাই", "গুডবাই",
                "গুড বাই", "টাটা", "ঘুমাও", "ঘুমান", "ঘুমিয়ে পড়ো", "ঘুমিয়ে পড়ুন", "আজ এই পর্যন্ত"],
    "stop guiding": ["গাইড বন্ধ করো", "গাইড বন্ধ করুন", "গাইড বন্ধ", "গাইড থামাও", "গাইড থামান", "গাইডিং বন্ধ করো",
                     "গাইডিং বন্ধ করুন", "পথ দেখানো বন্ধ করো", "পথ দেখানো বন্ধ করুন", "পথ দেখানো থামাও",
                     "স্টপ গাইডিং", "আমি পৌঁছে গেছি", "পৌঁছে গেছি"],
    # (a walk test said "guide me" in English: the Bangla recognizer wrote only "গাইড", which was taken as a
    # question; English said to it comes back in Bangla letters)
    "guide me": ["পথ দেখাও", "পথ দেখান", "আমাকে পথ দেখাও", "আমাকে পথ দেখান", "রাস্তা দেখাও", "রাস্তা দেখান",
                 "আমাকে রাস্তা দেখাও", "আমাকে রাস্তা দেখান", "গাইড করো", "গাইড করুন", "আমাকে গাইড করো",
                 "আমাকে গাইড করুন", "গাইড মি", "গাইড শুরু করো", "গাইড শুরু করুন", "পথ দেখানো শুরু করো",
                 "আমাকে নিয়ে চলো", "আমাকে নিয়ে চলুন", "গাইড", "গাইড মে", "গাইড মী", "গাইডমি", "গাইড মি নাও",
                 "গাইড মি নাউ", "গাইডিং", "গাইড শুরু", "গাইডিং শুরু করো", "গাইডিং শুরু করুন", "স্টার্ট গাইড",
                 "স্টার্ট গাইডিং", "স্টার্ট গাইড মি", "পথ দেখিয়ে দাও", "পথ দেখিয়ে দিন", "রাস্তা দেখিয়ে দাও",
                 "রাস্তা দেখিয়ে দিন", "আমাকে পথ দেখিয়ে দাও", "আমাকে পথ দেখিয়ে দিন", "পথ দেখাও তো",
                 "হাঁটতে সাহায্য করো", "হাঁটতে সাহায্য করুন"],
    "say that again": ["আবার বলো", "আবার বলুন", "আরেকবার বলো", "আরেকবার বলুন", "আবার বল", "কী বললে", "কি বললে",
                       "কী বললেন", "কি বললেন", "বুঝিনি আবার বলো", "বুঝিনি আবার বলুন", "আবার বলবে"],
    "speak english": ["ইংরেজিতে বলো", "ইংরেজিতে বলুন", "ইংরেজিতে কথা বলো", "ইংরেজিতে কথা বলুন", "ইংলিশে বলো",
                      "ইংলিশে বলুন", "ইংলিশে কথা বলো", "ইংলিশে কথা বলুন", "ইংরেজি", "ইংলিশ", "স্পিক ইংলিশ"],
    "speak bengali": ["বাংলায় বলো", "বাংলায় বলুন", "বাংলায় কথা বলো", "বাংলায় কথা বলুন"],
    "found it": ["পেয়েছি", "পেয়ে গেছি", "খুঁজে পেয়েছি", "খুঁজে পেয়ে গেছি", "হাতে পেয়েছি", "ধরেছি", "পেয়েছি ধন্যবাদ"],
}
_PUNCT_BN = re.compile(r"[।॥.,!?;:'\"()\[\]{}\-–—…]+")


def normalize_bn(text):
    """Lower case, punctuation (also the Bangla full stop) removed, single spaces."""
    text = unicodedata.normalize("NFC", text or "")  # one spelling for letters like য়, which have two
    return " ".join(_PUNCT_BN.sub(" ", text.lower()).split())


_COMMAND_LOOKUP = {normalize_bn(p): cmd for cmd, phrases in _COMMANDS_BN.items() for p in phrases}
_WAKE_FORMS = sorted({f"{pre} {a}" for pre in WAKE_PREFIX_BN for a in ARGUS_BN} | set(ARGUS_BN),
                     key=len, reverse=True)


# "Hey Argus" said to a Bangla recognizer comes back in many spellings (হেই আর্গাস, হে আগাস, আরিগাস, agus,
# augus...). Each word is written out in rough Latin letters and compared with the sound of "argus", so
# spellings nobody listed still wake ARGUS. The same rule is in the phone apps (Commands.kt, Commands.swift).
_BN_LATIN = {
    "অ": "a", "আ": "a", "ই": "i", "ঈ": "i", "উ": "u", "ঊ": "u", "ঋ": "ri", "এ": "e", "ঐ": "oi", "ও": "o", "ঔ": "ou",
    "া": "a", "ি": "i", "ী": "i", "ু": "u", "ূ": "u", "ৃ": "ri", "ে": "e", "ৈ": "oi", "ো": "o", "ৌ": "ou",
    "ক": "k", "খ": "kh", "গ": "g", "ঘ": "gh", "ঙ": "ng", "চ": "c", "ছ": "ch", "জ": "j", "ঝ": "jh", "ঞ": "n",
    "ট": "t", "ঠ": "th", "ড": "d", "ঢ": "dh", "ণ": "n", "ত": "t", "থ": "th", "দ": "d", "ধ": "dh", "ন": "n",
    "প": "p", "ফ": "f", "ব": "b", "ভ": "bh", "ম": "m", "য": "j", "র": "r", "ল": "l", "শ": "s", "ষ": "s",
    "স": "s", "হ": "h", "ড়": "r", "ঢ়": "r", "য়": "y", "ৎ": "t", "ং": "ng", "ঃ": "h",
}
_WAKE_PREFIX_LATIN = {"hey", "hei", "he", "hi", "hai", "hay", "hello", "helo", "halo", "hallo", "hailo", "ok", "oke",
                      "okay", "okey", "oky", "yo", "ohe", "oi", "ei", "ay"}
# a / o / e (+ u, i) + optional r(+vowel) + g + vowel(s) + s, or "ark" + vowel + s; then maybe t / ke / er / re.
# The s may come out as ch / j / z: Google's Bangla recognizer writes "Hey Argus" as হেয়ার গাছ ("hair tree").
_ARGUS_SOUND = re.compile(r"^(?:[aoe][ui]?(?:r[aoui]?)?g|[aoe]rk)[aoui]{1,2}(?:s|sh|ch|c|j|z)(?:t|ke|er|re)?$")
# "hey" glued to the start of "argus": হেয়ার গাছ -> heyar + gach -> hey + argach
_GLUED_PREFIXES = ("hey", "hei", "hay", "hai", "he", "hi", "ei")
_ARGUS_EXACT = {"artis", "argis", "ourguess", "areguess", "augustus"}


def to_latin(word):
    """Rough Latin spelling of one word (Bangla letters written out, Latin kept): আর্গাস -> argas."""
    word = unicodedata.normalize("NFC", word or "").lower()
    out, i = [], 0
    while i < len(word):
        c = word[i]
        nxt = word[i + 1] if i + 1 < len(word) else ""
        if c == "\u09cd" and nxt == "য":   # ্য (ya-phala) only colours the vowel: অ্যা -> a
            i += 2
            continue
        if nxt == "\u09bc":                 # nukta: য় ড় ঢ়
            out.append(_BN_LATIN.get(c + nxt, ""))
            i += 2
            continue
        out.append(_BN_LATIN.get(c, c if "a" <= c <= "z" else ""))
        i += 1
    return "".join(out)


def _squeeze(text):
    return re.sub(r"(.)\1+", r"\1", text)


def _argus_latin(latin):
    w = _squeeze(latin)
    return bool(w) and (w in _ARGUS_EXACT or bool(_ARGUS_SOUND.match(w)))


def is_argus_word(word):
    """True for a word that sounds like "Argus" (argus, agus, augus, arigus, agas, আর্গাস, আগাস, গাছ-ending...)."""
    return _argus_latin(to_latin(word))


def find_wake(text):
    """'হেই আর্গাস, সামনে কী আছে?' -> (True, 'সামনে কী আছে'); 'hey agus what is this' -> (True, 'what is this').
    The wake word must start the phrase, after at most two words like hey / hi / ok / হেই / এই.
    Returns (False, text) without a wake word. The rest is lower case without punctuation."""
    words = normalize_bn(text).split()
    i = 0
    while i < len(words) and i < 2 and to_latin(words[i]) in _WAKE_PREFIX_LATIN:
        i += 1
    if i < len(words):
        if is_argus_word(words[i]):
            return True, " ".join(words[i + 1:])
        if i + 1 < len(words) and is_argus_word(words[i] + words[i + 1]):  # "ar gus", "আর গাস"
            return True, " ".join(words[i + 2:])
        if i == 0:  # "hey" and the start of "argus" heard as one word: হেয়ার গাছ (heyar gach), heyargas
            first = to_latin(words[0])
            for p in _GLUED_PREFIXES:
                if first.startswith(p) and len(first) > len(p):
                    rest = first[len(p):]
                    if _argus_latin(rest):
                        return True, " ".join(words[1:])
                    if len(words) > 1 and _argus_latin(rest + to_latin(words[1])):
                        return True, " ".join(words[2:])
    return False, " ".join(words)


def bangla_wake(text):
    """'হেই আর্গাস, সামনে কী আছে?' -> (True, 'সামনে কী আছে'). (False, text) without a wake word."""
    t = normalize_bn(text)
    for wake in _WAKE_FORMS:
        if t == wake:
            return True, ""
        if t.startswith(wake + " "):
            return True, t[len(wake) + 1:].strip()
    return find_wake(t)


# Switching modes in Bangla: "লাইভ মোডে যাও", "সাইন মোড চালু করো", "বাংলা সাইন মোড", "সহায়ক মোডে চলো".
_MODE_STEMS_BN = [("sign", ("সাইন", "ইশারা", "সাংকেতিক")), ("live", ("লাইভ",)), ("screen", ("স্ক্রিন", "স্ক্রীন")),
                  ("assistive", ("অ্যাসিস্ট", "এসিস্ট", "অ্যাসিস্টেন্ট", "সহায়ক", "সহায়ক", "সাহায্যকারী", "ব্লাইন্ড"))]
_MODE_WORDS_BN = {"মোড", "মোডে", "মোডটা", "মোডটি", "মুড", "মুডে", "মোডেতে"}
_SWITCH_WORDS_BN = {"যাও", "যান", "চলো", "চলুন", "চল", "চালু", "করো", "করুন", "কর", "দাও", "দিন", "খোলো", "খুলুন",
                    "অন", "নাও", "নিন", "চেঞ্জ", "সুইচ", "পরিবর্তন", "বদলাও", "বদলান", "টু", "ওপেন", "স্টার্ট", "শুরু",
                    "ব্যবহার", "নিয়ে", "নিয়ে", "আমাকে", "এখন", "প্লিজ", "একটু", "ভাষা", "ল্যাঙ্গুয়েজ", "এ", "তে", "এর", "কে",
                    "দয়া", "দয়া", "করে"}
_SIGN_LANG_BN = {"বাংলা": "bangla", "বাংলায়": "bangla", "বাংলায়": "bangla", "জার্মান": "german"}


def bangla_mode_command(t):
    """'লাইভ মোডে যাও' -> 'live mode'; 'বাংলা সাইন মোড চালু করো' -> 'bangla sign mode'; else None."""
    words = normalize_bn(t).split()
    mode, lang, said_mode, extra = None, "", False, 0
    for w in words:
        hit = next((m for m, stems in _MODE_STEMS_BN if any(w.startswith(s) for s in stems)), None)
        if hit:
            if mode and hit != mode:
                return None
            mode = hit
        elif w in _MODE_WORDS_BN:
            said_mode = True
        elif w in _SIGN_LANG_BN:
            lang = _SIGN_LANG_BN[w]
        elif w not in _SWITCH_WORDS_BN:
            extra += 1
    if not mode or extra > 1 or not (said_mode or len(words) > 1):
        return None
    return f"{lang} sign mode" if mode == "sign" and lang else f"{mode} mode"


# English said to the Bangla recognizer comes back in Bangla letters ("চেঞ্জ টু লাইভ মোড"). When every word is
# one of these, the English is put back together, so English commands work while Bangla is chosen.
_ENGLISH_IN_BANGLA = {
    "চেঞ্জ": "change", "সুইচ": "switch", "টু": "to", "গো": "go", "লাইভ": "live", "সাইন": "sign", "স্ক্রিন": "screen",
    "স্ক্রীন": "screen", "অ্যাসিস্টিভ": "assistive", "এসিস্টিভ": "assistive", "অ্যাসিস্টেড": "assistive",
    "মোড": "mode", "মুড": "mode", "গাইড": "guide", "মি": "me", "স্টপ": "stop", "গাইডিং": "guiding", "রিড": "read",
    "দিস": "this", "দ্যাট": "that", "হোয়াট": "what", "হোয়াট": "what", "ওয়াট": "what", "ইজ": "is", "ইন": "in",
    "ফ্রন্ট": "front", "অফ": "off", "দ্য": "the", "দা": "the", "ডোর": "door", "উইন্ডো": "window", "টর্চ": "torch",
    "অন": "on", "ক্যামেরা": "camera", "ফাউন্ড": "found", "ইট": "it", "রিপিট": "repeat", "স্পিক": "speak",
    "ইংলিশ": "english", "বেঙ্গলি": "bengali", "প্লিজ": "please", "ওপেন": "open", "টার্ন": "turn", "ফাইন্ড": "find",
    "মাই": "my", "হোয়্যার": "where", "হোয়ার": "where", "হয়্যার": "where", "চেয়ার": "chair", "টেবিল": "table",
    "ফ্যান": "fan", "লাইট": "light", "অ্যাম": "am", "আই": "i", "লুকিং": "looking", "অ্যাট": "at", "ফর": "for",
    "হাউ": "how", "মাচ": "much", "মানি": "money", "কালার": "colour", "গুডবাই": "goodbye", "বাই": "bye",
    "স্লিপ": "sleep", "অ্যাগেইন": "again", "সে": "say", "সেই": "say", "ওকে": "okay", "সাইড": "side",
    "টক": "talk", "টকইন": "talk in", "নাউ": "now", "বাংলা": "bangla", "বাংলায়": "bangla", "বেঙ্গলী": "bengali",
    "ইংলিশে": "english", "ইউজ": "use", "ব্লাইন্ড": "blind", "হেল্প": "help", "মোডে": "mode", "রিপ্লাই": "reply",
    "আনসার": "answer", "ইনটু": "into", "ব্যাক": "back", "স্টার্ট": "start", "লেটস": "lets", "ওয়াক": "walk",
    "নেভিগেট": "navigate", "নেভিগেশন": "navigation", "অ্যাসিস্ট": "assist", "এসিস্ট": "assist",
    "ডেস্কটপ": "desktop", "কম্পিউটার": "computer", "হে": "hey", "হেই": "hey", "হাই": "hi",
}
# Close spellings of those words: Google's Bangla recognizer wrote "guide me" as "গাইট মি" (ট for ড), and a
# test's "guide me" went to the model as a question. Words are compared by their rough sound.


def _sound_key(word):
    k = to_latin(word)
    for a, b in (("th", "t"), ("dh", "d"), ("kh", "k"), ("gh", "g"), ("bh", "b"), ("ph", "f"), ("sh", "s"),
                 ("ch", "c"), ("jh", "j"), ("d", "t"), ("z", "j"), ("w", "o"), ("y", "i"), ("ee", "i"), ("oo", "u")):
        k = k.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", k)


_ENGLISH_BY_SOUND = {}


def _english_word(w):
    if w in _ENGLISH_IN_BANGLA:
        return _ENGLISH_IN_BANGLA[w]
    if not _ENGLISH_BY_SOUND:
        for bn, en in _ENGLISH_IN_BANGLA.items():
            _ENGLISH_BY_SOUND.setdefault(_sound_key(bn), en)
    key = _sound_key(w)
    return _ENGLISH_BY_SOUND.get(key) if len(key) >= 2 else None


def english_in_bangla(t):
    """'চেঞ্জ টু লাইভ মোড' -> 'change to live mode' when every word is English written in Bangla letters."""
    words = normalize_bn(t).split()
    if len(words) < 2:
        return None
    english = [_english_word(w) for w in words]
    if any(e is None for e in english):
        return None
    return re.sub(r"\bfront off\b", "front of", " ".join(english))


def bangla_command(text):
    """A spoken or typed Bangla command -> the English command ("stop", "guide me", "live mode", ...), else None.
    A wake word in front ("হেই আর্গাস থামো") is allowed, and so are one or two misheard words in front of a
    known command (the recognizer's garbled "Hey Argus")."""
    _, t = bangla_wake(text)
    for word in _POLITE_BN:
        if t.startswith(word + " "):
            t = t[len(word) + 1:]
        if t.endswith(" " + word):
            t = t[:-len(word) - 1]
    t = t.strip()
    found = _COMMAND_LOOKUP.get(t) or bangla_mode_command(t) or english_in_bangla(t)
    if found:
        return found
    words = t.split()
    for k in (1, 2):
        if len(words) - k >= 2:  # the command left must be at least two words ("পথ দেখাও")
            found = _COMMAND_LOOKUP.get(" ".join(words[k:]))
            if found:
                return found
    return None


def _device_rx(word, thing_en, verb_en, thing_bn, verb_bn):
    tail_en = r"(?: (?:koro|karo|kor|kar|koren|korun|kore dao|kore den|kore din|den|din|dao|do))?"
    tail_bn = r"(?: (?:করো|করুন|কর|করে দাও|করে দিন|করে দে|দাও|দিন|দে))?"
    pattern = (rf"^(?:please |প্লিজ |আমার )?(?:(?:turn|switch) {word} (?:the |my )?{thing_en}"
               rf"|(?:turn|switch) (?:the |my )?{thing_en} {word}"
               rf"|(?:the |my )?{thing_en}(?: ta| ti)? {verb_en}{tail_en}"
               rf"|{thing_bn}(?: ?(?:টা|টি))? {verb_bn}{tail_bn})$")
    return re.compile(unicodedata.normalize("NFC", pattern))


_TORCH_EN = r"(?:torch|tourch|torch light|flash light|flashlight|flash|light)"
_TORCH_BN = r"(?:টর্চ|টর্চলাইট|টর্চ লাইট|টচ|ফ্ল্যাশ|ফ্লাশ|ফ্ল্যাশলাইট|ফ্ল্যাশ লাইট|লাইট|বাতি|আলো)"
# The phone's own commands, as in the phone apps' Commands.kt / Commands.swift: the PC only needs to know them
# to pick the Bangla words over Google's English spelling of them ("torch jalao").
_DEVICE_COMMANDS = [
    ("torch on", _device_rx("on", _TORCH_EN, r"(?:on|jal\w*|jwal\w*|jol\w*|jel\w*|chal\w*)",
                            _TORCH_BN, r"(?:অন|চালু|জ্বাল\S*|জাল\S*|জ্বেল\S*|জেল\S*)")),
    ("torch off", _device_rx("off", _TORCH_EN, r"(?:off|of|nev\w*|neb\w*|nib\w*|niv\w*|bon\w*|bandh\w*|band)",
                             _TORCH_BN, r"(?:অফ|বন্ধ|নেভ\S*|নিভ\S*)")),
    ("camera on", _device_rx("on", "camera", r"(?:on|chal\w*|khol\w*|open)",
                             r"(?:ক্যামেরা|কেমেরা)", r"(?:অন|চালু|খোল\S*|খুল\S*)")),
    ("camera off", _device_rx("off", "camera", r"(?:off|of|bon\w*|bandh\w*|band|close)",
                              r"(?:ক্যামেরা|কেমেরা)", r"(?:অফ|বন্ধ)")),
]


def phone_device_command(text):
    """'টর্চ জ্বালাও' / 'torch jalao' / 'Hey Argus, camera off' -> 'torch on' / 'camera off'; else None."""
    _, t = bangla_wake(text)
    for name, rx in _DEVICE_COMMANDS:
        if rx.match(t):
            return name
    return None


# ------------------------------------------------------------------
# Fixed sentences
# ------------------------------------------------------------------
PHRASES_BN = {
    # modes
    "Screen mode.": "স্ক্রিন মোড।",
    "Live mode.": "লাইভ মোড।",
    "Assistive mode.": "সহায়ক মোড।",
    "Sign mode.": "সাইন মোড।",
    "Sign mode, Bangla.": "সাইন মোড, বাংলা।",
    "Sign mode, German.": "সাইন মোড, জার্মান।",
    # general
    "Ready.": "প্রস্তুত।",
    "I haven't said anything yet.": "আমি এখনো কিছু বলিনি।",
    "Sorry, something went wrong while answering.": "দুঃখিত, উত্তর দিতে গিয়ে একটি সমস্যা হয়েছে।",
    "Sorry, I didn't get a clear answer.": "দুঃখিত, আমি পরিষ্কার উত্তর পাইনি।",
    "Please ask me again.": "অনুগ্রহ করে আবার জিজ্ঞাসা করুন।",
    "Sorry, I could not answer in time.": "দুঃখিত, সময়মতো উত্তর দিতে পারিনি।",
    "Okay, I will speak English now.": "ঠিক আছে, এখন থেকে আমি ইংরেজিতে কথা বলব।",
    "Okay. I will speak Bangla in Assistive mode.": "ঠিক আছে। সহায়ক মোডে আমি বাংলায় কথা বলব।",
    "Awake.": "আমি শুনছি।",
    # sign language
    "I'm not sure.": "আমি নিশ্চিত নই।",
    "Please sign again.": "অনুগ্রহ করে আবার সাইন করুন।",
    # cameras
    "I can't see your phone's screen.": "আমি আপনার ফোনের স্ক্রিন দেখতে পাচ্ছি না।",
    "Tap Share screen in the ARGUS app, then ask again.": "আর্গাস অ্যাপে শেয়ার স্ক্রিন চাপুন, তারপর আবার জিজ্ঞাসা করুন।",
    "I can't see the screen right now.": "আমি এখন স্ক্রিন দেখতে পাচ্ছি না।",
    "I can't see the head-mount camera.": "আমি হেড-মাউন্ট ক্যামেরা দেখতে পাচ্ছি না।",
    "Check that it is plugged into the PC.": "এটি কম্পিউটারে লাগানো আছে কি না দেখুন।",
    "I can't see the phone's camera.": "আমি ফোনের ক্যামেরা দেখতে পাচ্ছি না।",
    "Open the ARGUS app on the phone, or pick another camera.": "ফোনে আর্গাস অ্যাপ খুলুন, অথবা অন্য ক্যামেরা বেছে নিন।",
    "I can't see the camera right now.": "আমি এখন ক্যামেরা দেখতে পাচ্ছি না।",
    "Turn the camera on and ask again.": "ক্যামেরা চালু করে আবার জিজ্ঞাসা করুন।",
    # walking guidance (the commands stay English words, written in Bangla letters so the voice can say them)
    "Guiding you.": "আমি আপনাকে পথ দেখাচ্ছি।",
    "Hold the camera at chest height, pointing ahead.": "ক্যামেরা বুকের উচ্চতায় সামনের দিকে ধরে রাখুন।",
    "Say stop guiding when you arrive.": "পৌঁছে গেলে বলুন, গাইড বন্ধ করো।",
    "I can't see the camera, so I stopped guiding.": "আমি ক্যামেরা দেখতে পাচ্ছি না, তাই পথ দেখানো বন্ধ করেছি।",
    "Turn the camera on and say guide me.": "ক্যামেরা চালু করে বলুন, পথ দেখাও।",
    "Okay, I stopped guiding.": "ঠিক আছে, পথ দেখানো বন্ধ করেছি।",
    "Careful!": "সাবধান!",
    "Stand still until it passes.": "এটি চলে না যাওয়া পর্যন্ত স্থির হয়ে দাঁড়িয়ে থাকুন।",
    "Move a little to your left to go around it.": "এটি এড়াতে একটু বাম দিকে সরে যান।",
    "Move a little to your right to go around it.": "এটি এড়াতে একটু ডান দিকে সরে যান।",
    "Slow down and stand still, I will check again.": "ধীরে চলুন এবং স্থির হয়ে দাঁড়ান, আমি আবার দেখছি।",
    "The road is on your left, keep to the right.": "রাস্তা আপনার বাম দিকে, ডান দিক ঘেঁষে চলুন।",
    "The road is on your right, keep to the left.": "রাস্তা আপনার ডান দিকে, বাম দিক ঘেঁষে চলুন।",
    "The way ahead looks clear, keep walking.": "সামনের পথ পরিষ্কার, হাঁটতে থাকুন।",
    "The way ahead is clear.": "সামনের পথ পরিষ্কার।",
    "Reach out for the handle.": "হাত বাড়িয়ে দরজার হাতলটি খুঁজুন।",
    "The handle is on your left.": "হাতলটি আপনার বাম দিকে।",
    "The handle is on your right.": "হাতলটি আপনার ডান দিকে।",
    "Keep walking slowly.": "ধীরে ধীরে হাঁটতে থাকুন।",
    "Stop.": "থামুন।",
    # finding things ("where is the door?")
    "Reach out slowly, it is right in front of you.": "ধীরে ধীরে হাত বাড়ান, এটি ঠিক আপনার সামনে।",
    "Walk slowly toward it, I will keep telling you.": "ধীরে ধীরে এর দিকে হাঁটুন, আমি বলতে থাকব।",
    "Turn a little to your left, then walk slowly toward it.": "একটু বাম দিকে ঘুরুন, তারপর ধীরে ধীরে এর দিকে হাঁটুন।",
    "Turn a little to your right, then walk slowly toward it.": "একটু ডান দিকে ঘুরুন, তারপর ধীরে ধীরে এর দিকে হাঁটুন।",
    "Turn slowly to your right, and I will tell you when I see it.": "ধীরে ধীরে ডান দিকে ঘুরুন, দেখতে পেলেই আমি বলব।",
    "Turn slowly back.": "ধীরে ধীরে আগের দিকে ঘুরুন।",
    "Keep turning slowly.": "ধীরে ধীরে ঘুরতে থাকুন।",
    "Try another room, or ask me again.": "অন্য ঘরে চেষ্টা করুন, অথবা আমাকে আবার জিজ্ঞাসা করুন।",
    "Great, you found it.": "চমৎকার, আপনি এটি পেয়ে গেছেন।",
    "It is too dark for me to see.": "এখানে খুব অন্ধকার, আমি দেখতে পাচ্ছি না।",
    # short walking guidance (a blind tester asked for "thamo, shamne deyal" / "dane agao" / "poth clear,
    # shoja hato"); "Wall ahead." -> "সামনে দেয়াল।" comes from _AHEAD below
    "Stop!": "থামুন!",
    "Go left.": "বামে এগোন।",
    "Go right.": "ডানে এগোন।",
    "Stand still.": "দাঁড়ান।",
    "Path clear, walk straight.": "পথ পরিষ্কার, সোজা হাঁটুন।",
    "Handle on your left.": "হাতল বামে।",
    "Handle on your right.": "হাতল ডানে।",
    "Reach for the handle.": "হাতল খুঁজুন।",
    "Road on your left, keep right.": "রাস্তা বামে, ডানে থাকুন।",
    "Road on your right, keep left.": "রাস্তা ডানে, বামে থাকুন।",
    "Too dark to see.": "খুব অন্ধকার, দেখতে পাচ্ছি না।",
    "Turn on the light, or say torch on.": "লাইট জ্বালান, বা বলুন টর্চ জ্বালাও।",
    "Reach out, it is right there.": "হাত বাড়ান, ঠিক সামনেই।",
    "Walk straight.": "সোজা হাঁটুন।",
    "Turn left.": "বামে ঘুরুন।",
    "Turn right.": "ডানে ঘুরুন।",
    "Turn a little left.": "একটু বামে ঘুরুন।",
    "Turn a little right.": "একটু ডানে ঘুরুন।",
    "Turn slowly right.": "ধীরে ডানে ঘুরুন।",
    "Try another room.": "অন্য ঘরে চেষ্টা করুন।",
    "I can't tell which room this is.": "এটা কোন ঘর, বুঝতে পারছি না।",
    "You are outside.": "আপনি বাইরে আছেন।",
    "Yes, you are outside.": "হ্যাঁ, আপনি বাইরে আছেন।",
    "No, you seem to be outside.": "না, মনে হচ্ছে আপনি বাইরে আছেন।",
    "Turn on the room light, or say torch on.": "ঘরের লাইট জ্বালান, অথবা বলুন টর্চ জ্বালাও।",
    # "How far is the PC?" and "Am I through the door?"
    "Turn slowly and ask again.": "আস্তে ঘুরে আবার জিজ্ঞেস করুন।",
    "You are at the door.": "আপনি দরজার সামনে।",
    "Not yet.": "এখনো না।",
    "No door in front of you.": "সামনে কোনো দরজা নেই।",
    # where the user is (argus_scene): no road talk indoors
    "You are indoors.": "আপনি ঘরের ভেতরে আছেন।",
    "There is no road here.": "এখানে কোনো রাস্তা নেই।",
    "No road or cars here.": "এখানে রাস্তা বা গাড়ি নেই।",
    "Now outside.": "এখন বাইরে।",
    "Now indoors.": "এখন ঘরের ভেতরে।",
    "You seem to be outside.": "মনে হচ্ছে আপনি বাইরে আছেন।",
    "Point the camera at the road and ask again.": "ক্যামেরা রাস্তার দিকে ধরে আবার জিজ্ঞেস করুন।",
    # people very close ahead (the obstacle detector): "Stop! Person ahead." and, if they stay, "Go left."
    "Person ahead.": "সামনে একজন মানুষ।",
    "People ahead.": "সামনে মানুষ আছে।",
    # stairs: no side, the walker decides whether to take them
    "Stairs ahead, going up.": "সামনে উপরে ওঠার সিঁড়ি।",
    "Stairs ahead, going down.": "সামনে নিচে নামার সিঁড়ি।",
    "Stairs ahead.": "সামনে সিঁড়ি।",
    "Zebra crossing ahead.": "সামনে জেব্রা ক্রসিং।",
}
# Calm walking guidance names only these things ("Ahead, door." -> "সামনে দরজা।", allnew.CALM_THINGS)
CALM_BN = {
    "escalator": "চলন্ত সিঁড়ি", "lift": "লিফট", "glass door": "কাঁচের দরজা", "closed door": "বন্ধ দরজা",
    "open door": "খোলা দরজা", "door": "দরজা", "gate": "গেট", "ramp": "ঢালু পথ", "pillar": "পিলার", "pole": "খুঁটি",
    "wall": "দেয়াল", "shop": "দোকান", "table": "টেবিল", "bench": "বেঞ্চ", "chairs": "চেয়ার", "railing": "রেলিং",
    "plants": "গাছ", "dustbin": "ডাস্টবিন", "water": "পানি", "bus": "বাস", "truck": "ট্রাক", "car": "গাড়ি",
    "rickshaw": "রিকশা", "motorbike": "মোটরসাইকেল", "road": "রাস্তা",
    "bed": "খাট", "sofa": "সোফা", "sink": "বেসিন", "toilet": "টয়লেট", "fridge": "ফ্রিজ", "cupboard": "আলমারি",
    "window": "জানালা", "TV": "টিভি", "curtain": "পর্দা", "counter": "কাউন্টার", "door handle": "দরজার হাতল",
    "zebra crossing": "জেব্রা ক্রসিং", "traffic light": "ট্রাফিক সিগন্যাল", "street light": "রোড লাইট",
    "construction": "নির্মাণকাজ", "scooter": "স্কুটার",
}
for _word, _bn in CALM_BN.items():
    PHRASES_BN[f"Ahead, {_word}."] = f"সামনে {_bn}।"
    PHRASES_BN[f"On your left, {_word}."] = f"বামে {_bn}।"
    PHRASES_BN[f"On your right, {_word}."] = f"ডানে {_bn}।"
# People: how many, and what they are doing (argus_obstacles.PeopleWatch): "Two people ahead, walking away."
PEOPLE_COUNT_BN = {"One person": "একজন মানুষ", "Two people": "দুইজন মানুষ", "Three people": "তিনজন মানুষ",
                   "Four people": "চারজন মানুষ", "Many people": "অনেক মানুষ"}
for _who, _bn in PEOPLE_COUNT_BN.items():
    PHRASES_BN[f"{_who} ahead."] = f"সামনে {_bn}।"
    PHRASES_BN[f"{_who} ahead, walking away."] = f"সামনে {_bn}, হেঁটে চলে যাচ্ছেন।"
    PHRASES_BN[f"{_who} coming toward you."] = f"{_bn} আপনার দিকে হেঁটে আসছেন।"
    PHRASES_BN[f"{_who} standing right in front of you."] = f"ঠিক সামনে {_bn} দাঁড়িয়ে আছেন।"
PHRASES_BN["Way clear now."] = "এখন পথ ফাঁকা।"
PHRASES_BN["You can walk."] = "হাঁটতে পারেন।"
PHRASES_BN["No one is in front of you."] = "আপনার সামনে কেউ নেই।"
# Finger counts (argus_hands.py): "I see seven fingers, five on one hand and two on the other."
_FINGER_EN = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
_FINGER_BN = ["কোনো", "একটি", "দুটি", "তিনটি", "চারটি", "পাঁচটি", "ছয়টি", "সাতটি", "আটটি", "নয়টি", "দশটি"]
PHRASES_BN["I see one finger."] = "একটি আঙুল দেখতে পাচ্ছি।"
for _a in range(0, 6):
    for _b in range(0, _a + 1):
        _t = _a + _b
        if _t < 2:
            continue
        if _b == 0:
            PHRASES_BN[f"I see {_FINGER_EN[_t]} fingers."] = f"{_FINGER_BN[_t]} আঙুল দেখতে পাচ্ছি।"
        elif _a == _b:
            PHRASES_BN[f"I see {_FINGER_EN[_t]} fingers, {_FINGER_EN[_a]} on each hand."] = \
                f"{_FINGER_BN[_t]} আঙুল দেখতে পাচ্ছি, দুই হাতে {_FINGER_BN[_a]} করে।"
        else:
            PHRASES_BN[f"I see {_FINGER_EN[_t]} fingers, {_FINGER_EN[_a]} on one hand and {_FINGER_EN[_b]} on the other."] = \
                f"{_FINGER_BN[_t]} আঙুল দেখতে পাচ্ছি, এক হাতে {_FINGER_BN[_a]} আর অন্য হাতে {_FINGER_BN[_b]}।"
PHRASES_BN["I can see your hand, but no fingers are up."] = "আপনার হাত দেখতে পাচ্ছি, কিন্তু কোনো আঙুল তোলা নেই।"
PHRASES_BN["I can't see a hand clearly."] = "হাত পরিষ্কার দেখতে পাচ্ছি না।"
PHRASES_BN["Hold your hand up in front of the camera, palm facing it."] = \
    "হাতের তালু ক্যামেরার দিকে রেখে ক্যামেরার সামনে হাত তুলে ধরুন।"
# A bare "Hey Argus" while ARGUS is already awake, or the Wake button
PHRASES_BN["Yes, I'm listening."] = "জি, বলুন।"
_PHRASE_KEYS = {" ".join(k.lower().split()): v for k, v in PHRASES_BN.items()}

# Obstacles the walking guidance warns about (the same words as HAZARD_WORDS in allnew.py).
HAZARDS_BN = {
    "car": "গাড়ি", "bus": "বাস", "truck": "ট্রাক", "lorry": "লরি", "van": "ভ্যান", "rickshaw": "রিকশা",
    "cng": "সিএনজি", "auto rickshaw": "অটোরিকশা", "motorbike": "মোটরসাইকেল", "motorcycle": "মোটরসাইকেল",
    "bike": "বাইক", "bicycle": "সাইকেল", "scooter": "স্কুটার", "vehicle": "গাড়ি", "jeep": "জিপ",
    "dog": "কুকুর", "cat": "বিড়াল", "cow": "গরু", "goat": "ছাগল", "animal": "প্রাণী", "horse": "ঘোড়া",
    "table": "টেবিল", "chair": "চেয়ার", "bench": "বেঞ্চ", "stool": "টুল", "shelf": "তাক", "pole": "খুঁটি",
    "post": "খুঁটি", "pillar": "পিলার", "column": "স্তম্ভ", "tree": "গাছ", "tree trunk": "গাছের গুঁড়ি",
    "wall": "দেয়াল", "stairs": "সিঁড়ি", "staircase": "সিঁড়ি", "step": "সিঁড়ির ধাপ", "kerb": "ফুটপাতের কিনারা",
    "curb": "ফুটপাতের কিনারা", "hole": "গর্ত", "drain": "ড্রেন", "pothole": "গর্ত", "door": "দরজা",
    "barrier": "ব্যারিকেড", "fence": "বেড়া", "bollard": "খুঁটি", "box": "বাক্স", "bin": "ডাস্টবিন",
    "dustbin": "ডাস্টবিন", "railing": "রেলিং", "construction": "নির্মাণকাজ", "ladder": "মই", "bag": "ব্যাগ",
    # the fast obstacle detector's words (argus_obstacles.py)
    "sofa": "সোফা", "couch": "সোফা", "bed": "খাট", "plant pot": "টবের গাছ", "toilet": "টয়লেট", "fridge": "ফ্রিজ",
    "suitcase": "স্যুটকেস", "sheep": "ভেড়া", "oven": "ওভেন",
    "closed door": "বন্ধ দরজা", "closed gate": "বন্ধ গেট",
    # what the depth model finds close in the path (argus_obstacles.NEAR_WORDS)
    "glass door": "কাঁচের দরজা", "stall": "দোকান", "board": "বোর্ড", "obstacle": "বাধা",
    "street light": "রোড লাইটের খুঁটি", "traffic light": "সিগন্যালের খুঁটি",
}

# Things people look for at home ("where is the fan switch?"), for the finder's sentences.
FIND_BN = {
    "door": "দরজা", "window": "জানালা", "fan": "ফ্যান", "fan switch": "ফ্যানের সুইচ", "light switch": "লাইটের সুইচ",
    "switch": "সুইচ", "switches": "সুইচ", "switch board": "সুইচবোর্ড", "switchboard": "সুইচবোর্ড", "light": "লাইট",
    "glass": "গ্লাস", "glass of water": "পানির গ্লাস", "water": "পানি", "water bottle": "পানির বোতল",
    "bottle": "বোতল", "jug": "জগ", "cup": "কাপ", "mug": "মগ", "plate": "প্লেট", "bowl": "বাটি", "spoon": "চামচ",
    "chair": "চেয়ার", "table": "টেবিল", "desk": "টেবিল", "bed": "খাট", "sofa": "সোফা", "couch": "সোফা",
    "phone": "ফোন", "mobile": "মোবাইল", "mobile phone": "মোবাইল ফোন", "remote": "রিমোট", "tv remote": "টিভির রিমোট",
    "tv": "টিভি", "television": "টিভি", "fridge": "ফ্রিজ", "refrigerator": "ফ্রিজ", "sink": "বেসিন", "basin": "বেসিন",
    "toilet": "টয়লেট", "bathroom": "বাথরুম", "kitchen": "রান্নাঘর", "stairs": "সিঁড়ি", "staircase": "সিঁড়ি",
    "medicine": "ওষুধ", "medicine box": "ওষুধের বাক্স", "book": "বই", "bag": "ব্যাগ", "shoes": "জুতা",
    "slippers": "স্যান্ডেল", "sandals": "স্যান্ডেল", "key": "চাবি", "keys": "চাবি", "wallet": "মানিব্যাগ",
    "clock": "ঘড়ি", "wardrobe": "আলমারি", "almirah": "আলমারি", "cupboard": "আলমারি", "shelf": "তাক",
    "person": "মানুষ", "laptop": "ল্যাপটপ", "computer": "কম্পিউটার", "charger": "চার্জার", "socket": "সকেট",
    "plug": "প্লাগ", "pillow": "বালিশ", "towel": "তোয়ালে", "bucket": "বালতি", "tap": "কল", "glasses": "চশমা",
    "pc": "পিসি", "monitor": "মনিটর", "computer monitor": "মনিটর", "desktop": "ডেস্কটপ", "screen": "স্ক্রিন",
    "computer screen": "কম্পিউটারের স্ক্রিন", "backpack": "ব্যাকপ্যাক", "cat": "বিড়াল", "dog": "কুকুর",
}
# Extra Bangla words for the same things, as people say them at home.
_FIND_EXTRA_BN = {
    "জানলা": "window", "দরজাটা": "door", "দরজার": "door", "পাখা": "fan", "পাখার সুইচ": "fan switch",
    "বাতি": "light", "বাতির সুইচ": "light switch", "আলো": "light", "আলোর সুইচ": "light switch",
    "লাইটের সুইচ": "light switch", "পানি গ্লাস": "glass of water", "জলের গ্লাস": "glass of water",
    "এক গ্লাস পানি": "glass of water", "পানির জগ": "jug", "চেয়ারটা": "chair", "খাটটা": "bed",
    "বিছানা": "bed", "মোবাইলটা": "phone", "ফোনটা": "phone", "চশমাটা": "glasses", "ঔষধ": "medicine",
    "ঔষধের বাক্স": "medicine box", "টয়লেটের দরজা": "door", "বাথরুমের দরজা": "door", "রান্নাঘরের দরজা": "door",
    "সুইচবোর্ড": "switchboard", "সুইচ বোর্ড": "switchboard", "পানির কল": "tap", "ফ্রিজটা": "fridge",
    "পি সি": "pc", "পিসি": "pc", "কম্পিউটার": "computer", "মনিটর": "monitor", "ডেস্কটপ": "desktop",
}
_FIND_DIR_BN = {"on your left": "বামে", "a little to your left": "একটু বামে", "straight ahead": "সোজা সামনে",
                "a little to your right": "একটু ডানে", "on your right": "ডানে"}
_FIND_HEIGHT_BN = {"on the floor": "মেঝেতে", "above your head": "মাথার উপরে", "on the ceiling": "ছাদে"}
_FIND_DIST_BN = {"within reach": "হাতের নাগালে", "one step": "এক কদম"}
_STEP_NUMBERS_BN = {"two": "দুই", "three": "তিন", "four": "চার", "five": "পাঁচ", "six": "ছয়", "seven": "সাত",
                    "eight": "আট", "nine": "নয়", "ten": "দশ"}
# "Door a little to your right, three steps." / "Glasses on your left, two steps, on the floor."
_FIND_IS = re.compile(r"^(?:the )?(.+?) (on your left|on your right|a little to your left|a little to your right|"
                      r"straight ahead)((?:, [^,]+?)*)\.$", re.IGNORECASE)
_CANT_SEE = re.compile(r"^Can't see the (.+?) yet\.$", re.IGNORECASE)
_CANT_SEE_NOW = re.compile(r"^Can't see the (.+?)\.$", re.IGNORECASE)
# "PC about two meters away, three steps, a little to your left." / "PC within reach, straight ahead."
_DIST_IS = re.compile(r"^(.+?) (?:about (\w+(?: and a half)?) meters? away|(more than ten meters away)), (\w+) steps, "
                      r"(on your left|on your right|a little to your left|a little to your right|straight ahead)\.$",
                      re.IGNORECASE)
_WITHIN_REACH = re.compile(r"^(.+?) within reach, (on your left|on your right|a little to your left|"
                           r"a little to your right|straight ahead)\.$", re.IGNORECASE)
_METERS_BN = {"one": "এক", "one and a half": "দেড়", "two": "দুই", "two and a half": "আড়াই", "three": "তিন",
              "four": "চার", "five": "পাঁচ", "six": "ছয়", "seven": "সাত", "eight": "আট", "nine": "নয়", "ten": "দশ"}
_LOST = re.compile(r"^Lost the (.+?)\.$", re.IGNORECASE)
_STILL_NO = re.compile(r"^Still no (.+?)\.$", re.IGNORECASE)
_NOT_FOUND = re.compile(r"^No (.+?) here\.$", re.IGNORECASE)
_NEXT_TO = re.compile(r"^Next to the (.+?)\.$", re.IGNORECASE)
_ON_THE = re.compile(r"^On the (.+?)\.$", re.IGNORECASE)
_BN_VOWEL_END = tuple("অআইঈউঊএওািীুূেৈোৌ")


def _of_bn(thing):
    """'দরজা' -> 'দরজার', 'টেবিল' -> 'টেবিলের' (Bangla 'of')."""
    return thing + ("র" if thing.endswith(_BN_VOWEL_END) else "ের")


# What walking guidance names on the left, ahead and on the right, in everyday Bangla words. Without this
# list the translation model made "the door has scratches" into "দরজা আঁচড় আছে".
SCENE_BN = {
    "floor": "মেঝে", "ceiling": "ছাদ", "wall": "দেয়াল", "walls": "দেয়াল", "door": "দরজা", "doorway": "দরজা",
    "open door": "খোলা দরজা", "closed door": "বন্ধ দরজা", "open gate": "খোলা গেট", "door handle": "দরজার হাতল", "door knob": "দরজার হাতল",
    "doorknob": "দরজার হাতল", "handle": "হাতল", "window": "জানালা", "curtain": "পর্দা", "curtains": "পর্দা",
    "dresser": "ড্রেসিং টেবিল", "dressing table": "ড্রেসিং টেবিল", "cabinet": "আলমারি", "bookshelf": "বইয়ের তাক",
    "computer monitor": "কম্পিউটার মনিটর", "monitor": "মনিটর", "screen": "স্ক্রিন", "computer desk": "কম্পিউটার টেবিল",
    "ceiling fan": "সিলিং ফ্যান", "lamp": "বাতি", "mirror": "আয়না", "picture": "ছবি", "painting": "ছবি",
    "photo": "ছবি", "poster": "পোস্টার", "frame": "ফ্রেম", "plant": "গাছ", "plants": "গাছ",
    "clothes": "কাপড়", "cloth": "কাপড়", "blanket": "কম্বল", "bedsheet": "চাদর", "stove": "চুলা",
    "hallway": "করিডোর", "corridor": "করিডোর", "passage": "পথ", "path": "পথ", "steps": "সিঁড়ি",
    "room": "ঘর", "bedroom": "শোবার ঘর", "people": "মানুষ", "man": "একজন লোক", "woman": "একজন মহিলা",
    "child": "একটি শিশু", "wood paneling": "কাঠের প্যানেল", "wood panelling": "কাঠের প্যানেল",
    "wooden panel": "কাঠের প্যানেল", "wood panel": "কাঠের প্যানেল", "panel": "প্যানেল", "carpet": "কার্পেট",
    "rug": "মাদুর", "mat": "মাদুর", "wire": "তার", "wires": "তার", "cable": "তার",
    "keyboard": "কিবোর্ড", "printer": "প্রিন্টার", "speaker": "স্পিকার", "ac": "এসি", "air conditioner": "এসি",
    "road": "রাস্তা", "street": "রাস্তা", "building": "দালান", "gate": "গেট", "dirt": "ময়লা", "trash": "ময়লা",
    "garbage": "ময়লা", "dust": "ধুলো", "open space": "খোলা জায়গা", "clear": "পরিষ্কার", "nothing": "কিছু নেই",
    "religious items": "ধর্মীয় জিনিস", "items": "জিনিসপত্র", "things": "জিনিসপত্র", "objects": "জিনিসপত্র",
    "cover": "কাভার", "cushion": "কুশন", "basket": "ঝুড়ি", "container": "পাত্র", "pot": "পাত্র",
    "stand": "স্ট্যান্ড", "rack": "র‍্যাক", "drawer": "ড্রয়ার", "drawers": "ড্রয়ার", "chest of drawers": "ড্রয়ার",
    "footpath": "ফুটপাত", "sidewalk": "ফুটপাত", "pavement": "ফুটপাত", "bathtub": "বাথটাব", "tub": "বাথটাব",
    "shower": "শাওয়ার", "soap": "সাবান", "soap dispenser": "সাবানের বোতল", "broom": "ঝাড়ু", "mop": "মপ",
    "living room": "বসার ঘর", "dining room": "খাবার ঘর", "dining table": "খাবার টেবিল", "picture frame": "ছবির ফ্রেম",
    "shoe rack": "জুতার র‍্যাক", "washing machine": "ওয়াশিং মেশিন", "pile of clothes": "কাপড়ের স্তূপ",
    "clothes rack": "কাপড়ের র‍্যাক", "towel rack": "তোয়ালের র‍্যাক", "bottles": "বোতল", "shelves": "তাক",
}
_SCENE_SKIP_WORDS = {"a", "an", "the", "some", "two", "three", "many", "few", "several", "small", "large", "big",
                     "white", "black", "brown", "wooden", "wood", "tiled", "red", "blue", "green", "grey", "gray",
                     "dark", "old", "new", "metal", "plastic", "your", "my", "another", "other", "tall", "low"}


def _scene_words_bn(thing):
    """'a table and two chairs' -> 'টেবিল ও চেয়ার'; None unless every thing is in the word lists."""
    items = [i for i in re.split(r"\s*,\s*|\s+and\s+", thing.strip()) if i]
    found = [_scene_word_bn(i) for i in items]
    if not found or None in found:
        return None
    unique = list(dict.fromkeys(found))
    return " ও ".join(unique)


def _scene_word_bn(thing):
    """'a wooden door' -> 'দরজা' from the word lists, or None."""
    words = [w for w in re.sub(r"[^a-z' ]", " ", thing.lower()).split()]
    while len(words) > 1 and words[0] in ("a", "an", "the", "some", "your", "my"):
        words = words[1:]
    tries = [" ".join(words)]  # "wood paneling" as it is
    while len(words) > 1 and words[0] in _SCENE_SKIP_WORDS:
        words = words[1:]
    tries.append(" ".join(words))  # "wooden door" -> door
    if len(words) > 1:
        tries.append(words[-1])  # "striped chair" -> chair
    for key in tries:
        for k in (key, _PLURALS.get(key), key[:-1] if key.endswith("s") and len(key) > 3 else None):
            if k and (k in SCENE_BN or k in FIND_BN or k in HAZARDS_BN):
                return SCENE_BN.get(k) or FIND_BN.get(k) or HAZARDS_BN.get(k)
    return None


# "Where am I?" / "Am I in the washroom?": the rooms of a home (and a few other places), with the words
# people and the vision model use for them, and Bangla (the room, and "in the room").
ROOMS = {
    "bathroom": (("bathroom", "washroom", "toilet", "restroom", "lavatory", "wc", "shower room", "bath room"),
                 "বাথরুম", "বাথরুমে", ("বাথরুম", "ওয়াশরুম", "টয়লেট", "গোসলখানা", "বাথ রুম", "ওয়াশ রুম")),
    "kitchen": (("kitchen", "pantry"), "রান্নাঘর", "রান্নাঘরে", ("রান্নাঘর", "রান্না ঘর", "কিচেন")),
    "bedroom": (("bedroom", "bed room", "sleeping room"), "শোবার ঘর", "শোবার ঘরে",
                ("শোবার ঘর", "শোয়ার ঘর", "বেডরুম", "বেড রুম")),
    "living room": (("living room", "drawing room", "sitting room", "lounge", "family room"), "বসার ঘর", "বসার ঘরে",
                    ("বসার ঘর", "ড্রয়িং রুম", "ড্রইং রুম", "ড্রয়িংরুম", "ড্রইংরুম", "লিভিং রুম")),
    "dining room": (("dining room", "dining area", "dining"), "খাবার ঘর", "খাবার ঘরে", ("খাবার ঘর", "ডাইনিং রুম", "ডাইনিং")),
    "corridor": (("corridor", "hallway", "passage", "passageway", "walkway"), "করিডোর", "করিডোরে",
                 ("করিডোর", "করিডর", "হলওয়ে")),
    # public places (a walk test in a university heard "classroom" for its big open hall)
    "lobby": (("lobby", "hall", "atrium", "foyer", "reception", "entrance", "waiting area", "concourse",
               "auditorium", "mall", "terminal"), "লবি", "লবিতে", ("লবি", "হল", "হলরুম")),
    "library": (("library", "reading hall"), "লাইব্রেরি", "লাইব্রেরিতে", ("লাইব্রেরি", "পাঠাগার")),
    "canteen": (("canteen", "cafeteria", "food court", "restaurant", "cafe", "dining hall"), "ক্যান্টিন",
                "ক্যান্টিনে", ("ক্যান্টিন", "ক্যাফেটেরিয়া")),
    "campus": (("campus", "university", "college", "courtyard", "plaza", "school yard", "quadrangle"), "ক্যাম্পাস",
               "ক্যাম্পাসে", ("ক্যাম্পাস",)),
    "stairs": (("stairs", "staircase", "stairway", "stairwell"), "সিঁড়ি", "সিঁড়িতে", ("সিঁড়ি",)),
    "balcony": (("balcony", "veranda", "verandah", "terrace", "porch"), "বারান্দা", "বারান্দায়",
                ("বারান্দা", "ব্যালকনি", "ছাদ")),
    "office": (("office", "workspace", "workplace", "cubicle"), "অফিস", "অফিসে", ("অফিস", "অফিস রুম")),
    "study": (("study", "study room", "reading room"), "পড়ার ঘর", "পড়ার ঘরে", ("পড়ার ঘর",)),
    "classroom": (("classroom", "class room", "lecture hall"), "ক্লাসরুম", "ক্লাসরুমে", ("ক্লাসরুম", "ক্লাস রুম")),
    "shop": (("shop", "store", "supermarket", "pharmacy", "showroom"), "দোকান", "দোকানে", ("দোকান", "ফার্মেসি")),
    # A road is told apart from "outside" (a garden, a yard, a roof): only there ARGUS talks about cars and
    # crossing (argus_scene).
    "road": (("road", "street", "roadside", "highway", "traffic", "crossing", "intersection", "footpath",
              "sidewalk", "pavement", "bus stop", "parking"), "রাস্তা", "রাস্তার পাশে", ("রাস্তা", "রাস্তায়", "ফুটপাত")),
    "outside": (("outside", "outdoors", "outdoor", "garden", "yard", "park", "roof", "rooftop", "field",
                 "playground"), "বাইরে", "বাইরে", ("বাইরে",)),
}


def room_from_text(text):
    """'This looks like a bathroom with a sink.' -> 'bathroom'; None when no room is named."""
    low = " " + re.sub(r"[^a-z ]", " ", (text or "").lower()) + " "
    best = None
    for room, (words, _, _, _) in ROOMS.items():
        for w in words:
            i = low.find(f" {w} ")
            if i >= 0 and (best is None or i < best[0]):
                best = (i, room)
    return best[1] if best else None


_YOU_ARE_IN = re.compile(r"^You are (?:in the|on the|by a) (.+?)\.$")
_YES_ROOM = re.compile(r"^Yes, this is the (.+?)\.$")
_NO_ROOM = re.compile(r"^No, this looks like the (.+?)\.$")
_INDOORS_IN = re.compile(r"^You are indoors, (?:in the|on the) (.+?)\.$")
_YES_AT = re.compile(r"^Yes, you are (?:by a|on a|in the|on the) (.+?)\.$")
_NO_AT = re.compile(r"^No, you seem to be (?:by a|on a|in the|on the) (.+?)\.$")
_NOW_IN = re.compile(r"^Now (?:in the|on the|by a) (.+?)\.$")


def _place_bn(sentence):
    """'You are in the bathroom.' -> 'আপনি বাথরুমে আছেন।', 'You are indoors, in the bedroom.' -> 'আপনি ঘরের
    ভেতরে, শোবার ঘরে আছেন।', 'You are by a road.' -> 'আপনি রাস্তার পাশে আছেন।' and the yes / no answers."""
    for pattern, template in ((_YOU_ARE_IN, "আপনি {in_} আছেন।"), (_YES_ROOM, "হ্যাঁ, এটা {room}।"),
                              (_NO_ROOM, "না, এটা {room} মনে হচ্ছে।"), (_INDOORS_IN, "আপনি ঘরের ভেতরে, {in_} আছেন।"),
                              (_YES_AT, "হ্যাঁ, আপনি {in_} আছেন।"), (_NO_AT, "না, মনে হচ্ছে আপনি {in_} আছেন।"),
                              (_NOW_IN, "এখন {in_}।")):
        m = pattern.match(sentence)
        if m and m.group(1) in ROOMS:
            _, room, in_room, _ = ROOMS[m.group(1)]
            return template.format(room=room, in_=in_room)
    return None


_AM_I_IN_BN = re.compile(r"^(?:আমি|আমরা) (?:কি|কী) (?:এখন )?(.+?)(?: আছি| আছে| আছো| এসেছি| ঢুকেছি| ঢুকলাম| এলাম)?$")
_WHICH_ROOM_BN = re.compile(r"^(?:আমি |আমরা )?(?:এখন )?(?:এটা |এটি )?(?:কোন|কোথায়|কোন্‌) (?:ঘর|রুম|ঘরে|রুমে|জায়গা|জায়গায়)"
                            r"(?: আছি| আছে)?$")


_WHERE_AM_I_BN = re.compile(r"^(?:আমি|আমরা) (?:এখন )?(?:কোথায়|কই|কোন জায়গায়|কোন খানে|কোনখানে)"
                            r"(?: আছি| আছে| দাঁড়িয়ে আছি| দাঁড়িয়ে)?(?: এখন)?(?: বলো| বলুন)?$")
_AM_I_IN_BN2 = re.compile(r"^(?:আমি|আমরা) (?:এখন )?(.+?) (?:আছি|ঢুকেছি|ঢুকলাম|এসেছি|এলাম)(?: কি| কী|)$")
_DOOR_BN = re.compile(r"(?:দরজা|দরজাটা|দরজাটি|দরজার|গেট|গেটটা)")
_THROUGH_BN = re.compile(r"(?:পার|পেরি|পেরো|ঢুকে|ঢুকল|বের হ|বেরিয়ে|ছাড়িয়ে|ভেতরে|ভিতরে)")
_AT_DOOR_BN = re.compile(r"(?:কাছে|সামনে|পাশে)")
_FIRST_PERSON_BN = re.compile(r"(?:^|\s)(?:আমি|আমরা)(?:\s|$)|(?:ছি|লাম|েছি)(?:\s+(?:কি|কী|না))?$")


def bangla_place(text):
    """'আমি কি বাথরুমে?' -> 'Am I in the bathroom?'; 'আমি কোন ঘরে আছি' -> 'Where am I?'; 'আমি কি দরজা পার
    হয়েছি?' -> 'Am I through the door?'. Else None."""
    _, t = bangla_wake(text)
    if not t:
        return None
    if _WHICH_ROOM_BN.match(t) or _WHERE_AM_I_BN.match(t):
        return "Where am I?"
    if _DOOR_BN.search(t) and _FIRST_PERSON_BN.search(t) and not re.search(r"(?:কোথায়|কই|খুঁজ|নিয়ে)", t):
        if _THROUGH_BN.search(t):
            return "Am I through the door?"
        if _AT_DOOR_BN.search(t):
            return "Am I at the door?"
    m = _AM_I_IN_BN.match(t) or _AM_I_IN_BN2.match(t)
    if not m:
        return None
    said = m.group(1).replace(" ", "")
    for room, (_, _, _, names) in ROOMS.items():
        for name in names:
            if said.startswith(normalize_bn(name).replace(" ", "")):
                return "Am I outside?" if room == "outside" else f"Am I in the {room}?"
    return None


_SCENE_SENTENCE = re.compile(r"^(on your left|on your right|ahead),\s+(.+?)[.!]?$", re.IGNORECASE)
_SCENE_WHERE_BN = {"on your left": "বামে", "on your right": "ডানে", "ahead": "সামনে"}


def _scene_bn(sentence):
    """'Ahead, a wall.' -> 'সামনে দেয়াল।'  'On your left, the door handle.' -> 'বাম দিকে দরজার হাতল।'
    Short on purpose: the walker keeps moving while it is said. None when it isn't such a sentence, or the
    thing needs the translation model and it isn't ready."""
    m = _SCENE_SENTENCE.match(sentence.strip())
    if not m:
        return None
    thing = _scene_words_bn(m.group(2))
    if thing is None:
        thing = _thing_bn(m.group(2))
    if not thing:
        return None
    return f"{_SCENE_WHERE_BN[m.group(1).lower()]} {thing}।"


def _thing_bn(thing):
    """'fan switch' -> 'ফ্যানের সুইচ' (from the lists, else the translation model when it is ready)."""
    key = " ".join(thing.lower().split())
    key = key[5:] if key.startswith("your ") else key
    if key in FIND_BN:
        return FIND_BN[key]
    if key in HAZARDS_BN:
        return HAZARDS_BN[key]
    listed = _scene_words_bn(key)
    if listed:
        return listed
    if translator.ready:
        try:
            return translator.translate(key, "en", "bn").strip(" ।.")
        except Exception:
            return None
    return None


_FIND_REVERSE = None
_ASK_WHERE_BN = re.compile(r"^(?:আমার |আমাদের )?(.+?) (?:কোথায়|কোথায় আছে|কই|কোন দিকে|কোনদিকে|কোন দিকে আছে)(?: বলো| বলুন)?$")
_ASK_FIND_BN = re.compile(r"^(?:আমার |আমাদের )?(.+?) (?:খুঁজে দাও|খুঁজে দিন|খুঁজে দেবে|খুঁজে দেবেন|খুঁজে বের করো|"
                          r"খুঁজে বের করুন|খুঁজতে সাহায্য করো|খুঁজতে সাহায্য করুন|খোঁজো|খুঁজো)$")
_ASK_TAKE_BN = re.compile(r"^(?:আমাকে )?(.+?) (?:কাছে|দিকে) (?:নিয়ে চলো|নিয়ে চলুন|নিয়ে যাও|নিয়ে যান|যেতে সাহায্য করো)$")


# The blind user's everyday questions in Bangla -> a fixed English question, so they work the same
# with or without internet and never depend on how a translation happens to word them.
_MONEY_BN = re.compile(r"(টাকা|নোট|পয়সা)")
_MEDICINE_BN = re.compile(r"(ওষুধ|ঔষধ|ট্যাবলেট|সিরাপ|ক্যাপসুল)")
_READ_BN = re.compile(r"(পড়ো|পড়ুন|পড়ে শোনাও|পড়ে শোনান|পড়ে দাও|পড়ে দিন|কী লেখা|কি লেখা|লেখাটা)")
_MED_EXPIRY_BN = re.compile(r"(মেয়াদ|এক্সপায়ার|ডেট)")
_MED_DOSE_BN = re.compile(r"(কতবার|কয়বার|কখন খাব|কখন খাবো|কয়টা খাব|কয়টা খাবো|ডোজ|কীভাবে খাব|কিভাবে খাব)")
_LOOK_EN = {"আমি কী দেখছি": "What am I looking at?", "আমি কি দেখছি": "What am I looking at?",
            "আমার সামনে কী আছে": "What is in front of me?", "আমার সামনে কি আছে": "What is in front of me?",
            "সামনে কী আছে": "What is in front of me?", "সামনে কি আছে": "What is in front of me?",
            "এখানে কী আছে": "What is around me?", "এখানে কি আছে": "What is around me?",
            "আমি কোথায়": "Where am I?", "আমি কোথায় আছি": "Where am I?", "এটা কী": "What is this?", "এটা কি": "What is this?"}


# "কি কালারের গাড়ি?", "ট্রাকটা কোন রঙের?": the online translation made "Are there any buses here?" of one
# in a walk test, so colour and "what vehicle" questions have a fixed English form.
_COLOUR_BN = re.compile(unicodedata.normalize("NFC", r"(রঙ|রং|কালার|কালো না সাদা)"))
_THINGS_BN = [(re.compile(unicodedata.normalize("NFC", bn)), en) for bn, en in [
    (r"ট্রাক|লরি", "truck"), (r"বাস", "bus"), (r"মোটরসাইকেল|মোটর সাইকেল|বাইক|মটর", "motorbike"),
    (r"সাইকেল", "bicycle"), (r"রিকশা|রিক্সা", "rickshaw"), (r"সিএনজি|অটো", "auto-rickshaw"),
    (r"প্রাইভেট কার|কার|গাড়ি|গাড়ী|গাড়ি", "car"), (r"জামা|শার্ট|কাপড়", "shirt"), (r"দরজা", "door"),
    (r"লোক|মানুষ|লোকটা|ছেলে|মেয়ে|ভদ্রলোক", "person"),
]]
_WHAT_KIND_BN = re.compile(unicodedata.normalize("NFC", r"(কি|কী|কোন|কিসের|কেমন) (গাড়ি|গাড়ী|যানবাহন)"))


# "কয়জন মানুষ আমার সামনে?" (a walk test asked it again and again): fixed English, no translation round trip
_COUNT_PEOPLE_BN = re.compile(unicodedata.normalize("NFC", r"(কয়জন|কয় জন|কতজন|কত জন|কতোজন|কতো জন|কজন)"))
_COUNT_BN = re.compile(unicodedata.normalize("NFC", r"(কয়টা|কয়টি|কয় টা|কতগুলো|কতগুলি|কতগুলা|কয়খানা)"))
_PLURAL_EN = {"car": "cars", "truck": "trucks", "bus": "buses", "motorbike": "motorbikes", "bicycle": "bicycles",
              "rickshaw": "rickshaws", "auto-rickshaw": "auto-rickshaws", "door": "doors", "person": "people"}


def bangla_count_question(t):
    """'কয়জন মানুষ আমার সামনে' -> 'How many people are in front of me?'; 'কয়টা গাড়ি' -> 'How many cars are
    in front of me?'. Else None."""
    t = normalize_bn(t)
    if _COUNT_PEOPLE_BN.search(t):
        return "How many people are in front of me?"
    if _COUNT_BN.search(t):
        thing = next((en for rx, en in _THINGS_BN if rx.search(t)), None)
        if thing in _PLURAL_EN:
            return f"How many {_PLURAL_EN[thing]} are in front of me?"
    return None


def bangla_vehicle_question(t):
    """'কি কালারের গাড়ি' -> 'What colour is the car?'; 'কোন গাড়ি' -> 'What vehicle is it?'. Else None."""
    t = normalize_bn(t)
    thing = next((en for rx, en in _THINGS_BN if rx.search(t)), None)
    if _COLOUR_BN.search(t):
        if thing == "person":
            return "What colour are the person's clothes?"
        return f"What colour is the {thing}?" if thing else "What colour is it?"
    if _WHAT_KIND_BN.search(t):
        return "What vehicle is it?"
    return None


def bangla_intent(text):
    """'এটা কত টাকা?' -> 'How much money is this?'; 'এই ওষুধের মেয়াদ কবে?' -> 'When does this medicine
    expire?'; 'এটা পড়ো' -> 'Read this.'; 'আমার সামনে কী আছে?' -> 'What is in front of me?'. Else None."""
    _, t = bangla_wake(text)
    if not t:
        return None
    if _MEDICINE_BN.search(t):
        if _MED_EXPIRY_BN.search(t):
            return "When does this medicine expire?"
        if _MED_DOSE_BN.search(t):
            return "What is this medicine and how much should I take?"
        return "What is this medicine?"
    if _MONEY_BN.search(t):
        return "How much money is this?"
    if _READ_BN.search(t):
        return "Read this."
    return _LOOK_EN.get(t) or bangla_count_question(t) or bangla_vehicle_question(t) or bangla_place(text)


def _find_reverse():
    global _FIND_REVERSE
    if _FIND_REVERSE is None:
        rev = {}
        for en, bn in FIND_BN.items():
            rev.setdefault(normalize_bn(bn), en)
        for bn, en in _FIND_EXTRA_BN.items():
            rev.setdefault(normalize_bn(bn), en)
        _FIND_REVERSE = rev
    return _FIND_REVERSE


def _known_thing(thing, possessive=False):
    """'পিসিটা' -> 'pc', 'দরজার' (possessive) -> 'door', 'PC' -> 'pc'; None when it isn't in the list."""
    thing = re.sub(r"\s+(টাকে|টিকে|টার|টির|টা|টি)$", r"\1", thing.strip())  # "পিসি টা" -> "পিসিটা"
    if re.fullmatch(r"[a-z ]+", thing):
        return thing if thing in FIND_BN else None
    forms = [thing]
    for ending in ("টাকে", "টিকে", "টার", "টির", "টা", "টি", "গুলো"):
        if thing.endswith(ending):
            forms.append(thing[: -len(ending)])
    if possessive:  # "দরজার" -> দরজা, "টেবিলের" -> টেবিল
        forms += [f[:-2] for f in list(forms) if f.endswith("ের")] + [f[:-1] for f in list(forms) if f.endswith("র")]
    rev = _find_reverse()
    return next((rev[f] for f in forms if f in rev), None)


# "পিসিটা আমার থেকে কত দূরে?" / "আমি দরজা থেকে কত দূরে?" / "দরজা পর্যন্ত কত দূর?" / "পিসির দূরত্ব কত?"
_HOW_FAR_BN = r"(?:কত|কতো|কতটা|কতটুকু|কতখানি) ?(?:দূরে|দূর|দুরে|দুর|মিটার(?: দূরে)?|কদম(?: দূরে)?|ফুট(?: দূরে)?|পা(?: দূরে)?)"
_FROM_ME_BN = r"(?:আমার থেকে|আমার কাছ থেকে|আমার কাছে থেকে|আমার হতে|এখান থেকে|এখান হতে)"
_TAIL_BN = r"(?: আছে| আছি| হবে| হয়)?(?: বলো| বলুন| বলতে পারো| বলতে পারবে)?"
_DISTANCE_BN = [
    (re.compile(rf"^(?:{_FROM_ME_BN} )?(.+?) (?:{_FROM_ME_BN} )?{_HOW_FAR_BN}{_TAIL_BN}$"), False),
    (re.compile(rf"^(?:আমি|আমরা) (.+?) (?:থেকে|হতে) {_HOW_FAR_BN}{_TAIL_BN}$"), False),
    (re.compile(rf"^(.+?) (?:পর্যন্ত|অবধি) (?:কত|কতো|কতটা|কতটুকু) ?(?:দূর|দূরে|দুর|দুরে|পথ|মিটার|কদম){_TAIL_BN}$"), False),
    (re.compile(rf"^(?:{_FROM_ME_BN} )?(.+?) দূরত্ব (?:কত|কতো|কতটা|কতটুকু){_TAIL_BN}$"), True),
]


def bangla_distance(text):
    """'পিসিটা আমার থেকে কত দূরে?' -> 'pc'; 'আমি দরজা থেকে কত দূরে আছি' -> 'door'. Only for things in the list."""
    _, t = bangla_wake(text)
    for word in _POLITE_BN:
        t = t.replace(word + " ", "") if t.startswith(word + " ") else t
    for pattern, possessive in _DISTANCE_BN:
        m = pattern.match(t)
        if not m:
            continue
        thing = re.sub(r"^(?:আমার|আমাদের|ওই|ঐ|এই|আমি|আমরা) ", "", m.group(1))
        thing = re.sub(r" (?:থেকে|হতে)$", "", thing)
        known = _known_thing(thing, possessive=True)
        if known:
            return known
    return None


def bangla_find(text):
    """'দরজা কোথায়?' / 'ফ্যানের সুইচটা কোথায়' / 'আমার চশমা খুঁজে দাও' -> 'door' / 'fan switch' / 'glasses'.
    Only for things in the list, so it works without internet and without the translation model."""
    _find_reverse()
    _, t = bangla_wake(text)
    for word in _POLITE_BN:
        t = t.replace(word + " ", "") if t.startswith(word + " ") else t
    for pattern, possessive in ((_ASK_WHERE_BN, False), (_ASK_FIND_BN, False), (_ASK_TAKE_BN, True)):
        m = pattern.match(t)
        if not m:
            continue
        return _known_thing(m.group(1), possessive)  # "দরজার কাছে" -> দরজা (possessive), "পিসি টা" -> পিসি
    return None


def _distance_bn(sentence):
    """'PC about two meters away, three steps, a little to your left.' -> 'পিসি প্রায় দুই মিটার দূরে, তিন কদম,
    একটু বামে।'"""
    m = _DIST_IS.match(sentence)
    if m:
        thing = _thing_bn(m.group(1))
        steps = _STEP_NUMBERS_BN.get(m.group(4).lower())
        meters = "দশ মিটারের বেশি দূরে" if m.group(3) else (
            f"প্রায় {_METERS_BN[m.group(2).lower()]} মিটার দূরে" if m.group(2).lower() in _METERS_BN else None)
        if thing and steps and meters:
            return f"{thing} {meters}, {steps} কদম, {_FIND_DIR_BN[m.group(5).lower()]}।"
        return None
    m = _WITHIN_REACH.match(sentence)
    if m:
        thing = _thing_bn(m.group(1))
        return f"{thing} হাতের নাগালে, {_FIND_DIR_BN[m.group(2).lower()]}।" if thing else None
    return None


def _find_bn(sentence):
    """The finder's own sentences in Bangla, without the translation model for known things:
    'Door a little to your right, three steps.' -> 'দরজা একটু ডানে, তিন কদম।'"""
    dist = _distance_bn(sentence)
    if dist:
        return dist
    m = _FIND_IS.match(sentence)
    if m:
        thing = _thing_bn(m.group(1))
        if not thing:
            return None
        parts = [_FIND_DIR_BN[m.group(2).lower()]]
        for extra in [p.strip() for p in m.group(3).split(",") if p.strip()]:
            low = extra.lower()
            if low in _FIND_HEIGHT_BN:
                parts.append(_FIND_HEIGHT_BN[low])
            elif low in _FIND_DIST_BN:
                parts.append(_FIND_DIST_BN[low])
            else:
                n = re.match(r"(\w+) steps$", low)
                if not n or n.group(1) not in _STEP_NUMBERS_BN:
                    return None
                parts.append(f"{_STEP_NUMBERS_BN[n.group(1)]} কদম")
        return f"{thing} " + ", ".join(parts) + "।"
    for pattern, template in ((_NEXT_TO, "{of} পাশে।"), (_ON_THE, "{of} উপরে।"),
                              (_CANT_SEE, "এখনো {} দেখছি না।"), (_CANT_SEE_NOW, "{} দেখতে পাচ্ছি না।"),
                              (_LOST, "{} আর দেখছি না।"),
                              (_STILL_NO, "এখনো {} দেখছি না।"), (_NOT_FOUND, "এখানে {} পাইনি।")):
        m = pattern.match(sentence)
        if m:
            thing = _thing_bn(m.group(1))
            return template.format(thing, of=_of_bn(thing)) if thing else None
    return None


_PLURALS = {"buses": "bus", "lorries": "lorry", "benches": "bench", "shelves": "shelf", "boxes": "box"}
_THERE_IS = re.compile(r"^there is (?:(a|an) )?(.+?) ahead of you[.!]?$", re.IGNORECASE)
_COMING = re.compile(r"^(?:(a|an) )?(.+?) is coming toward you[.!]?$", re.IGNORECASE)
_AHEAD = re.compile(r"^(?:the |a |an )?(.+?) ahead[.!]?$", re.IGNORECASE)          # "Wall ahead."
_COMING_SHORT = re.compile(r"^(?:the |a |an )?(.+?) coming[.!]?$", re.IGNORECASE)  # "Car coming."


def _hazard_bn(article, thing):
    """'a', 'car' -> 'একটি গাড়ি';  None, 'cars' -> 'গাড়ি'. None when the word isn't in the list."""
    word = thing.lower().strip()
    for candidate in (word, _PLURALS.get(word), word[:-1] if word.endswith("s") else None):
        if candidate in HAZARDS_BN:
            bn = HAZARDS_BN[candidate]
            return f"একটি {bn}" if article else bn
    return None


def _fixed_bn(sentence):
    """Bangla for a sentence that needs no translation model, or None."""
    key = " ".join(sentence.lower().split())
    if key in _PHRASE_KEYS:
        return _PHRASE_KEYS[key]
    m = _THERE_IS.match(sentence.strip())
    if m:
        thing = _hazard_bn(m.group(1), m.group(2))
        if thing:
            return f"আপনার সামনে {thing} আছে।"
    m = _COMING.match(sentence.strip())
    if m:
        thing = _hazard_bn(m.group(1), m.group(2))
        if thing:
            return f"{thing} আপনার দিকে আসছে।"
    m = _AHEAD.match(sentence.strip())
    if m and not m.group(1).lower().startswith(("way ", "path ", "road ")):
        thing = _hazard_bn(None, m.group(1)) or _scene_words_bn(m.group(1))
        if thing:
            return f"সামনে {thing}।"
    m = _COMING_SHORT.match(sentence.strip())
    if m:
        thing = _hazard_bn(None, m.group(1))
        if thing:
            return f"{thing} আসছে।"
    return _find_bn(sentence.strip()) or _place_bn(sentence.strip())


_SENTENCE_SPLIT = re.compile("(?<=[.!?\u0964])" + r"""["')\]]*\s+""")  # \u0964 is the Bangla full stop


def split_sentences(text):
    return [s.strip() for s in _SENTENCE_SPLIT.split(text or "") if s.strip()]


# ------------------------------------------------------------------
# Downloading a model as a plain folder
# ------------------------------------------------------------------
class DownloadError(RuntimeError):
    pass


def model_folder(repo):
    return os.path.join(MODELS_DIR, repo.rstrip("/").split("/")[-1])


def _download(url, path, on_progress=None):
    """Download one file to `path`. An interrupted download continues from its .part file."""
    if os.path.isfile(path):
        return
    part = path + ".part"
    have = os.path.getsize(part) if os.path.isfile(part) else 0
    request = urllib.request.Request(url, headers={"User-Agent": "ARGUS"})
    if have:
        request.add_header("Range", f"bytes={have}-")
    try:
        response = urllib.request.urlopen(request, timeout=30)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and have:  # the server refuses to continue this .part: start the file again
            os.remove(part)
            return _download(url, path, on_progress)
        raise
    with response:
        if have and response.status != 206:
            have = 0  # the server sent the whole file again
        total = have + int(response.headers.get("Content-Length") or 0)
        with open(part, "ab" if have else "wb") as f:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                have += len(chunk)
                if on_progress:
                    on_progress(have, total)
    if total and have < total:
        raise DownloadError(f"the download of {os.path.basename(path)} stopped at {have} of {total} bytes")
    os.replace(part, path)


def fetch_model(repo, required, weights, optional=(), on_progress=None, attempts=4):
    """Make sure models/<name>/ holds the Hugging Face model `repo` and return that folder.

    `weights` lists the possible weight files, best first; the first one the repository has is taken.
    A repository that only has pytorch_model.bin ends up with model.safetensors (see bin_to_safetensors).
    `on_progress(done_bytes, total_bytes)` follows the weight file, which is nearly all of the download."""
    folder = model_folder(repo)
    marker = os.path.join(folder, ".complete")
    if os.path.isfile(marker):
        _prefer_safetensors(folder)
        return folder
    os.makedirs(folder, exist_ok=True)
    base = f"{HF_URL}/{repo}/resolve/main/"
    for name in required:
        _download(base + name, os.path.join(folder, name))
    for name in optional:
        try:
            _download(base + name, os.path.join(folder, name))
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
    for name in weights:
        last = None
        for attempt in range(attempts):
            try:
                _download(base + name, os.path.join(folder, name), on_progress)
                last = None
                break
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code == 404:
                    break  # this repository has the other weight format
            except (OSError, DownloadError) as exc:  # connection dropped: wait, then continue the .part
                last = exc
                print(f"[DOWNLOAD] {name}: {type(exc).__name__}: {exc}; trying again...")
                time.sleep(3 * (attempt + 1))
        if last is None:
            with open(marker, "w", encoding="utf-8") as f:
                f.write(repo)
            _prefer_safetensors(folder)
            return folder
        if not (isinstance(last, urllib.error.HTTPError) and last.code == 404):
            raise last
    raise DownloadError(f"{repo} has none of the weight files {', '.join(weights)}")


# ------------------------------------------------------------------
# pytorch_model.bin -> model.safetensors
# ------------------------------------------------------------------
_STORAGE_TYPES = {"FloatStorage": ("F32", 4), "HalfStorage": ("F16", 2), "DoubleStorage": ("F64", 8),
                  "BFloat16Storage": ("BF16", 2), "LongStorage": ("I64", 8), "IntStorage": ("I32", 4),
                  "ShortStorage": ("I16", 2), "CharStorage": ("I8", 1), "ByteStorage": ("U8", 1),
                  "BoolStorage": ("BOOL", 1)}


def bin_to_safetensors(src, dst):
    """Rewrite a PyTorch weight file (pytorch_model.bin) as model.safetensors, without PyTorch.

    transformers refuses to open a .bin file when PyTorch is older than 2.6 (CVE-2025-32434), and some
    models, NLLB-200 among them, are published only as .bin. Such a file is a zip: one pickle that
    describes every tensor (type, shape, where its numbers are) and one raw entry per block of numbers.
    The pickle is read by an unpickler that accepts tensor descriptions and nothing else, so nothing
    in the file can run, and the numbers are copied unchanged into the safetensors layout
    (8-byte header length, JSON header, raw data). Tensors that share their numbers (tied weights)
    are written once, as transformers itself does."""
    import json
    import pickle
    import struct
    import zipfile

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("collections", "OrderedDict"):
                return OrderedDict
            if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return lambda storage, offset, size, stride, *rest: (storage, int(offset), tuple(size), tuple(stride))
            if (module, name) == ("torch._utils", "_rebuild_parameter"):
                return lambda data, *rest: data
            if module == "torch" and name in _STORAGE_TYPES:
                return name
            raise pickle.UnpicklingError(f"unexpected {module}.{name} in {os.path.basename(src)}")

        def persistent_load(self, pid):  # ("storage", storage type, key, location, size)
            return pid[1], str(pid[2])

    with zipfile.ZipFile(src) as zf:
        names = set(zf.namelist())
        pkl = [n for n in names if n == "data.pkl" or n.endswith("/data.pkl")]
        if len(pkl) != 1:
            raise ValueError("not a PyTorch zip weight file")
        prefix = pkl[0][:-len("data.pkl")]
        if prefix + "byteorder" in names and zf.read(prefix + "byteorder").strip() != b"little":
            raise ValueError("the weight file is big-endian")
        with zf.open(pkl[0]) as f:
            tensors = Reader(f).load()
        if not isinstance(tensors, dict) or not tensors:
            raise ValueError("the weight file does not hold a table of tensors")

        blocks = OrderedDict()  # (storage key, offset, shape) -> [names that share these numbers]
        info = {}
        for name, value in tensors.items():
            if not (isinstance(name, str) and isinstance(value, tuple) and len(value) == 4
                    and isinstance(value[0], tuple) and value[0][0] in _STORAGE_TYPES):
                raise ValueError(f"unexpected entry {name!r} in the weight file")
            (kind, key), offset, shape, stride = value
            count, packed = 1, []
            for n in reversed(shape):
                packed.insert(0, count)
                count *= n
            if count and tuple(packed) != stride:
                raise ValueError(f"{name} is not stored as one contiguous block")
            block = (key, offset, shape)
            blocks.setdefault(block, []).append(name)
            info[block] = (kind, count)

        header, plan, at = {"__metadata__": {"format": "pt"}}, [], 0
        for block, aliases in blocks.items():
            # Tied weights: keep the embedding the others are tied to ("shared"), else the first name.
            name = next((a for a in aliases if "shared" in a), aliases[0])
            dtype, width = _STORAGE_TYPES[info[block][0]]
            size = info[block][1] * width
            header[name] = {"dtype": dtype, "shape": list(block[2]), "data_offsets": [at, at + size]}
            plan.append((prefix + "data/" + block[0], block[1] * width, size))
            at += size
        head = json.dumps(header, separators=(",", ":")).encode("utf-8")
        head += b" " * (-len(head) % 8)

        part = dst + ".part"
        with open(part, "wb") as out:
            out.write(struct.pack("<Q", len(head)))
            out.write(head)
            for entry, start, size in plan:
                with zf.open(entry) as f:
                    if start:
                        f.seek(start)
                    while size:
                        chunk = f.read(min(size, 1 << 24))
                        if not chunk:
                            raise ValueError(f"{entry} is shorter than the weight file says")
                        out.write(chunk)
                        size -= len(chunk)
    os.replace(part, dst)


def _prefer_safetensors(folder):
    """A model folder that only has pytorch_model.bin gets a model.safetensors made from it (once)."""
    src, dst = os.path.join(folder, "pytorch_model.bin"), os.path.join(folder, "model.safetensors")
    if os.path.isfile(dst) or not os.path.isfile(src):
        return
    start = time.time()
    print(f"[DOWNLOAD] Rewriting {os.path.basename(folder)}/pytorch_model.bin as model.safetensors "
          "(one time, up to a minute)...")
    try:
        bin_to_safetensors(src, dst)
    except Exception as exc:
        print(f"[DOWNLOAD] Could not rewrite it ({type(exc).__name__}: {exc}). "
              "PyTorch 2.6 or newer can still load the .bin file.")
        return
    os.remove(src)
    print(f"[DOWNLOAD] model.safetensors written in {time.time() - start:.0f} s.")


# ------------------------------------------------------------------
# Online translation
# ------------------------------------------------------------------
def online_translate(text, src, tgt, timeout=ONLINE_TIMEOUT_S):
    """Google Translate's public web endpoint (no key). Raises on any network or format problem."""
    query = urllib.parse.urlencode({"client": "gtx", "sl": src, "tl": tgt, "dt": "t", "q": text})
    request = urllib.request.Request(f"{ONLINE_URL}?{query}", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    out = "".join(part[0] for part in (data[0] or []) if isinstance(part, list) and part and part[0])
    out = " ".join(out.split())
    if not out:
        raise ValueError("the online translation came back empty")
    return out


# ------------------------------------------------------------------
# Translation model
# ------------------------------------------------------------------
class Translator:
    """Online translation while it works, NLLB-200 on this PC as the backup. Gets ready in the background
    the first time Bengali is chosen; NLLB is only downloaded and loaded when online translation fails."""

    def __init__(self):
        self.state = "off"      # off | loading | ready | error
        self.error = ""
        self.device = ""
        self.progress = None    # 0-100 while the model is being downloaded
        self.on_change = None   # called with status() whenever the state changes
        self._fn = None         # (text, src, tgt) -> text
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()
        self._cache = OrderedDict()
        self._failed_at = 0.0
        self.online = False             # the last online call worked
        self._online_retry_at = 0.0     # no online calls before this time (after a failure)
        self._offline_started = False

    def status(self):
        return {"state": self.state, "error": self.error, "model": MODEL_NAME, "device": self.device,
                "progress": self.progress}

    @property
    def ready(self):
        return self._fn is not None or self._online_usable()

    def _online_usable(self):
        return TRANSLATE_MODE != "offline" and self.online and time.time() >= self._online_retry_at

    def _online_failed(self, exc):
        first = self.online or self._online_retry_at == 0.0
        self.online = False
        self._online_retry_at = time.time() + ONLINE_RETRY_S
        if first:
            print(f"[LANGUAGE] Online translation failed ({type(exc).__name__}: {exc}).")
        if TRANSLATE_MODE == "auto":
            self._start_offline()
        elif self._fn is None:
            self._failed_at = time.time()
            self._set("error", f"Online translation is not reachable ({type(exc).__name__}: {exc}). "
                               "Check this PC's internet connection.")

    def _online_worked(self):
        if not self.online:
            self.online = True
            self.device = ONLINE_NAME
            if self.state != "ready":
                self._set("ready")

    def _start_offline(self):
        """Load NLLB in the background (once), as the backup when online translation is not reachable."""
        with self._load_lock:
            if self._offline_started or self._fn is not None:
                return
            self._offline_started = True
        print("[LANGUAGE] Using the offline translation model while online translation is not reachable.")
        if self.state != "loading":
            self._set("loading")
        threading.Thread(target=self._load_offline, daemon=True).start()

    def _set(self, state, error=""):
        self.state, self.error = state, error
        if self.on_change:
            try:
                self.on_change(self.status())
            except Exception:
                pass

    def ensure_loading(self, retry=False):
        """Start loading if it hasn't been (returns at once). After a failure it tries again when asked
        to (`retry`) or a minute later, so fixing the internet connection is enough."""
        with self._load_lock:
            if self.state in ("loading", "ready"):
                return
            if self.state == "error" and not retry and time.time() - self._failed_at < 60:
                return
            if self._fn is None:
                self._offline_started = False  # nothing is loading (the state would say so): start afresh
            self.state, self.error = "loading", ""
        if self.on_change:
            self.on_change(self.status())
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        if TRANSLATE_MODE != "offline":
            start = time.time()
            try:
                sample = online_translate("Good morning, how are you?", "en", "bn")
                if not BENGALI_CHARS.search(sample):
                    raise ValueError(f"the test translation was not Bangla: {sample!r}")
                self.online, self._online_retry_at, self.device = True, 0.0, ONLINE_NAME
                print(f"[LANGUAGE] Online translation works ({int((time.time() - start) * 1000)} ms): "
                      "Bangla comes from Google Translate.")
                self._set("ready")
                return
            except Exception as exc:
                self._online_retry_at = time.time() + ONLINE_RETRY_S
                print(f"[LANGUAGE] Online translation is not reachable ({type(exc).__name__}: {exc}).")
                if TRANSLATE_MODE == "online":
                    self._failed_at = time.time()
                    self._set("error", f"Online translation is not reachable ({type(exc).__name__}: {exc}). "
                                       "Check this PC's internet connection.")
                    return
        with self._load_lock:
            if self._offline_started:
                return
            self._offline_started = True
        self._load_offline()

    def _load_offline(self):
        start = time.time()
        try:
            print(f"[LANGUAGE] Loading the translation model {MODEL_NAME} "
                  "(the first time downloads about 2.5 GB)...")
            self.progress = None
            self._fn = self._build()
            self.progress = None
            sample = self._fn("Good morning, how are you?", "en", "bn")
            if not BENGALI_CHARS.search(sample or ""):
                raise RuntimeError(f"the model's test translation was not Bangla: {sample!r}")
            print(f"[LANGUAGE] Translation model ready on {self.device} in {time.time() - start:.1f} s.")
            if self.online:
                self.device = ONLINE_NAME
            self._set("ready")
        except Exception as exc:
            self._fn = None
            self.progress = None
            self._failed_at = time.time()
            self._offline_started = False
            print(f"[LANGUAGE] Translation model not available ({type(exc).__name__}: {exc}). "
                  "Replies stay in English until it loads.")
            self._set("error", f"{type(exc).__name__}: {exc}")

    def _on_download(self, done, total):
        pct = int(done * 100 / total) if total else 0
        if pct != self.progress:
            self.progress = pct
            if pct % 10 == 0:
                print(f"[LANGUAGE] Downloading the translation model: {pct}% "
                      f"({done >> 20} of {total >> 20} MB)")
            if self.on_change:
                try:
                    self.on_change(self.status())
                except Exception:
                    pass

    def _build(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        device = DEVICE if DEVICE in ("cuda", "cpu") else ("cuda" if torch.cuda.is_available() else "cpu")
        if device == "cuda" and DEVICE != "cuda":
            # auto: the model needs about 1.3 GB plus working room. On a full card (8 GB with the
            # other models) it would spill into shared memory and slow everything, so use the processor.
            try:
                free = torch.cuda.mem_get_info()[0] / 2 ** 30
            except Exception:
                free = None
            if free is not None and free < MIN_FREE_VRAM_GB:
                print(f"[LANGUAGE] Only {free:.1f} GB of VRAM is free, so the translation model runs on "
                      "the processor (a little slower). Set ARGUS_TRANSLATE_DEVICE=cuda to force the GPU.")
                device = "cpu"
        source, extra, download_error = MODEL_NAME, {}, None
        if not os.path.isdir(MODEL_NAME):
            try:
                source = fetch_model(MODEL_NAME, on_progress=self._on_download, **NLLB_FILES)
            except Exception as exc:
                # No download: the model may still be in the Hugging Face cache from an earlier run.
                download_error, extra = exc, {"local_files_only": True}
                print(f"[LANGUAGE] Download failed ({type(exc).__name__}: {exc}).")
        try:
            tok = AutoTokenizer.from_pretrained(source, **extra)
            model = AutoModelForSeq2SeqLM.from_pretrained(source, **extra)
        except Exception:
            if download_error is None:
                raise
            raise RuntimeError(
                f"This PC could not download the Bengali translation model from {HF_URL} "
                f"({type(download_error).__name__}: {download_error}). Check the PC's internet connection and "
                f"choose Bengali again; the download continues where it stopped. Or copy the folder "
                f"{model_folder(MODEL_NAME)} from a PC that has it.") from download_error
        model.eval()

        def make(model):
            def run(text, src, tgt):
                tok.src_lang = NLLB_CODES[src]
                enc = tok(text, return_tensors="pt", truncation=True, max_length=256).to(model.device)
                with torch.inference_mode():
                    out = model.generate(
                        **enc, forced_bos_token_id=tok.convert_tokens_to_ids(NLLB_CODES[tgt]),
                        num_beams=BEAMS, do_sample=False,
                        max_new_tokens=min(256, int(enc["input_ids"].shape[1] * 2.5) + 16))
                return tok.batch_decode(out, skip_special_tokens=True)[0].strip()
            return run

        if device == "cuda":
            # Half precision needs about 1.3 GB of VRAM. If its output is not Bangla, use full precision.
            try:
                run = make(model.half().to(device))
                if BENGALI_CHARS.search(run("Good morning, how are you?", "en", "bn")):
                    self.device = "cuda (half precision)"
                    return run
                print("[LANGUAGE] Half precision gave a bad translation; using full precision.")
            except Exception as exc:
                if "out of memory" in str(exc).lower():
                    print("[LANGUAGE] The GPU is out of memory; the translation model runs on the processor.")
                    device = "cpu"
                    model = model.float().to("cpu")
                    torch.cuda.empty_cache()
                else:
                    print(f"[LANGUAGE] Half precision failed ({type(exc).__name__}: {exc}); using full precision.")
            model = model.float()
        self.device = device
        return make(model.to(device))

    def translate(self, text, src, tgt):
        """Translate one sentence or short text. Raises RuntimeError when the model isn't loaded."""
        text = (text or "").strip()
        if not text or src == tgt:
            return text
        key = (src, tgt, text)
        with self._run_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        out = None
        if TRANSLATE_MODE != "offline" and time.time() >= self._online_retry_at:
            try:
                out = online_translate(text, src, tgt)
                self._online_worked()
            except Exception as exc:
                self._online_failed(exc)
        if out is None:
            with self._run_lock:
                if self._fn is None:
                    raise RuntimeError("translation model not loaded")
                out = self._fn(text, src, tgt)
        with self._run_lock:
            self._cache[key] = out
            while len(self._cache) > 500:
                self._cache.popitem(last=False)
        return out


translator = Translator()


def to_bangla(text, source="en"):
    """English (or German) text -> Bangla, sentence by sentence. Returns None when a sentence needs the
    translation model and it isn't ready yet; the caller then speaks the original text."""
    if not (text or "").strip():
        return text
    if has_bengali(text):
        return text
    out = []
    for sentence in split_sentences(text):
        fixed = (_fixed_bn(sentence) or _scene_bn(sentence)) if source == "en" else None
        if fixed is None:
            if not translator.ready:
                return None
            try:
                fixed = translator.translate(sentence, source, "bn")
            except Exception as exc:
                print(f"[LANGUAGE] Translation failed ({type(exc).__name__}: {exc}): {sentence!r}")
                return None
        if fixed:
            out.append(fixed)
    return " ".join(out)


def to_english(text):
    """A Bangla question -> English for the model. Returns None when the model isn't ready."""
    if not translator.ready:
        return None
    try:
        return translator.translate(" ".join(text.split()), "bn", "en")
    except Exception as exc:
        print(f"[LANGUAGE] Translation failed ({type(exc).__name__}: {exc}): {text!r}")
        return None


# ------------------------------------------------------------------
# Numbers in Bangla words (for the offline Bangla voice, which cannot read digits)
# ------------------------------------------------------------------
_BN_DIGITS = "০১২৩৪৫৬৭৮৯"
_DIGIT_WORDS = ["শূন্য", "এক", "দুই", "তিন", "চার", "পাঁচ", "ছয়", "সাত", "আট", "নয়"]
_BELOW_100 = (
    "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ "
    "এগারো বারো তেরো চৌদ্দ পনেরো ষোলো সতেরো আঠারো উনিশ বিশ "
    "একুশ বাইশ তেইশ চব্বিশ পঁচিশ ছাব্বিশ সাতাশ আটাশ ঊনত্রিশ ত্রিশ "
    "একত্রিশ বত্রিশ তেত্রিশ চৌত্রিশ পঁয়ত্রিশ ছত্রিশ সাঁইত্রিশ আটত্রিশ ঊনচল্লিশ চল্লিশ "
    "একচল্লিশ বিয়াল্লিশ তেতাল্লিশ চুয়াল্লিশ পঁয়তাল্লিশ ছেচল্লিশ সাতচল্লিশ আটচল্লিশ ঊনপঞ্চাশ পঞ্চাশ "
    "একান্ন বায়ান্ন তিপ্পান্ন চুয়ান্ন পঞ্চান্ন ছাপ্পান্ন সাতান্ন আটান্ন ঊনষাট ষাট "
    "একষট্টি বাষট্টি তেষট্টি চৌষট্টি পঁয়ষট্টি ছেষট্টি সাতষট্টি আটষট্টি ঊনসত্তর সত্তর "
    "একাত্তর বাহাত্তর তিয়াত্তর চুয়াত্তর পঁচাত্তর ছিয়াত্তর সাতাত্তর আটাত্তর ঊনআশি আশি "
    "একাশি বিরাশি তিরাশি চুরাশি পঁচাশি ছিয়াশি সাতাশি আটাশি ঊননব্বই নব্বই "
    "একানব্বই বিরানব্বই তিরানব্বই চুরানব্বই পঁচানব্বই ছিয়ানব্বই সাতানব্বই আটানব্বই নিরানব্বই").split()
assert len(_BELOW_100) == 100


def number_words_bn(n):
    """0..999,999,999 in Bangla words (crore / lakh / hazar / sho)."""
    if n < 100:
        return _BELOW_100[n]
    parts = []
    for size, name in ((10_000_000, "কোটি"), (100_000, "লক্ষ"), (1000, "হাজার")):
        if n >= size:
            parts.append(f"{_BELOW_100[n // size]} {name}")
            n %= size
    if n >= 100:
        parts.append(f"{_DIGIT_WORDS[n // 100]}শ")
        n %= 100
    if n:
        parts.append(_BELOW_100[n])
    return " ".join(parts)


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def spell_numbers_bn(text):
    """Replace digits (Latin or Bangla) with Bangla number words: '৫০০ টাকা' -> 'পাঁচশ টাকা'."""
    text = (text or "").translate({ord(b): str(i) for i, b in enumerate(_BN_DIGITS)})

    def spell(m):
        raw = m.group(0).rstrip(",")
        tail = m.group(0)[len(raw):]
        whole, _, frac = raw.replace(",", "").partition(".")
        if (len(whole) > 1 and whole.startswith("0")) or len(whole) > 9:
            words = " ".join(_DIGIT_WORDS[int(d)] for d in whole)  # phone numbers, codes
        else:
            words = number_words_bn(int(whole))
        if frac:
            words += " দশমিক " + " ".join(_DIGIT_WORDS[int(d)] for d in frac)
        return f" {words} {tail}"

    text = _NUMBER.sub(spell, text).replace("%", " শতাংশ ")
    return " ".join(text.split())
