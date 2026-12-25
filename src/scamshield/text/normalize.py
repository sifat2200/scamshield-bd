"""Text normalization for Bangla, English and Banglish messages.

Two levels:
- `deobfuscate(text)` undoes tricks scammers use to dodge filters (look-alike
  letters, invisible characters, leetspeak, spaced-out letters, defanged links,
  Bangla digits) and lower-cases Latin text.
- `normalize(text)` additionally replaces links, phone numbers, e-mails, masked
  IDs and numbers with placeholder words. Every dataset masks private data in
  its own way (BTTC writes XXXXX, others delete it); mapping all of them to the
  same placeholders stops a model from learning which dataset a message came
  from instead of what the message says.
"""
from __future__ import annotations

import re
import unicodedata

# Invisible characters, written as code points so the source stays plain ASCII.
_INVISIBLE = [0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x00AD, 0x180E, 0x2028, 0x2029]
_INVISIBLE_RE = re.compile("[" + "".join(chr(c) for c in _INVISIBLE) + "]")

# Cyrillic and Greek letters that look like Latin letters.
_HOMOGLYPHS = {
    0x0430: "a", 0x0435: "e", 0x043E: "o", 0x0440: "p", 0x0441: "c", 0x0443: "y",
    0x0445: "x", 0x0456: "i", 0x0458: "j", 0x0455: "s", 0x0501: "d", 0x04CF: "l",
    0x0410: "A", 0x0412: "B", 0x0415: "E", 0x041A: "K", 0x041C: "M", 0x041D: "H",
    0x041E: "O", 0x0420: "P", 0x0421: "C", 0x0422: "T", 0x0425: "X", 0x0406: "I",
    0x03BF: "o", 0x03B1: "a", 0x03B5: "e", 0x03C1: "p", 0x03BD: "v", 0x03C4: "t",
    0x0391: "A", 0x0392: "B", 0x0395: "E", 0x0397: "H", 0x0399: "I", 0x039A: "K",
    0x039C: "M", 0x039D: "N", 0x039F: "O", 0x03A1: "P", 0x03A4: "T", 0x03A7: "X",
    0x03A5: "Y", 0x0396: "Z",
}
_HOMOGLYPH_TABLE = {k: v for k, v in _HOMOGLYPHS.items()}

# Bangla digits 0-9 -> ASCII digits.
_BN_DIGITS = {0x09E6 + i: str(i) for i in range(10)}

_TRANSLATE = {**_HOMOGLYPH_TABLE, **_BN_DIGITS}

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_LETTER = "a-z"

URL_RE = re.compile(
    r"(?:h[tx]{2}ps?://|www\.)\S+"
    r"|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|net|org|xyz|top|info|bd|me|ly|io|link|click|site|"
    r"online|shop|app|live|club|vip|pro|co|in|gl|gd|cc|tk|ml|ga|cf|biz|store|win|bet)\b(?:/\S*)?"
)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE_RE = re.compile(r"(?<![\w])(?:\+?88)?0?1[3-9][0-9x]{7,8}(?![\w])")
MASKED_RE = re.compile(r"\bx{4,}\b")
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
SPACED_RE = re.compile(r"(?<![a-z])(?:[a-z][ .\-_*]){3,}[a-z](?![a-z])")
REPEAT_RE = re.compile(r"(.)\1{2,}")
SPACE_RE = re.compile(r"\s+")
_LEET_TOKEN_RE = re.compile(rf"[{_LETTER}][0-9@$]+[{_LETTER}]")

PLACEHOLDERS = ("xurlx", "xemailx", "xphonex", "xidx", "xnumx")


def _refang(s: str) -> str:
    s = re.sub(r"hxxp", "http", s)
    s = re.sub(r"\[\.\]|\(\.\)|\{\.\}|\[dot\]|\(dot\)", ".", s)
    s = re.sub(r"\[:\]", ":", s)
    return s


def _undo_leet(s: str) -> str:
    out = []
    for tok in s.split(" "):
        is_email = "@" in tok and "." in tok.split("@")[-1]
        if not is_email and _LEET_TOKEN_RE.search(tok):
            tok = tok.translate(_LEET)
        out.append(tok)
    return " ".join(out)


def _join_spaced(m: re.Match) -> str:
    return re.sub(r"[ .\-_*]", "", m.group(0))


def deobfuscate(text: object) -> str:
    """Undo common obfuscation and lower-case Latin text. Keeps links and numbers."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = _INVISIBLE_RE.sub("", s)
    s = s.translate(_TRANSLATE)
    s = s.casefold()
    s = _refang(s)
    s = SPACED_RE.sub(_join_spaced, s)
    s = SPACE_RE.sub(" ", s).strip()
    s = _undo_leet(s)
    return s


def mask(s: str) -> str:
    """Replace links, e-mails, phones, masked IDs and numbers with placeholders."""
    s = EMAIL_RE.sub(" xemailx ", s)
    s = URL_RE.sub(" xurlx ", s)
    s = PHONE_RE.sub(" xphonex ", s)
    s = MASKED_RE.sub(" xidx ", s)
    s = NUMBER_RE.sub(" xnumx ", s)
    s = REPEAT_RE.sub(r"\1\1", s)
    return SPACE_RE.sub(" ", s).strip()


def normalize(text: object) -> str:
    """Full normalization used by the models."""
    return mask(deobfuscate(text))


def basic(text: object) -> str:
    """Minimal preprocessing used by the no-normalization ablation."""
    return "" if text is None else str(text).lower()


def script_profile(text: str) -> dict[str, float]:
    """Share of Bangla letters, Latin letters and digits among non-space characters."""
    chars = [c for c in str(text) if not c.isspace()]
    n = max(len(chars), 1)
    bangla = sum(0x0980 <= ord(c) <= 0x09FF for c in chars)
    latin = sum(("a" <= c.lower() <= "z") for c in chars)
    digit = sum(c.isdigit() for c in chars)
    return {"bangla": bangla / n, "latin": latin / n, "digit": digit / n}


# Common Bangla words written in Latin letters. Used only to tag messages as
# Banglish for the analysis by script; not used as model features.
_BANGLISH_WORDS = set(
    "ami tumi apni apnar tomar amar apnake ache achen hobe hoise hoyeche korun koren kori "
    "korte taka pathan pathiye kintu ekhon ekhoni dite nite jonno sathe bhai apu vai "
    "dhonnobad shuvo nijer tader amader kotha bolun bolen jante janun dekhun ase nai na "
    "hoy hoibe korben nibe deben din nin".split()
)


def script_tag(text: str) -> str:
    """Tag a message as bangla, english, banglish or mixed (a heuristic)."""
    p = script_profile(text)
    if p["bangla"] > 0.6:
        return "bangla"
    if p["bangla"] > 0.1 and p["latin"] > 0.1:
        return "mixed"
    words = re.findall(r"[a-z]+", str(text).lower())
    if words and sum(w in _BANGLISH_WORDS for w in words) / len(words) >= 0.15:
        return "banglish"
    if p["latin"] > 0:
        return "english"
    return "other"
