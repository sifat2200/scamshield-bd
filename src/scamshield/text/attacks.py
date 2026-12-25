"""Evasion attacks that scammers use, for the robustness benchmark.

Each attack keeps the meaning (and so the label) of a message but changes its
characters. The benchmark measures how much a model's score drops under each
attack; adversarial training adds attacked copies to the training part only.
"""
from __future__ import annotations

import random
from typing import Callable

from .transliterate import bangla_to_banglish

# Latin -> look-alike Cyrillic letters.
_HOMO = {"a": 0x0430, "e": 0x0435, "o": 0x043E, "p": 0x0440, "c": 0x0441, "y": 0x0443,
         "x": 0x0445, "i": 0x0456, "s": 0x0455, "A": 0x0410, "B": 0x0412, "E": 0x0415,
         "K": 0x041A, "M": 0x041C, "H": 0x041D, "O": 0x041E, "P": 0x0420, "C": 0x0421,
         "T": 0x0422, "X": 0x0425}
_LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}
_ZW = chr(0x200B)


def homoglyph(text: str, rng: random.Random, p: float) -> str:
    return "".join(chr(_HOMO[c]) if c in _HOMO and rng.random() < p else c for c in text)


def zero_width(text: str, rng: random.Random, p: float) -> str:
    return "".join(c + _ZW if c.isalpha() and rng.random() < p else c for c in text)


def leetspeak(text: str, rng: random.Random, p: float) -> str:
    out = []
    for w in text.split(" "):
        # Change letters inside words only, as real leetspeak does.
        if len(w) > 3 and rng.random() < max(p * 2, 0.5):
            w = w[0] + "".join(_LEET.get(c, c) if rng.random() < 0.7 else c for c in w[1:-1]) + w[-1]
        out.append(w)
    return " ".join(out)


def spaced(text: str, rng: random.Random, p: float) -> str:
    out = []
    for w in text.split(" "):
        if w.isascii() and w.isalpha() and len(w) >= 4 and rng.random() < p:
            w = " ".join(w)
        out.append(w)
    return "  ".join(out) if any(" " in x for x in out) else " ".join(out)


def bangla_digits(text: str, rng: random.Random, p: float) -> str:
    return "".join(chr(0x09E6 + int(c)) if c.isdigit() and c.isascii() else c for c in text)


def defang(text: str, rng: random.Random, p: float) -> str:
    return text.replace("http", "hxxp").replace(".com", "[.]com").replace(".xyz", "[.]xyz")


def banglish(text: str, rng: random.Random, p: float) -> str:
    return bangla_to_banglish(text)


def combined(text: str, rng: random.Random, p: float) -> str:
    for f in (banglish, leetspeak, homoglyph, zero_width):
        text = f(text, rng, p)
    return text


ATTACKS: dict[str, Callable[[str, random.Random, float], str]] = {
    "homoglyph": homoglyph,
    "zero_width": zero_width,
    "leetspeak": leetspeak,
    "spaced_letters": spaced,
    "bangla_digits": bangla_digits,
    "defanged_links": defang,
    "banglish": banglish,
    "combined": combined,
}


def attack_all(texts: list[str], name: str, p: float = 0.3, seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    f = ATTACKS[name]
    return [f(str(t), rng, p) for t in texts]


def random_attack(texts: list[str], p: float = 0.3, seed: int = 42) -> list[str]:
    """One randomly chosen attack per text (used for adversarial training)."""
    rng = random.Random(seed)
    names = [n for n in ATTACKS if n != "combined"]
    return [ATTACKS[rng.choice(names)](str(t), rng, p) for t in texts]
