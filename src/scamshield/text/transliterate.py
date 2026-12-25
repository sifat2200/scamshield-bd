"""Rule-based Bangla script -> Banglish (romanized Bangla) transliteration.

No public scam dataset has Banglish messages, yet many real scams in Bangladesh
are written that way. This transliterator turns Bangla messages into the kind
of Banglish people type ("টাকা পাঠান" -> "taka pathan"), which lets the project
(1) test how a model trained on Bangla script copes with Banglish and
(2) add Banglish copies to the training data.

It follows common typing habits, not a formal standard, so the output is
approximate (for example the inherent vowel is kept inside words).
"""
from __future__ import annotations

import unicodedata

INDEPENDENT_VOWELS = {
    0x0985: "o", 0x0986: "a", 0x0987: "i", 0x0988: "i", 0x0989: "u", 0x098A: "u",
    0x098B: "ri", 0x098F: "e", 0x0990: "oi", 0x0993: "o", 0x0994: "ou",
}
VOWEL_SIGNS = {
    0x09BE: "a", 0x09BF: "i", 0x09C0: "i", 0x09C1: "u", 0x09C2: "u", 0x09C3: "ri",
    0x09C7: "e", 0x09C8: "oi", 0x09CB: "o", 0x09CC: "ou",
}
CONSONANTS = {
    0x0995: "k", 0x0996: "kh", 0x0997: "g", 0x0998: "gh", 0x0999: "ng",
    0x099A: "ch", 0x099B: "ch", 0x099C: "j", 0x099D: "jh", 0x099E: "n",
    0x099F: "t", 0x09A0: "th", 0x09A1: "d", 0x09A2: "dh", 0x09A3: "n",
    0x09A4: "t", 0x09A5: "th", 0x09A6: "d", 0x09A7: "dh", 0x09A8: "n",
    0x09AA: "p", 0x09AB: "f", 0x09AC: "b", 0x09AD: "bh", 0x09AE: "m",
    0x09AF: "j", 0x09B0: "r", 0x09B2: "l", 0x09B6: "sh", 0x09B7: "sh",
    0x09B8: "s", 0x09B9: "h", 0x09DC: "r", 0x09DD: "rh", 0x09DF: "y",
}
KHANDA_TA = 0x09CE  # standalone "t", no inherent vowel
HASANTA = 0x09CD
NUKTA = 0x09BC
YA = 0x09AF
ANUSVARA, VISARGA, CHANDRABINDU = 0x0982, 0x0983, 0x0981
DANDA, DOUBLE_DANDA = 0x0964, 0x0965

# Base consonant + nukta -> precomposed letter (NFC/NFKC split these apart).
_NUKTA_PAIRS = {0x09A1: 0x09DC, 0x09A2: 0x09DD, 0x09AF: 0x09DF}


def _compose_nukta(chars: list[int]) -> list[int]:
    out: list[int] = []
    for c in chars:
        if c == NUKTA and out and out[-1] in _NUKTA_PAIRS:
            out[-1] = _NUKTA_PAIRS[out[-1]]
        elif c != NUKTA:
            out.append(c)
    return out


def bangla_to_banglish(text: str) -> str:
    """Transliterate the Bangla parts of `text`; other characters pass through."""
    chars = _compose_nukta([ord(c) for c in unicodedata.normalize("NFC", str(text))])
    out: list[str] = []
    pending = False  # a consonant is waiting for its vowel
    i = 0
    while i < len(chars):
        c = chars[i]
        nxt = chars[i + 1] if i + 1 < len(chars) else None
        if c in CONSONANTS:
            # Ya-phala (hasanta + ya after a consonant) is silent in Banglish typing.
            if c == YA and out and i >= 1 and chars[i - 1] == HASANTA:
                i += 1
                continue
            if pending:
                out.append("o")
            out.append(CONSONANTS[c])
            pending = True
        elif c in VOWEL_SIGNS:
            out.append(VOWEL_SIGNS[c])
            pending = False
        elif c == HASANTA:
            pending = False
        elif c in INDEPENDENT_VOWELS:
            if pending:
                out.append("o")
            # "অ্যা" is typed as "a".
            if c == 0x0985 and nxt == HASANTA and chars[i + 2:i + 3] == [YA]:
                out.append("a")
                i += 3
                if i < len(chars) and chars[i] == 0x09BE:
                    i += 1
                pending = False
                continue
            out.append(INDEPENDENT_VOWELS[c])
            pending = False
        elif c == KHANDA_TA:
            if pending:
                out.append("o")
            out.append("t")
            pending = False
        elif c in (ANUSVARA, VISARGA, CHANDRABINDU):
            if pending:
                out.append("o")
            out.append({ANUSVARA: "ng", VISARGA: "h", CHANDRABINDU: "n"}[c])
            pending = False
        elif 0x09E6 <= c <= 0x09EF:
            pending = False
            out.append(str(c - 0x09E6))
        elif c in (DANDA, DOUBLE_DANDA):
            pending = False
            out.append(".")
        else:
            # Word boundary or non-Bangla character: the final inherent vowel is dropped.
            pending = False
            out.append(chr(c))
        i += 1
    return "".join(out)
