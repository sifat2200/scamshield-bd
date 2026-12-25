"""Hand-crafted risk indicators in English, Bangla and Banglish.

They serve two purposes: extra model features, and plain-language reasons in
the app ("asks for an OTP or PIN", "mentions a mobile wallet").
"""
from __future__ import annotations

import math
import re
import unicodedata

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

from ..text.normalize import EMAIL_RE, PHONE_RE, URL_RE, basic, deobfuscate, script_profile


def _rx(pattern: str) -> re.Pattern:
    # Bangla in the pattern gets the same Unicode form as normalized text.
    return re.compile(unicodedata.normalize("NFKC", pattern))


# Keywords must not fire inside unrelated words (বন্ধু "friend" is not বন্ধ "closed").
# `\b` does not work for Bangla because vowel signs are not `\w`, so this asks for
# "no Bangla letter or sign just before". Suffixes after a word stay allowed.
_BN_START = r"(?<![\u0980-\u09FF])"

# উপায় is the Upay wallet and also the everyday word "way", and নগদ is Nagad and
# also "cash". উপায় counts only in a wallet list or before a wallet word; নগদ does
# not count before a word that makes it "cash".
_UPAY_BN = (r"(?<=/)উপায়|(?<=নগদ,)উপায়|উপায়(?=\s*/)|"
            r"উপায়(?=\s*(?:অ্যাপ|এ্যাপ|একাউন্ট|অ্যাকাউন্ট|এ্যাকাউন্ট|ওয়ালেট|এজেন্ট|পিন|নম্বর|নাম্বার|"
            r"থেকে (?:রিচার্জ|টাকা)))")
_NAGAD_BN = _BN_START + r"নগদ(?!\s*(?:অর্থ|টাকা|মূল্য|৳|পুরস্কার|ছাড়))"

# name -> (regex, explanation shown to users)
INDICATORS: dict[str, tuple[re.Pattern, str]] = {
    "mobile_wallet": (_rx(r"b-?kash|bikash|nagad|nogod|rocket|upay|"
                          r"\btap (?:account|wallet|app|pin|agent)\b|(?<=/)tap\b|"
                          r"বিকাশ|" + _NAGAD_BN + "|" + _BN_START + r"রকেট|" + _UPAY_BN),
                      "Mentions a mobile wallet (bKash, Nagad, Rocket, Upay)"),
    "otp_pin": (_rx(r"\botp\b|\bpin\b|password|passcode|verification code|secret code|"
                    r"ওটিপি|পাসওয়ার্ড|গোপন(?!ীয়)|ভেরিফিকেশন|কোড|"
                    + _BN_START + r"পিন(?!্)"),
                "Asks about an OTP, PIN, password or code"),
    "urgency": (_rx(r"urgent|immediately|right now|asap|within \d* ?hours?|last chance|expire|today only|"
                    r"জরুরি|এখনই|দ্রুত|অবিলম্বে|শীঘ্রই|শেষ সুযোগ|joruri|ekhoni|taratari"),
                "Creates urgency"),
    "account_threat": (_rx(r"\b(?:un)?block|\block(?:ed|ing|s|out)?\b|\bclosed\b|suspend|deactivat|terminate|"
                           r"ব্লক|স্থগিত|bondho|" + _BN_START + r"বন্ধ(?![ুীনক])"),
                       "Threatens that an account will be blocked or closed"),
    "prize": (_rx(r"congratulat|winner|\bwon\b|\bwin\b|prize|lottery|lucky|reward|jackpot|"
                  r"অভিনন্দন|বিজয়ী|জিতেছেন|পুরস্কার|লটারি|উপহার|puroskar|obhinondon"),
              "Mentions a prize, lottery or reward"),
    "money": (_rx(r"\btk\b|taka|৳|টাকা|\$|\busd\b|\bbdt\b|dollar"), "Mentions money"),
    "send_money": (_rx(r"send money|cash ?out|\bsend\b|transfer|deposit|pay now|"
                       r"পাঠান|পাঠিয়ে|ক্যাশ ?আউট|সেন্ড মানি|জমা দিন|pathan|pathiye"),
                   "Asks you to send, deposit or transfer money"),
    "job_loan": (_rx(r"\bjob\b|vacancy|salary|part.?time|work from home|(?<!l)earn|income|loan|"
                     r"ঋণ|চাকরি|বেতন|আয় করুন|ইনকাম|চাকুরী|" + _BN_START + r"লোন"),
                 "Mentions a job, income or loan"),
    "gambling": (_rx(r"\bbet\b|betting|casino|1xbet|\bslot|jackpot|ক্যাসিনো|জুয়া|বেটিং|মেলবেট|"
                     + _BN_START + r"বাজি|" + _BN_START + r"বেট(?!া|ি)"),
                 "Mentions betting or gambling"),
    "call_to_action": (_rx(r"click|visit|call now|reply|dial|tap here|join|ক্লিক|কল করুন|ভিজিট|ডায়াল|যোগ দিন"),
                       "Pushes you to click, call or reply"),
    "short_link": (_rx(r"bit\.ly|tinyurl|t\.me|wa\.me|goo\.gl|cutt\.ly|is\.gd|rb\.gy|tiny\.cc"),
                   "Contains a short or chat link that hides its destination"),
    "telco_offer": (_rx(r"\bgp\b|grameenphone|robi|airtel|banglalink|teletalk|internet|\bgb\b|\bmb\b|minute|"
                        r"মিনিট|জিবি|এমবি|ইন্টারনেট|প্যাক|রিচার্জ"),
                    "Looks like a mobile operator offer"),
    # ছাড়া ("without") and ছাড়িয়ে are not discounts; মূল্যছাড় is.
    "discount": (_rx(r"discount|% ?off|\bsale\b|offer|cashback|ছাড়(?!া|ি)|অফার|ডিসকাউন্ট|ক্যাশব্যাক"),
                 "Talks about a discount or offer"),
    "transaction_notice": (_rx(r"received|balance|trxid|txnid|transaction id|successful|"
                               r"গ্রহণ করেছেন|জমা হয়েছে|ব্যালেন্স|সফল"),
                           "Reads like a transaction notice"),
}

# A greeting alone is not a prize offer. The model still counts the word as a
# feature; only the reason shown to people leaves it out.
_GREETING = _rx(r"congratulat\w*|অভিনন্দন|obhinondon")

LINK_EXPLANATION = "Contains a link"
PHONE_EXPLANATION = "Contains a phone number"


def find_indicators(text: str) -> dict[str, int]:
    """Count indicator matches on the deobfuscated text."""
    s = deobfuscate(text)
    counts = {name: len(rx.findall(s)) for name, (rx, _) in INDICATORS.items()}
    counts["link"] = len(URL_RE.findall(s))
    counts["phone"] = len(PHONE_RE.findall(s))
    counts["email"] = len(EMAIL_RE.findall(s))
    return counts


def explain_indicators(text: str) -> list[str]:
    found = find_indicators(text)
    if found["prize"] and not INDICATORS["prize"][0].search(_GREETING.sub(" ", deobfuscate(text))):
        found["prize"] = 0
    reasons = [INDICATORS[n][1] for n in INDICATORS if found[n] > 0]
    if found["link"]:
        reasons.append(LINK_EXPLANATION)
    if found["phone"]:
        reasons.append(PHONE_EXPLANATION)
    return reasons


FEATURE_NAMES = list(INDICATORS) + ["link", "phone", "email", "log_len", "frac_bangla",
                                    "frac_latin", "frac_digit", "n_exclaim"]


class IndicatorFeatures(BaseEstimator, TransformerMixin):
    """Indicator flags plus simple shape statistics, scaled to [0, 1].

    deobfuscate=False is the no-normalization ablation: patterns then see the raw,
    lower-cased text.
    """

    def __init__(self, deobfuscate: bool = True):
        self.deobfuscate = deobfuscate

    def fit(self, X, y=None):
        rows = self._raw(X)
        self.max_ = np.maximum(rows.max(axis=0), 1e-9)
        return self

    def transform(self, X):
        return sparse.csr_matrix(np.clip(self._raw(X) / self.max_, 0, 1))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"ind__{n}" for n in FEATURE_NAMES])

    def _raw(self, X) -> np.ndarray:
        out = np.zeros((len(X), len(FEATURE_NAMES)), dtype=float)
        for i, t in enumerate(X):
            t = "" if t is None else str(t)
            s = deobfuscate(t) if self.deobfuscate else basic(t)
            flags = [min(len(rx.findall(s)), 3) for rx, _ in INDICATORS.values()]
            flags += [min(len(URL_RE.findall(s)), 3), min(len(PHONE_RE.findall(s)), 3),
                      min(len(EMAIL_RE.findall(s)), 3)]
            # Shape features read the same cleaned text as the flags, so invisible or
            # look-alike characters cannot change them.
            prof = script_profile(s)
            out[i] = flags + [math.log1p(len(s)), prof["bangla"], prof["latin"], prof["digit"],
                              min(s.count("!"), 5)]
        return out
