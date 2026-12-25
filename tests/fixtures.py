"""Small made-up datasets in the three source formats, for tests only.

These messages are written for testing the code paths. They are not real data
and no reported result may come from them.
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

SCAM = [
    "Your bKash account will be blocked. Send your PIN to {phone} now",
    "Congratulations! You won {amount} taka. Click {url} to claim",
    "Urgent: verify your Nagad wallet at {url} within 24 hours",
    "আপনার বিকাশ একাউন্ট বন্ধ হয়ে যাবে। এখনই পিন নম্বর দিন {phone}",
    "অভিনন্দন! আপনি {amount} টাকা জিতেছেন। পুরস্কার পেতে {url} এ ক্লিক করুন",
    "জরুরি: আপনার নগদ একাউন্টে সমস্যা। ওটিপি কোড পাঠান {phone}",
    "Part time job, earn {amount} tk daily from home. Join {url}",
    "Ghore bose income korun {amount} taka, join korun {url}",
    "1xbet e bet korun, jackpot {amount} taka bonus {url}",
]
PROMO = [
    "GP offer: {gb}GB internet only {amount} tk. Dial *121*{n}#",
    "Robi: {gb}GB pack at {amount} Tk for 7 days. Recharge now",
    "গ্রামীণফোন অফার: {gb} জিবি ইন্টারনেট মাত্র {amount} টাকায়",
    "বাংলালিংক: {n} মিনিট মাত্র {amount} টাকা, অফারটি নিতে ডায়াল করুন",
    "Eid sale! Flat {n}% off at our shop. Visit {url}",
    "ঈদ উপলক্ষে {n}% ছাড়! আজই কিনুন",
]
HAM = [
    "Ami {n} tar dike ashbo, tumi ready theko",
    "You have received Tk {amount} from {phone}. Balance Tk {amount2}. TrxID {trx}",
    "আপনার একাউন্টে {amount} টাকা জমা হয়েছে। ব্যালেন্স {amount2} টাকা",
    "ভাই, কাল সকালে {n}টায় মিটিং আছে",
    "Can you send me the class notes for chapter {n}?",
    "Your appointment is confirmed for {n} pm tomorrow",
    "আম্মু, আমি বাসায় পৌঁছে গেছি",
]


_FILLER = ("please thanks ok now today sir madam bhai apu dear friend kindly asap soon again "
           "আজ ভাই আপু দয়া করে ধন্যবাদ এখন দ্রুত আবার সবাই").split()


def _fill(tpl: str, rng: random.Random) -> str:
    return tpl.format(
        phone="01" + str(rng.randint(3, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(8)),
        amount=rng.choice([50, 100, 500, 1000, 2500, 5000, 10000]) + rng.randint(0, 99),
        amount2=rng.randint(100, 99999), gb=rng.randint(1, 60), n=rng.randint(1, 99),
        trx="".join(rng.choice("ABCDEFGHJK0123456789") for _ in range(10)),
        url=rng.choice(["bit.ly/", "t.me/", "http://win-prize.xyz/", "www.shop.com.bd/"])
        + "".join(rng.choice("abcdefghijk") for _ in range(5)),
    ) + " " + " ".join(rng.sample(_FILLER, rng.randint(1, 4)))


def _rows(tpls, label, n, rng):
    return [(_fill(rng.choice(tpls), rng), label) for _ in range(n)]


def write_fixtures(root: Path, n: int = 120, seed: int = 0) -> None:
    rng = random.Random(seed)
    raw = root / "data" / "raw"
    (raw / "financial_scams").mkdir(parents=True, exist_ok=True)
    rows = _rows(SCAM, "scam", n, rng) + _rows(HAM + PROMO, "ham", n, rng)
    pd.DataFrame(rows, columns=["Message", "Label"]).to_csv(
        raw / "financial_scams" / "Financial scams detection dataset.csv", index=False, encoding="utf-8")

    (raw / "bttc").mkdir(parents=True, exist_ok=True)
    rows = _rows(SCAM, "SPAM", n, rng) + _rows(PROMO, "PROMO", n, rng) + _rows(HAM, "HAM", n, rng)
    df = pd.DataFrame(rows, columns=["Text", "Label"])
    df["Text_Clean"] = df["Text"]
    df["Source"] = [rng.choice(["SMS", "Telegram"]) for _ in range(len(df))]
    df["Annotation_Process"] = "MANUAL"
    df.to_csv(raw / "bttc" / "BTTC.csv", index=False, encoding="utf-8")

    (raw / "bangla_smish").mkdir(parents=True, exist_ok=True)
    rows = _rows(SCAM, "Smish", n, rng) + _rows(PROMO, "Promotional", n // 2, rng) + _rows(HAM, "Normal", n, rng)
    pd.DataFrame(rows, columns=["text", "label"])[["label", "text"]].to_csv(raw / "bangla_smish" / "bangla_smish.csv",
                                                         index=False, encoding="utf-8")


def write_test_config(root: Path, src_config: Path) -> Path:
    import yaml

    cfg = yaml.safe_load(src_config.read_text(encoding="utf-8"))
    cfg["seeds"] = [42, 7]
    cfg["adversarial_training"] = True
    cfg["dedup"]["near_dup_threshold"] = 0.995
    cfg["grid"] = {"logreg": {"C": [4.0]}, "cnb": {"alpha": [0.3]}, "knn": {"k": [5]},
                   "random_forest": {"n_estimators": [20]}, "mlp": {"hidden": [[32]], "svd": [32]}}
    cfg["features"]["max_char_features"] = 20000
    cfg["audit"] = {"sample_size": 400, "n_permutations": 3}
    cfg["sources"]["financial_scams"]["text_col"] = ""
    cfg["extra_train"] = "data/handwritten/train_extra.csv"
    (root / "data" / "handwritten").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([("Your parcel is held, pay the fee now", "scam"), ("Your parcel has arrived", "ham")],
                 columns=["text", "label"]).to_csv(root / cfg["extra_train"], index=False, encoding="utf-8")
    (root / "configs").mkdir(parents=True, exist_ok=True)
    out = root / "configs" / "config.yaml"
    out.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return out
