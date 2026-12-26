"""Check that the browser engine gives the same answers as the Python model.

Run after `python -m scamshield site` (needs Node.js):
    python scripts/check_site_parity.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scamshield.config import Config  # noqa: E402
from scamshield.text.attacks import attack_all  # noqa: E402
from scamshield.text.normalize import normalize  # noqa: E402
from scamshield.training import load_model  # noqa: E402


def compare(model, texts: list[str], docs: Path, tolerance: float = 0.002) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        messages = Path(tmp) / "messages.json"
        messages.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
        out = subprocess.run(["node", str(ROOT / "scripts" / "site_parity.js"), str(docs / "engine.js"),
                              str(docs / "model.json"), str(messages)],
                             capture_output=True, check=True, encoding="utf-8").stdout
    browser = json.loads(out)
    proba = model.predict_proba3(texts)
    result = {"messages": len(texts), "max_probability_gap": 0.0, "normalized_differs": [],
              "label_differs": [], "reasons_differ": []}
    for text, got, p, label in zip(texts, browser, proba, model.predict3(texts)):
        gap = max(abs(got["probabilities"][k] - float(v)) for k, v in zip(("HAM", "PROMO", "SCAM"), p))
        result["max_probability_gap"] = max(result["max_probability_gap"], round(gap, 5))
        if got["normalized"] != normalize(text):
            result["normalized_differs"].append(text)
        if got["label"] != label and abs(float(p[2]) - 0.5) > tolerance:
            result["label_differs"].append(text)
    for text, got in list(zip(texts, browser))[::7]:  # explain() is slow; a sample is enough
        want = model.explain(text)
        if got["reasons"] != want["reasons"]:
            result["reasons_differ"].append(text)
    return result


def main() -> int:
    cfg = Config.load(root=ROOT)
    model = load_model(cfg.path("models_dir") / "scamshield_browser.joblib")
    import pandas as pd
    texts = pd.read_csv(cfg.processed_csv, keep_default_na=False)["text"].tolist()
    test = pd.read_csv(cfg.processed_csv, keep_default_na=False).query("split == 'test'")["text"].tolist()
    for attack in ("banglish", "combined", "homoglyph", "zero_width", "leetspeak", "spaced_letters",
                   "bangla_digits", "defanged_links"):
        texts += attack_all(test[::4], attack, 0.3, 7)
    result = compare(model, texts, ROOT / "docs")
    print(json.dumps({k: (v if not isinstance(v, list) else {"count": len(v), "examples": v[:3]})
                      for k, v in result.items()}, ensure_ascii=False, indent=2))
    bad = result["max_probability_gap"] > 0.002 or result["normalized_differs"] or result["label_differs"] \
        or result["reasons_differ"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
