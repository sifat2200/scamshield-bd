"""The static website must give the same answers as the Python model."""
import shutil
import sys
from pathlib import Path

import pytest

from fixtures import write_fixtures, write_test_config
from scamshield import site
from scamshield.cli import _load_processed, main
from scamshield.config import Config
from scamshield.training import load_model

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

# Obfuscation and odd characters, where the two languages are most likely to disagree.
TRICKY = [
    "Y0ur bKash acc0unt is bl0cked, v e r i f y at hxxp://bkash-help[.]xyz/a now!!!",
    "Your bK" + chr(0x0430) + "sh P" + chr(0x200B) + "IN is needed " + chr(0x1F600) + " call 01712345678",
    "আপনার একাউন্টে ৫,০০০ টাকা জমা হয়েছে। আজই ফি পরিশোধ করুন: bit.ly/abc",
    "Congratulations on your new job!", "mail me at someone@example.com", "XXXXXXX", "ok", "!!!",
]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_engine_matches_python(tmp_path, monkeypatch):
    from check_site_parity import compare

    write_fixtures(tmp_path)
    write_test_config(tmp_path, REPO / "configs" / "config.yaml")
    shutil.copytree(REPO / "app" / "static", tmp_path / "app" / "static")
    main(["--root", str(tmp_path), "prepare"])
    cfg = Config.load(root=tmp_path)
    monkeypatch.setattr(site, "SIZES", [(3000, 1000)])
    df = _load_processed(cfg)
    site.build_site(cfg, df)

    model = load_model(cfg.path("models_dir") / "scamshield_browser.joblib")
    result = compare(model, df["text"].tolist()[::3] + TRICKY, tmp_path / "docs")
    assert result["max_probability_gap"] < 0.002
    assert not result["normalized_differs"]
    assert not result["label_differs"]
    assert not result["reasons_differ"]
    assert 'src="engine.js"' in (tmp_path / "docs" / "index.html").read_text(encoding="utf-8")
