"""End-to-end test of the CLI on small made-up datasets (see fixtures.py)."""
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from fixtures import write_fixtures, write_test_config
from scamshield.cli import main
from scamshield.config import Config
from scamshield.data.loaders import detect_columns, load_all, map_label
from scamshield.data.prepare import check_no_leak, drop_exact_duplicates, prepare
from scamshield.training import add_extra_rows, load_model

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    write_fixtures(root)
    write_test_config(root, REPO / "configs" / "config.yaml")
    return root


def run(root, *args):
    main(["--root", str(root), *args])


def test_label_mapping():
    assert map_label("Smish") == map_label("SPAM") == map_label("scam") == "SCAM"
    assert map_label("Promotional") == map_label("PROMO") == "PROMO"
    assert map_label("Normal") == map_label("ham") == "HAM"
    assert map_label("???") is None


def test_detect_columns_without_names():
    df = pd.DataFrame({"Message": ["a long message text", "another long message"], "Category": ["scam", "ham"]})
    assert detect_columns(df) == ("Message", "Category")


def test_load_and_unify(project):
    cfg = Config.load(root=project)
    df = load_all(cfg)
    assert set(df["source"]) == {"financial_scams", "bttc", "bangla_smish"}
    fin = df[df["source"] == "financial_scams"]
    # A scam/ham-only source: ham rows carry no 3-class label, scam rows do.
    assert (fin.loc[fin["label"] == "HAM", "label3"] == "").all()
    assert (fin.loc[fin["label"] == "SCAM", "label3"] == "SCAM").all()
    assert set(df.loc[df["source"] == "bttc", "label3"]) == {"HAM", "PROMO", "SCAM"}


def test_duplicates_prefer_known_three_class_label():
    df = pd.DataFrame({"source": ["financial_scams", "bttc", "bttc", "x", "bttc", "bttc"],
                       "text": ["GP offer 5GB", "GP offer 5GB", "win prize", "win prize",
                                "You received Tk 500", "You received Tk 750"],
                       "label": ["HAM", "PROMO", "SCAM", "HAM", "HAM", "HAM"], "is_scam": [0, 0, 1, 0, 0, 0],
                       "label3": ["", "PROMO", "SCAM", "HAM", "HAM", "HAM"]})
    out, stats = drop_exact_duplicates(df)
    assert stats["scam_conflict_texts"] == 1          # "win prize" is scam in one row, ham in another
    # The exact copy keeps its PROMO label; template variants (different amounts) both stay.
    assert out["text"].tolist() == ["GP offer 5GB", "You received Tk 500", "You received Tk 750"]
    assert out["label3"].tolist() == ["PROMO", "HAM", "HAM"]


def test_extra_rows_never_repeat_held_out_messages(project):
    cfg = Config.load(root=project)
    df = pd.DataFrame({"text": ["Your parcel has arrived", "hello"], "split": ["test", "train"]})
    train, n = add_extra_rows(df[df["split"] == "train"], df, cfg)
    assert n == 1 and "Your parcel has arrived" not in train["text"].tolist()


def test_full_pipeline(project):
    run(project, "prepare")
    df = pd.read_csv(project / "data/processed/dataset.csv", keep_default_na=False)
    check_no_leak(df)
    assert set(df["split"]) == {"train", "val", "test"}

    run(project, "eda")
    run(project, "audit")
    run(project, "train")
    run(project, "crosssource")
    run(project, "robustness")
    run(project, "report")

    log = json.loads((project / "reports/run_log.json").read_text(encoding="utf-8"))
    for key in ("prepare", "eda", "signal_audit", "source_probe", "model_selection", "test_evaluation",
                "multi_seed", "cross_source", "robustness", "environment"):
        assert key in log, key
    # The test set is scored by the model chosen on validation, beside the baselines.
    te = log["test_evaluation"]
    assert te["model"]["stage1"] == log["model_selection"]["best"]["scam"]["model"]
    assert "majority" in te["baselines"]
    assert te["scam_vs_rest"]["majority_rate"] >= 0.5
    assert te["model"]["adversarial_training"] is True and te["under_attack"]
    assert te["model"]["extra_train_rows"] == 2
    report = (project / "reports/REPORT.md").read_text(encoding="utf-8")
    assert "Test set (scored once)" in report
    for fig in ("eda_labels_by_source.png", "result_confusion_matrix.png", "result_robustness.png"):
        assert (project / "reports/figures" / fig).exists(), fig

    model = load_model(project / "models/scamshield.joblib")
    res = model.explain("Apnar bKash account bondho hoye jabe, ekhoni PIN pathan 01712345678")
    assert res["label"] in {"SCAM", "PROMO", "HAM"}
    assert abs(sum(res["probabilities"].values()) - 1) < 1e-3
    assert res["reasons"] and len(res["word_effects"]) == 10
    assert model.bands.low < model.bands.high
