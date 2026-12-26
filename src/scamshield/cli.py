"""Command line interface: python -m scamshield <command>."""
from __future__ import annotations

import argparse
import json
import logging
import sys

import pandas as pd

from .config import Config, RunLog

log = logging.getLogger("scamshield")


def _load_processed(cfg: Config) -> pd.DataFrame:
    if not cfg.processed_csv.exists():
        sys.exit("No processed data. Run: python -m scamshield prepare")
    return pd.read_csv(cfg.processed_csv, dtype={"label3": str}, keep_default_na=False,
                       converters={"group": int, "is_scam": int})


def _best(cfg: Config) -> dict:
    data = RunLog(cfg.path("reports_dir") / "run_log.json").data
    if "model_selection" not in data:
        sys.exit("No selected model. Run: python -m scamshield train")
    return data["model_selection"]["best"]


def cmd_inspect(cfg, args):
    from .data.loaders import inspect_sources
    print(json.dumps(inspect_sources(cfg), indent=2, ensure_ascii=False))


def cmd_prepare(cfg, args):
    from .data.loaders import load_all
    from .data.prepare import prepare
    raw = load_all(cfg)
    df, audit = prepare(raw, cfg)
    cols = ["uid", "source", "text", "raw_label", "label", "is_scam", "label3", "channel", "annotation",
            "script", "n_chars", "group", "split", "norm"]
    df[cols].to_csv(cfg.processed_csv, index=False, encoding="utf-8")
    RunLog(cfg.path("reports_dir") / "run_log.json").update("prepare", audit)
    print(json.dumps({k: audit[k] for k in ("duplicates", "near_dup_groups", "label_counts")}, indent=2))
    print(f"Saved {len(df)} rows to {cfg.processed_csv}")


def cmd_eda(cfg, args):
    from .eda import run_eda
    res = run_eda(cfg, _load_processed(cfg))
    RunLog(cfg.path("reports_dir") / "run_log.json").update("eda", res)
    print("Figures:", ", ".join(res["figures"]))


def cmd_audit(cfg, args):
    from .experiments import run_experiments
    data = run_experiments(cfg, _load_processed(cfg), {}, ["audit"])
    print(json.dumps({k: data[k] for k in ("signal_audit", "source_probe")}, indent=2))


def cmd_train(cfg, args):
    from .training import run_training
    data = run_training(cfg, _load_processed(cfg), run_seeds=not args.no_seeds)
    te = data["test_evaluation"]
    print("Selected:", json.dumps(data["model_selection"]["best"]))
    print("Test scam-vs-rest:", json.dumps(te["scam_vs_rest"]))
    if "three_class" in te:
        print("Test 3-class macro-F1:", te["three_class"]["macro_f1"],
              "| flat baseline:", te["three_class_flat_baseline"]["macro_f1"])


def cmd_crosssource(cfg, args):
    from .experiments import run_experiments
    data = run_experiments(cfg, _load_processed(cfg), _best(cfg), ["crosssource"])
    print(json.dumps(data["cross_source"], indent=2))


def cmd_robustness(cfg, args):
    from .experiments import run_experiments
    data = run_experiments(cfg, _load_processed(cfg), _best(cfg), ["robustness"])
    print(pd.DataFrame(data["robustness"]["table"]).pivot(index="attack", columns="recipe", values="macro_f1"))


def cmd_report(cfg, args):
    from .report import write_report
    data = RunLog(cfg.path("reports_dir") / "run_log.json").data
    write_report(cfg, data, _load_processed(cfg))
    print("Wrote", cfg.path("reports_dir") / "REPORT.md")


def cmd_all(cfg, args):
    for f in (cmd_prepare, cmd_eda, cmd_audit, cmd_train, cmd_crosssource, cmd_robustness, cmd_report):
        log.info("=== %s ===", f.__name__.replace("cmd_", ""))
        f(cfg, args)


def cmd_predict(cfg, args):
    from .training import load_model
    model = load_model(cfg.path("models_dir") / "scamshield.joblib")
    res = model.explain(args.text)
    res["word_effects"] = sorted(res["word_effects"], key=lambda w: -w["effect"])[:8]
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_site(cfg, args):
    from .site import build_site
    record = build_site(cfg, _load_processed(cfg))
    te = record["test_evaluation"]["scam_vs_rest"]
    print("Browser model:", json.dumps(record["model"]))
    print("Test scam-vs-rest:", json.dumps(te))
    print(f"Wrote {cfg.root / 'docs'} (model.json {record['model_json_bytes'] / 1e6:.1f} MB)")


def cmd_serve(cfg, args):
    import uvicorn
    uvicorn.run("app.api:app", host=args.host, port=args.port, reload=False)


def main(argv=None):
    p = argparse.ArgumentParser(prog="scamshield", description="ScamShield BD pipeline. Developed by MD Shefatullah Bin Sadik.")
    p.add_argument("--config", default=None, help="Path to a config.yaml")
    p.add_argument("--root", default=None, help="Project root (default: found from the current folder)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, f, hlp in [
        ("inspect", cmd_inspect, "Show what the loader finds in each raw file"),
        ("prepare", cmd_prepare, "Load, unify labels, deduplicate, group and split"),
        ("eda", cmd_eda, "Exploratory figures"),
        ("audit", cmd_audit, "Signal audit gate and dataset-shortcut probe"),
        ("train", cmd_train, "Model selection on validation, test evaluation, seed study"),
        ("crosssource", cmd_crosssource, "Train on one source, test on the others"),
        ("robustness", cmd_robustness, "Evasion attack benchmark"),
        ("report", cmd_report, "Write reports/REPORT.md and result figures"),
        ("all", cmd_all, "Run every step in order"),
        ("predict", cmd_predict, "Classify one message and explain why"),
        ("serve", cmd_serve, "Start the web app"),
        ("site", cmd_site, "Build the static website in docs/"),
    ]:
        sp = sub.add_parser(name, help=hlp)
        sp.set_defaults(func=f)
        if name in ("train", "all"):
            sp.add_argument("--no-seeds", action="store_true", help="Skip the multi-seed study")
        if name == "predict":
            sp.add_argument("text")
        if name == "serve":
            sp.add_argument("--host", default="127.0.0.1")
            sp.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if sys.platform == "win32":
        # Bangla output in the Windows console.
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    cfg = Config.load(args.config, args.root)
    args.func(cfg, args)


if __name__ == "__main__":
    main()
