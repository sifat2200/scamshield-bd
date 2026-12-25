"""Fine-tune a multilingual transformer on the same splits (optional, needs a GPU for speed).

    pip install -r requirements-transformer.txt
    python scripts/train_transformer.py --model xlm-roberta-base --task scam
    python scripts/train_transformer.py --model csebuetnlp/banglabert --task scam

Uses data/processed/dataset.csv from `python -m scamshield prepare`, so the
train / validation / test rows are exactly those of the linear models. The
best epoch is chosen on validation macro-F1 and restored before the single
test evaluation. Results go to reports/transformer_<model>_<task>.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scamshield.evaluation.metrics import binary_metrics  # noqa: E402
from scamshield.text.normalize import deobfuscate  # noqa: E402


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_task(task: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data/processed/dataset.csv", keep_default_na=False, dtype={"label3": str})
    if task == "scam":
        df["y"] = df["is_scam"].astype(int)
    else:
        df = df[df["label3"].isin(["PROMO", "HAM"])].copy()
        df["y"] = (df["label3"] == "PROMO").astype(int)
    # Light cleaning only: the tokenizer should still see links and numbers.
    df["x"] = df["text"].map(deobfuscate)
    return df


def predict(model, tok, texts, device, max_len, bs=64) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
            out.append(torch.softmax(model(**enc).logits, -1)[:, 1].float().cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--task", choices=["scam", "promo"], default="scam")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_task(args.task)
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    print(f"device={device} train={len(tr)} val={len(va)} test={len(te)}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)

    # Class weights against imbalance, computed on the training part only.
    counts = np.bincount(tr["y"], minlength=2)
    weights = torch.tensor(len(tr) / (2 * np.maximum(counts, 1)), dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    pairs = list(zip(tr["x"].tolist(), tr["y"].tolist()))
    loader = DataLoader(pairs, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda b: ([t for t, _ in b], torch.tensor([y for _, y in b])))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for texts, y in loader:
            enc = tok(texts, truncation=True, max_length=args.max_len, padding=True, return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = loss_fn(model(**enc).logits, y.to(device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        m = binary_metrics(va["y"], predict(model, tok, va["x"].tolist(), device, args.max_len))
        history.append({"epoch": epoch, "train_loss": round(total / len(loader), 4),
                        "val_macro_f1": m["macro_f1"], "seconds": round(time.time() - t0)})
        print(history[-1])
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)  # the best validation epoch, not the last one
    test = binary_metrics(te["y"], predict(model, tok, te["x"].tolist(), device, args.max_len))
    out = {"model": args.model, "task": args.task, "args": vars(args), "history": history,
           "best_val_macro_f1": best_f1, "test": test}
    path = ROOT / "reports" / f"transformer_{args.model.replace('/', '_')}_{args.task}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("test:", test)
    print("saved", path)


if __name__ == "__main__":
    main()
