"""Train the symbol classifier of the CNN baseline.

    python -m src.baseline.train_classifier \\
        --symbols-dir data/raw/mathwriting/mathwriting-2024/symbols \\
        --out checkpoints/cnn_baseline.pth

Data: the MathWriting ``symbols`` split only (6,423 single symbols, 229 labels).
A seeded 90/10 split, stratified by label, picks the checkpoint; the phone-photo
test set is never used. Each epoch draws every symbol again with a new random size,
pen width, slant and stretch. A few minutes on a laptop CPU; faster on CUDA/MPS.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.baseline.classifier import SymbolCNN, SymbolDataset, save_classifier
from src.baseline.symbols import load_symbols, reference_height, split_symbols

DEFAULTS = {"epochs": 40, "batch_size": 128, "lr": 2e-3, "weight_decay": 1e-4, "width": 32,
            "val_frac": 0.1, "seed": 0, "label_smoothing": 0.05}


def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(-1).cpu()
            correct += int((pred == y).sum())
            total += len(y)
    return correct / max(total, 1)


def train(symbols_dir, out, device: Optional[str] = None, workers: int = 0, log=print, **overrides) -> dict:
    cfg = {**DEFAULTS, **overrides}
    torch.manual_seed(cfg["seed"])
    if device is None:
        from src.app.infer import pick_device
        device = pick_device()
    device = torch.device(device)

    symbols = load_symbols(symbols_dir)
    train_syms, val_syms = split_symbols(symbols, cfg["val_frac"], cfg["seed"])
    classes = sorted({s.label for s in symbols})
    ref_h = reference_height(train_syms)
    cfg.update(ref_height=ref_h, n_train=len(train_syms), n_val=len(val_syms), n_classes=len(classes),
               symbols_dir=str(symbols_dir))
    log(f"{len(train_syms)} train / {len(val_syms)} val symbols, {len(classes)} classes, device {device.type}")

    train_ds = SymbolDataset(train_syms, classes, ref_h, augment=True, seed=cfg["seed"])
    val_ds = SymbolDataset(val_syms, classes, ref_h, augment=False)
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=workers)
    val_dl = DataLoader(val_ds, batch_size=256, num_workers=workers)

    model = SymbolCNN(len(classes), width=cfg["width"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["epochs"] * len(train_dl))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    best, history = -1.0, []
    for epoch in range(cfg["epochs"]):
        t0 = time.time()
        train_ds.epoch = epoch
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(y)
        acc = evaluate(model, val_dl, device)
        history.append({"epoch": epoch + 1, "train_loss": total / len(train_ds), "val_acc": acc})
        log(f"epoch {epoch + 1:3d}  loss {total / len(train_ds):.4f}  val acc {acc:.4f}  ({time.time() - t0:.0f}s)")
        if acc > best:
            best = acc
            save_classifier(out, model, classes, cfg, {"val_acc": acc, "epoch": epoch + 1})
    return {"best_val_acc": best, "history": history, "config": cfg}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols-dir", required=True)
    ap.add_argument("--out", default="checkpoints/cnn_baseline.pth")
    ap.add_argument("--device", help="cpu, cuda or mps (default: best available)")
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args(argv)
    res = train(args.symbols_dir, args.out, args.device, args.workers, epochs=args.epochs)
    print(json.dumps({"best_val_acc": res["best_val_acc"]}))
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
