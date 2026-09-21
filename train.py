"""Train one strategy on the train split, score val each epoch, save weights and metrics."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import SEED, get_loaders
from models import STRATEGIES, build_model, count_params

EPOCHS = 5
LR = 2e-4
PROBE_LR = 1e-2  # head alone needs a bigger step to converge in 5 epochs
RESULTS_DIR = Path("results")
WEIGHTS_DIR = Path("weights")
METRICS_CSV = RESULTS_DIR / "metrics.csv"


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and torch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def peak_memory_mb() -> float:
    """Return this process's peak memory in MB via psutil (peak_wset on Windows)."""
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 2**20  # rss fallback is current, not peak


def lr_for(strategy: str) -> float:
    """Return PROBE_LR for the probe, LR for full and lora."""
    return PROBE_LR if strategy == "probe" else LR


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer, loss_fn) -> float:
    """Run one training epoch and return mean loss."""
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(pixel_values=x).logits, y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


@torch.no_grad()
def accuracy(model: nn.Module, loader: DataLoader) -> float:
    """Return top-1 accuracy of model on loader."""
    model.eval()
    correct = total = 0
    for x, y in loader:
        correct += (model(pixel_values=x).logits.argmax(1) == y).sum().item()
        total += len(y)
    return correct / total


def save_weights(model: nn.Module, strategy: str) -> None:
    """Save weights/<strategy>.pt; for LoRA also the adapter alone in weights/lora_adapter/."""
    WEIGHTS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_DIR / f"{strategy}.pt")
    if strategy == "lora":
        model.save_pretrained(WEIGHTS_DIR / "lora_adapter")


def save_history(strategy: str, history: dict) -> None:
    """Write per-epoch train loss and val accuracy to results/history_<strategy>.json."""
    (RESULTS_DIR / f"history_{strategy}.json").write_text(json.dumps(history, indent=2))


def append_metrics(row: dict) -> None:
    """Append one row to results/metrics.csv, writing the header if the file is new."""
    pd.DataFrame([row]).to_csv(METRICS_CSV, mode="a", header=not METRICS_CSV.exists(), index=False)


def train(strategy: str) -> dict:
    """Train one strategy for EPOCHS, scoring val after each epoch; return its metrics row."""
    set_seed()  # before build_model so the new head starts identical across strategies
    model = build_model(strategy)
    trainable, total = count_params(model)
    train_loader, val_loader = get_loaders("train"), get_loaders("val")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=lr_for(strategy))
    loss_fn = nn.CrossEntropyLoss()

    history = {"epoch": [], "train_loss": [], "val_acc": []}
    train_seconds = 0.0
    for epoch in range(1, EPOCHS + 1):
        start = time.perf_counter()
        loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        train_seconds += time.perf_counter() - start  # val scoring is not timed
        val_acc = accuracy(model, val_loader)
        for k, v in zip(history, (epoch, loss, val_acc)):
            history[k].append(v)
        print(f"[{strategy}] epoch {epoch}/{EPOCHS}  loss {loss:.4f}  "
              f"val_acc {val_acc:.4f}  train {train_seconds:.0f}s", flush=True)

    RESULTS_DIR.mkdir(exist_ok=True)
    save_weights(model, strategy)
    save_history(strategy, history)
    row = {"strategy": strategy, "trainable_params": trainable, "total_params": total,
           "best_val_acc": round(max(history["val_acc"]), 4),
           "final_val_acc": round(history["val_acc"][-1], 4),
           "train_seconds": round(train_seconds, 1), "peak_mem_mb": round(peak_memory_mb(), 1)}
    append_metrics(row)
    return row


def main() -> None:
    """CLI entry: python train.py --strategy {probe,full,lora}."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", required=True, choices=STRATEGIES)
    print(train(parser.parse_args().strategy), flush=True)


if __name__ == "__main__":
    main()
