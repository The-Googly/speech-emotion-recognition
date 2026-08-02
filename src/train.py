"""Train the CNN + attention pooling classifier.

Example
-------
    python -m src.train --data-dir data/train --epochs 30 --seed 0

Metrics
-------
Accuracy and macro-F1 are the natural metrics for a supervised classifier.
Adjusted Rand Index is also reported because the wider project compares this
model against unsupervised baselines (K-Means, DBSCAN), and ARI is the one
metric that is defined for both. ARI ignores label identity and scores only
whether the same clips end up grouped together, which makes a supervised
prediction and a cluster assignment directly comparable.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch import nn, optim
from torch.utils.data import DataLoader

from .dataset import AudioDataset, standardise
from .features import IDX_TO_LABEL, N_CLASSES, load_or_build
from .model import AudioCNNWithAttention, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stratified_split(labels: np.ndarray, val_frac: float, seed: int):
    """Index split that preserves class balance across train and validation."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        n_val = max(1, int(round(val_frac * len(idx))))
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    return np.array(sorted(train_idx)), np.array(sorted(val_idx))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        logits = model(x.to(device))
        y_pred.extend(logits.argmax(dim=1).cpu().numpy())
        y_true.extend(y.numpy())

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="directory of .wav files")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results", help="where to write metrics")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    features, labels = load_or_build(args.data_dir, use_cache=not args.no_cache)
    print(f"dataset: {features.shape[0]} clips, features {features.shape[1:]}")

    train_idx, val_idx = stratified_split(labels, args.val_frac, args.seed)
    x_train, x_val, _ = standardise(features[train_idx], features[val_idx])

    train_loader = DataLoader(
        AudioDataset(x_train, labels[train_idx]),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        AudioDataset(x_val, labels[val_idx]),
        batch_size=args.batch_size,
        shuffle=False,
    )
    print(f"split: {len(train_idx)} train / {len(val_idx)} val")

    model = AudioCNNWithAttention(num_classes=N_CLASSES).to(device)
    print(f"trainable parameters: {count_parameters(model):,}")

    optimiser = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    history, best = [], {"macro_f1": -1.0}
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimiser.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimiser.step()
            running += loss.item()

        val = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "loss": running / len(train_loader),
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
            "val_ari": val["ari"],
        }
        history.append(row)
        print(
            f"epoch {epoch:3d} | loss {row['loss']:.4f} | "
            f"acc {row['val_accuracy']:.4f} | f1 {row['val_macro_f1']:.4f} | "
            f"ARI {row['val_ari']:.4f}"
        )

        if val["macro_f1"] > best["macro_f1"]:
            best = {k: v for k, v in val.items() if k not in ("y_true", "y_pred")}
            best["epoch"] = epoch
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            np.save(out_dir / "confusion_matrix.npy",
                    confusion_matrix(val["y_true"], val["y_pred"]))

    print("\nbest epoch:", best)
    final = evaluate(model, val_loader, device)
    print("\n" + classification_report(
        final["y_true"], final["y_pred"],
        labels=list(range(N_CLASSES)),
        target_names=[IDX_TO_LABEL[i] for i in range(N_CLASSES)],
        zero_division=0,
    ))

    with open(out_dir / "history.json", "w") as fh:
        json.dump({"args": vars(args), "history": history, "best": best}, fh, indent=2)
    print(f"wrote {out_dir/'history.json'} and {out_dir/'best_model.pt'}")


if __name__ == "__main__":
    main()
