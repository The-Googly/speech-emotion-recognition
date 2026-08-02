"""Frozen Wav2Vec2 embeddings with a transformer encoder head.

Wav2Vec2 stays frozen and acts purely as a feature extractor, producing a
(time, 768) sequence per clip. A small transformer encoder then attends over
that sequence and mean-pools to a class prediction.

Freezing is the point of the comparison: it asks whether representations
learned from large-scale self-supervised speech pretraining transfer to emotion
without any task-specific fine-tuning of the backbone.

Example
-------
    python -m src.train_transformer --data-dir data/train --epochs 20
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchaudio
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

SAMPLE_RATE = 16_000
CLIP_SECONDS = 4
WAV2VEC2_DIM = 768

EMOTIONS = {"FEA": 0, "HAP": 1, "ANG": 2, "SAD": 3, "DIS": 4, "NEU": 5}
IDX_TO_LABEL = {v: k for k, v in EMOTIONS.items()}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Wav2Vec2Embedder:
    """Wraps the frozen backbone and caches embeddings to disk.

    Caching matters: a forward pass through Wav2Vec2 dominates epoch time, and
    since the backbone never updates, the embeddings are identical every epoch.
    Extracting once turns a slow run into a fast one.
    """

    def __init__(self, device: torch.device):
        bundle = torchaudio.pipelines.WAV2VEC2_BASE
        self.model = bundle.get_model().to(device).eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.device = device

    @torch.inference_mode()
    def embed(self, path: str | Path) -> torch.Tensor:
        waveform, sr = torchaudio.load(str(path))
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)

        if waveform.size(0) > 1:  # stereo to mono
            waveform = waveform.mean(dim=0, keepdim=True)

        n_samples = SAMPLE_RATE * CLIP_SECONDS
        if waveform.size(1) > n_samples:
            waveform = waveform[:, :n_samples]
        else:
            waveform = nn.functional.pad(waveform, (0, n_samples - waveform.size(1)))

        features = self.model(waveform.to(self.device))
        if isinstance(features, tuple):
            features = features[0]
        return features.squeeze(0).cpu()  # (time, 768)


class EmbeddingDataset(Dataset):
    """Holds pre-computed Wav2Vec2 embeddings and integer labels."""

    def __init__(self, embeddings: list[torch.Tensor], labels: list[int] | None = None):
        self.embeddings = embeddings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.embeddings)

    def __getitem__(self, idx: int):
        x = self.embeddings[idx].transpose(0, 1)  # (768, time)
        if self.labels is None:
            return x, idx
        return x, torch.tensor(self.labels[idx], dtype=torch.long)


def collate(batch):
    xs, ys = zip(*batch)
    max_len = max(x.shape[1] for x in xs)
    padded = torch.stack(
        [nn.functional.pad(x, (0, max_len - x.shape[1])) for x in xs]
    )
    if torch.is_tensor(ys[0]):
        return padded, torch.stack(ys)
    return padded, ys


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = WAV2VEC2_DIM,
        num_classes: int = 6,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, feature, time) -> (batch, time, feature)
        x = self.input_proj(x.permute(0, 2, 1))
        x = self.encoder(x)
        return self.classifier(x.mean(dim=1))


def load_paths(data_dir: str | Path):
    data_dir = Path(data_dir)
    paths, labels = [], []
    for path in sorted(data_dir.glob("*.wav")):
        code = path.stem.split("_")[1]
        if code in EMOTIONS:
            paths.append(path)
            labels.append(EMOTIONS[code])
    return paths, labels


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        logits = model(x.to(device))
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
        y_true.extend(y.tolist())
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    paths, labels = load_paths(args.data_dir)
    print(f"dataset: {len(paths)} clips")

    print("extracting Wav2Vec2 embeddings (once, backbone is frozen)...")
    embedder = Wav2Vec2Embedder(device)
    embeddings = [embedder.embed(p) for p in paths]

    idx_train, idx_val = train_test_split(
        np.arange(len(paths)), test_size=args.test_size,
        random_state=args.seed, stratify=labels,
    )

    train_loader = DataLoader(
        EmbeddingDataset([embeddings[i] for i in idx_train],
                         [labels[i] for i in idx_train]),
        batch_size=args.batch_size, shuffle=True, collate_fn=collate,
    )
    val_loader = DataLoader(
        EmbeddingDataset([embeddings[i] for i in idx_val],
                         [labels[i] for i in idx_val]),
        batch_size=args.batch_size, collate_fn=collate,
    )

    # Inverse-frequency class weights, computed on the training split only.
    counts = np.bincount([labels[i] for i in idx_train], minlength=len(EMOTIONS))
    weights = torch.tensor(
        counts.sum() / np.maximum(counts, 1), dtype=torch.float32
    ).to(device)

    model = TransformerClassifier(num_classes=len(EMOTIONS)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)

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
            f"epoch {epoch:3d} | loss {row['loss']:.4f} | acc {val['accuracy']:.4f} "
            f"| f1 {val['macro_f1']:.4f} | ARI {val['ari']:.4f}"
        )

        if val["macro_f1"] > best["macro_f1"]:
            best = {k: v for k, v in val.items() if k not in ("y_true", "y_pred")}
            best["epoch"] = epoch
            torch.save(model.state_dict(), out_dir / "best_transformer.pt")

    print("\nbest epoch:", best)
    final = evaluate(model, val_loader, device)
    print("\n" + classification_report(
        final["y_true"], final["y_pred"],
        labels=list(range(len(EMOTIONS))),
        target_names=[IDX_TO_LABEL[i] for i in range(len(EMOTIONS))],
        zero_division=0,
    ))

    with open(out_dir / "transformer_history.json", "w") as fh:
        json.dump({"args": vars(args), "history": history, "best": best}, fh, indent=2)


if __name__ == "__main__":
    main()
