"""Run a trained checkpoint over a directory of .wav files.

Example
-------
    python -m src.predict --data-dir data/test \
        --checkpoint results/best_model.pt --out predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from .features import IDX_TO_LABEL, N_CLASSES, extract_features
from .model import AudioCNNWithAttention


@torch.no_grad()
def predict_dir(data_dir: str | Path, checkpoint: str | Path, batch_size: int = 32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AudioCNNWithAttention(num_classes=N_CLASSES).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    wav_files = sorted(Path(data_dir).glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found in {data_dir}")

    rows = []
    for start in range(0, len(wav_files), batch_size):
        chunk = wav_files[start : start + batch_size]
        batch = torch.stack(
            [torch.from_numpy(extract_features(p)).unsqueeze(0) for p in chunk]
        ).to(device)

        preds = model(batch).argmax(dim=1).cpu().numpy()
        rows.extend(
            (p.name, IDX_TO_LABEL[int(k)]) for p, k in zip(chunk, preds)
        )

    return pd.DataFrame(rows, columns=["ID", "TARGET"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", default="results/best_model.pt")
    parser.add_argument("--out", default="predictions.csv")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    df = predict_dir(args.data_dir, args.checkpoint, args.batch_size)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} predictions to {args.out}")


if __name__ == "__main__":
    main()
