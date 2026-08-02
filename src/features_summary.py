"""Clip-level summary features for the clustering baselines.

Where `features.py` produces a frame-level (79, 122) array for the CNN, this
module collapses each clip to a single fixed-length vector, which is what the
clustering and classical-ML baselines consume.

    13  MFCC means
    13  MFCC variances
    13  first-order delta means
    13  second-order delta means
     4  pitch mean/variance, RMS energy mean/variance
    12  chroma means
    12  chroma variances
    --
    80  dimensions per clip

Variances matter as much as means here: two emotions can share an average pitch
while differing sharply in how much the pitch moves.
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

N_MFCC = 13
N_SUMMARY_FEATURES = 80

EMOTION_CODES = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")


def summary_features(audio_path: str | Path, sr: int | None = None) -> np.ndarray:
    """Collapse one clip to an 80-dimensional summary vector."""
    y, sr = librosa.load(str(audio_path), sr=sr)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    pitch, _ = librosa.piptrack(y=y, sr=sr)
    voiced = pitch[pitch > 0]
    pitch_mean = float(voiced.mean()) if voiced.size else 0.0
    pitch_var = float(voiced.var()) if voiced.size else 0.0

    rms = librosa.feature.rms(y=y)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)

    return np.concatenate(
        [
            mfcc.mean(axis=1),
            mfcc.var(axis=1),
            mfcc_delta.mean(axis=1),
            mfcc_delta2.mean(axis=1),
            [pitch_mean, pitch_var, float(rms.mean()), float(rms.var())],
            chroma.mean(axis=1),
            chroma.var(axis=1),
        ]
    ).astype(np.float64)


def build_summary_dataset(data_dir: str | Path, n_jobs: int = -1):
    """Extract summary vectors for every .wav in `data_dir`.

    Returns (features, labels, filenames). Files are sorted so the ordering is
    reproducible; the original notebook relied on `os.listdir` order, which is
    arbitrary and made runs impossible to compare.
    """
    from joblib import Parallel, delayed

    data_dir = Path(data_dir)
    wav_files = sorted(data_dir.glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found in {data_dir}")

    features = Parallel(n_jobs=n_jobs)(
        delayed(summary_features)(path) for path in wav_files
    )
    labels = [path.stem.split("_")[1] for path in wav_files]

    return (
        np.vstack(features),
        np.asarray(labels),
        np.asarray([p.name for p in wav_files]),
    )
