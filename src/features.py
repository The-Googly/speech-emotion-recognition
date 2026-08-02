"""Acoustic feature extraction for speech emotion recognition.

Each clip is turned into a fixed-size (79, 122) float32 array:

    13  MFCCs
    13  first-order deltas
    13  second-order deltas
    40  log-mel filterbank energies
    --
    79  feature channels x 122 time frames

The 122-frame length is the 95th percentile of clip lengths in the training
set (see `frame_length_stats`), so most clips pass through untouched and only
the longest tail gets truncated.
"""

from __future__ import annotations

import os
from pathlib import Path

import librosa
import numpy as np

SAMPLE_RATE = 16_000
N_MFCC = 13
N_MELS = 40
MAX_FRAMES = 122
HOP_LENGTH = 512

# Filenames follow the pattern <speaker>_<EMOTION>.wav, e.g. 1001_ANG.wav
EMOTIONS = {"FEA": 0, "HAP": 1, "ANG": 2, "SAD": 3, "DIS": 4, "NEU": 5}
IDX_TO_LABEL = {
    0: "fear_emotion",
    1: "happy_emotion",
    2: "anger_emotion",
    3: "sad_emotion",
    4: "disgust_emotion",
    5: "neutral_emotion",
}
N_CLASSES = len(EMOTIONS)
N_FEATURES = 3 * N_MFCC + N_MELS  # 79


def extract_features(
    file_path: str | Path,
    sr: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    n_mels: int = N_MELS,
    max_len: int = MAX_FRAMES,
) -> np.ndarray:
    """Return a (n_features, max_len) float32 array for one audio file."""
    y, sr = librosa.load(str(file_path), sr=sr)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    log_mel = librosa.power_to_db(mel)

    features = np.vstack([mfcc, delta, delta2, log_mel])

    if features.shape[1] < max_len:
        pad_width = max_len - features.shape[1]
        features = np.pad(features, ((0, 0), (0, pad_width)), mode="constant")
    else:
        features = features[:, :max_len]

    return features.astype(np.float32)


def label_from_filename(filename: str) -> int:
    """Map `1001_ANG.wav` to its integer class id."""
    code = Path(filename).stem.split("_")[1]
    return EMOTIONS[code]


def build_dataset(data_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Extract features for every .wav in `data_dir`.

    Returns (features, labels) with shapes (N, 79, 122) and (N,).
    Files are sorted so the ordering is deterministic across runs.
    """
    data_dir = Path(data_dir)
    wav_files = sorted(p for p in data_dir.iterdir() if p.suffix == ".wav")
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found in {data_dir}")

    features, labels = [], []
    for path in wav_files:
        features.append(extract_features(path))
        labels.append(label_from_filename(path.name))

    return np.asarray(features), np.asarray(labels)


def frame_length_stats(data_dir: str | Path, hop_length: int = HOP_LENGTH) -> dict:
    """Clip-length statistics used to choose MAX_FRAMES.

    Reports mean, median and 95th percentile of the per-clip frame count.
    """
    data_dir = Path(data_dir)
    lengths = []
    for path in sorted(data_dir.glob("*.wav")):
        y, _ = librosa.load(str(path), sr=SAMPLE_RATE)
        lengths.append(1 + int(len(y) / hop_length))

    lengths = np.asarray(lengths)
    return {
        "n_clips": int(lengths.size),
        "mean": float(lengths.mean()),
        "median": float(np.median(lengths)),
        "p95": float(np.percentile(lengths, 95)),
        "max": int(lengths.max()),
    }


def cache_path(data_dir: str | Path) -> Path:
    """Where extracted features get cached, so re-runs skip librosa."""
    return Path(data_dir).parent / "features_cache.npz"


def load_or_build(data_dir: str | Path, use_cache: bool = True):
    """Build the dataset, reusing a cached .npz when one exists."""
    cache = cache_path(data_dir)
    if use_cache and cache.exists():
        blob = np.load(cache)
        return blob["features"], blob["labels"]

    features, labels = build_dataset(data_dir)
    if use_cache:
        np.savez_compressed(cache, features=features, labels=labels)
    return features, labels
