"""Unsupervised baselines: PCA, then K-Means and scratch DBSCAN.

The question this answers is how much of the emotion structure is recoverable
without labels at all. It sets the floor that the supervised models have to
beat, and the answer turns out to be: very little.

Example
-------
    python -m src.cluster_baseline --data-dir data/train --seed 42

Leakage
-------
Scaler, PCA and K-Means are all fitted on the training split alone and then
applied to the held-out split. The original notebook re-fitted each of them on
the test data separately, which makes the two sets of components incomparable —
test "clusters" then live in a different basis from the training clusters, and
the resulting scores describe two unrelated models rather than one evaluated
twice.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .dbscan import DBSCAN
from .features_summary import build_summary_dataset


def variance_curve(pca: PCA) -> dict:
    """Components needed to retain 90/95/99% of variance."""
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    return {
        f"n_components_{int(t*100)}pct": int(np.searchsorted(cumulative, t) + 1)
        for t in (0.90, 0.95, 0.99)
    }


def score_clustering(true_labels, predicted, name: str, features=None) -> dict:
    """ARI plus cluster-count diagnostics.

    ARI alone hides the common DBSCAN failure where nearly everything lands in
    one cluster: that scores near zero, which is indistinguishable from a
    genuinely poor partition unless the cluster sizes are reported too.
    """
    predicted = np.asarray(predicted)
    unique, counts = np.unique(predicted, return_counts=True)
    n_noise = int(counts[unique == -1].sum()) if -1 in unique else 0
    n_clusters = int((unique != -1).sum())

    result = {
        "method": name,
        "ari": float(adjusted_rand_score(true_labels, predicted)),
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "largest_cluster_frac": float(counts.max() / counts.sum()),
    }

    if features is not None and n_clusters > 1:
        mask = predicted != -1
        if mask.sum() > n_clusters:
            result["silhouette"] = float(
                silhouette_score(np.asarray(features)[mask], predicted[mask])
            )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--n-components", type=int, default=50)
    parser.add_argument("--n-clusters", type=int, default=6)
    parser.add_argument("--eps", type=float, default=5.0)
    parser.add_argument("--min-samples", type=int, default=50)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    features, labels, _ = build_summary_dataset(args.data_dir)
    print(f"dataset: {features.shape[0]} clips, {features.shape[1]} summary features")

    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=args.test_size,
        random_state=args.seed, stratify=labels,
    )

    # Fit the whole transform chain on train only.
    scaler = StandardScaler().fit(x_train)
    x_train_s, x_test_s = scaler.transform(x_train), scaler.transform(x_test)

    pca_full = PCA().fit(x_train_s)
    print("variance retention:", variance_curve(pca_full))

    pca = PCA(n_components=args.n_components, random_state=args.seed).fit(x_train_s)
    z_train, z_test = pca.transform(x_train_s), pca.transform(x_test_s)
    print(
        f"PCA: {args.n_components} components retain "
        f"{pca.explained_variance_ratio_.sum():.1%} of variance"
    )

    kmeans = KMeans(n_clusters=args.n_clusters, random_state=args.seed, n_init=10)
    kmeans.fit(z_train)

    dbscan = DBSCAN(eps=args.eps, min_samples=args.min_samples)
    db_train = dbscan.fit_predict(z_train)
    db_test = dbscan.fit_predict(z_test)

    rows = [
        score_clustering(y_train, kmeans.labels_, "kmeans (train)", z_train),
        score_clustering(y_test, kmeans.predict(z_test), "kmeans (test)", z_test),
        score_clustering(y_train, db_train, "dbscan (train)", z_train),
        score_clustering(y_test, db_test, "dbscan (test)", z_test),
    ]

    print(f"\n{'method':<18}{'ARI':>9}{'clusters':>10}{'noise':>8}{'largest':>10}")
    for r in rows:
        print(
            f"{r['method']:<18}{r['ari']:>9.4f}{r['n_clusters']:>10}"
            f"{r['n_noise']:>8}{r['largest_cluster_frac']:>10.1%}"
        )

    with open(out_dir / "clustering_results.json", "w") as fh:
        json.dump({"args": vars(args), "results": rows}, fh, indent=2)
    print(f"\nwrote {out_dir/'clustering_results.json'}")


if __name__ == "__main__":
    main()
