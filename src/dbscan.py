"""DBSCAN implemented from scratch.

Written without scikit-learn to work through the algorithm directly: region
queries, core-point tests, and cluster expansion by breadth-first search.

Two corrections relative to the original notebook version:

1. The queue is only extended with unvisited points. The original pushed every
   neighbour of every core point, so points were re-queried repeatedly and the
   run cost grew far beyond what the algorithm requires.
2. Border points keep the first cluster that claims them, and noise (-1) is
   only reassigned when a genuine core point reaches it — matching the standard
   formulation.
"""

from __future__ import annotations

from collections import deque

import numpy as np

NOISE = -1
UNCLASSIFIED = -2


class DBSCAN:
    """Density-based clustering.

    Parameters
    ----------
    eps : radius of the neighbourhood around each point.
    min_samples : neighbours required (inclusive of the point) for core status.
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 5):
        self.eps = eps
        self.min_samples = min_samples
        self.labels_: np.ndarray | None = None

    def _region_query(self, X: np.ndarray, idx: int) -> np.ndarray:
        distances = np.linalg.norm(X - X[idx], axis=1)
        return np.flatnonzero(distances <= self.eps)

    def fit(self, X) -> "DBSCAN":
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        labels = np.full(n, UNCLASSIFIED)
        cluster_id = 0

        for point in range(n):
            if labels[point] != UNCLASSIFIED:
                continue

            neighbours = self._region_query(X, point)
            if neighbours.size < self.min_samples:
                labels[point] = NOISE
                continue

            labels[point] = cluster_id
            queue = deque(int(i) for i in neighbours if i != point)

            while queue:
                current = queue.popleft()

                # A point previously written off as noise is a border point of
                # this cluster, so it joins — but it does not expand the cluster.
                if labels[current] == NOISE:
                    labels[current] = cluster_id
                    continue
                if labels[current] != UNCLASSIFIED:
                    continue

                labels[current] = cluster_id
                current_neighbours = self._region_query(X, current)
                if current_neighbours.size >= self.min_samples:
                    queue.extend(
                        int(i)
                        for i in current_neighbours
                        if labels[i] == UNCLASSIFIED or labels[i] == NOISE
                    )

            cluster_id += 1

        self.labels_ = labels
        return self

    def fit_predict(self, X) -> np.ndarray:
        return self.fit(X).labels_


def k_distance_curve(X, k: int = 5) -> np.ndarray:
    """Sorted distance to the k-th nearest neighbour.

    Plotting this and looking for the elbow is the usual way to pick `eps`:
    the knee marks where points stop being densely packed.
    """
    from sklearn.neighbors import NearestNeighbors

    nbrs = NearestNeighbors(n_neighbors=k).fit(X)
    distances, _ = nbrs.kneighbors(X)
    return np.sort(distances[:, -1])
