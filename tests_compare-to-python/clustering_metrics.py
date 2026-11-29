"""scikit-learn references for ds's clustering metrics on edge cases.

- adjusted_rand_score (ds: ml.metrics.adjustedRandIndex) on degenerate
  partitions, which sklearn scores 1 when the two agree on every pair (one
  cluster each, all singletons each, fewer than two rows), on string labels,
  and on 20000 rows, where the pair counts' products pass 2^53.
- silhouette_samples and silhouette_score (ds: ml.silhouette.silhouetteSamples
  and ml.kmeans.silhouetteScore) with a cluster of one row (its silhouette is
  0, as Rousseeuw's definition) and with rows at distance zero.

Writes tests/fixtures/clustering-metrics-sklearn.json, or the path given as
the first argument.
"""
import json
import os
import sys

import numpy as np
import sklearn
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "tests", "fixtures", "clustering-metrics-sklearn.json")
rng = np.random.default_rng(20261129)

ari_pairs = [
    ("empty", [], []),
    ("one row", [0], [5]),
    ("two rows, together in both", [0, 0], [1, 1]),
    ("two rows, apart in both", [0, 1], [1, 0]),
    ("two rows, together in one", [0, 0], [0, 1]),
    ("one cluster each", [0] * 8, [3] * 8),
    ("all singletons each", list(range(8)), list(range(8))[::-1]),
    ("one cluster against singletons", [0] * 8, list(range(8))),
    ("singletons against one cluster", list(range(8)), [0] * 8),
    ("a relabelled copy", [0, 0, 1, 1, 2, 2, 2], [5, 5, 3, 3, 9, 9, 9]),
    ("string labels", ["a", "a", "b", "b", "c", "c"], ["x", "x", "x", "y", "y", "y"]),
    ("noise as a cluster", [-1, 0, 0, 1, 1, -1, 2], [0, 0, 0, 1, 1, 1, 2]),
    ("20000 rows, 7 and 5 clusters",
     rng.integers(0, 7, 20000).tolist(), rng.integers(0, 5, 20000).tolist()),
    ("20000 rows, close partitions", *(lambda a: (a.tolist(), np.where(rng.random(20000) < 0.1, rng.integers(0, 4, 20000), a).tolist()))(rng.integers(0, 4, 20000))),
]
ari = [{"name": name, "a": a, "b": b, "ari": float(adjusted_rand_score(a, b))} for name, a, b in ari_pairs]

X = rng.normal(size=(9, 2)).round(3)
X[8] = X[7]  # two rows at distance zero
sil_cases = [
    ("a cluster of one row", X, [0, 0, 0, 1, 1, 1, 2, 1, 0]),
    ("two clusters of one row", X, [0, 0, 0, 1, 1, 1, 2, 3, 0]),
    ("rows at distance zero in one cluster", X, [0, 0, 0, 1, 1, 1, 1, 2, 2]),
    ("string labels", X, ["b", "b", "a", "a", "c", "c", "a", "b", "c"]),
]
silhouette = [
    {
        "name": name,
        "X": x.tolist(),
        "labels": labels,
        "samples": silhouette_samples(x, labels).tolist(),
        "score": float(silhouette_score(x, labels)),
    }
    for name, x, labels in sil_cases
]

fixture = {
    "meta": {
        "generator": "tests_compare-to-python/clustering_metrics.py",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
    },
    "ari": ari,
    "silhouette": silhouette,
}
json.dumps(fixture, allow_nan=False)
with open(OUT, "w") as f:
    json.dump(fixture, f, separators=(",", ":"))
    f.write("\n")
