"""scikit-learn references for ds's HDBSCAN.

Each case is a float64 dataset and a set of HDBSCAN options. For each case
sklearn.cluster.HDBSCAN (algorithm='auto', which for these metrics is Prim's
algorithm on the data matrix) gives the labels and membership probabilities;
the fixture also keeps the core distances, the single-linkage tree and the
condensed tree sklearn builds on the way, so a mismatch can be traced to the
step where it starts.

Writes tests/fixtures/hdbscan-sklearn.json, or the path given as the first
argument.
"""
import json
import os
import sys

import numpy as np
import scipy
import sklearn
from sklearn.cluster import HDBSCAN
from sklearn.cluster._hdbscan._tree import _condense_tree
from sklearn.neighbors import NearestNeighbors

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "tests", "fixtures", "hdbscan-sklearn.json")
rng = np.random.default_rng(20261128)


def blob(center, scale, n):
    return np.asarray(center, dtype=np.float64) + scale * rng.standard_normal((n, len(center)))


datasets = {}
datasets["blobs"] = np.vstack([blob([0, 0], 0.4, 20), blob([6, 0], 0.4, 20), blob([3, 5], 0.4, 20)])
datasets["density"] = np.vstack([blob([0, 0], 0.15, 30), blob([4, 0], 0.6, 30), blob([0, 7], 1.4, 30)])
datasets["noise"] = np.vstack([
    blob([0, 0], 0.3, 25), blob([4, 4], 0.3, 25), rng.uniform(-3, 7, (20, 2)),
])
# Two close sub-blobs inside one group, and a far group: 'eom' keeps the group
# whole, 'leaf' splits it.
datasets["nested"] = np.vstack([
    blob([0, 0], 0.25, 15), blob([1.4, 0], 0.25, 15), blob([10, 10], 0.6, 40),
])
datasets["single"] = np.vstack([blob([0, 0, 0], 1.0, 40), rng.uniform(-6, 6, (8, 3))])
# Integer grid with exact duplicates: tied distances, tied core distances,
# zero mutual reachability (infinite lambda).
grid = np.array([[i, j] for i in range(4) for j in range(4)], dtype=np.float64)
far = grid + np.array([20.0, 0.0])
datasets["ties"] = np.vstack([grid, grid[:5], far, far[[0, 0, 3]], [[10.0, 10.0], [10.0, 10.0]]])

cases = [
    ("blobs", {}),
    ("blobs", {"minClusterSize": 8, "minSamples": 3}),
    ("density", {"minClusterSize": 8, "minSamples": 4}),
    ("density", {"minClusterSize": 5, "alpha": 1.7}),
    ("noise", {"minClusterSize": 6}),
    ("noise", {"minClusterSize": 6, "metric": "manhattan"}),
    ("noise", {"minClusterSize": 6, "metric": "chebyshev", "minSamples": 9}),
    ("nested", {"minClusterSize": 10}),
    ("nested", {"minClusterSize": 10, "clusterSelectionMethod": "leaf"}),
    ("nested", {"minClusterSize": 10, "clusterSelectionEpsilon": 2.0}),
    ("nested", {"minClusterSize": 10, "clusterSelectionMethod": "leaf", "clusterSelectionEpsilon": 2.0}),
    ("nested", {"minClusterSize": 10, "maxClusterSize": 30}),
    ("nested", {"minClusterSize": 3, "minSamples": 2, "clusterSelectionEpsilon": 0.6}),
    ("noise", {"minClusterSize": 3, "minSamples": 2, "clusterSelectionEpsilon": 0.3}),
    ("density", {"minClusterSize": 3, "minSamples": 2, "clusterSelectionMethod": "leaf",
                 "clusterSelectionEpsilon": 0.3}),
    ("density", {"minClusterSize": 3, "minSamples": 2, "allowSingleCluster": True,
                 "clusterSelectionEpsilon": 1.0}),
    ("single", {"minClusterSize": 5}),
    ("single", {"minClusterSize": 5, "allowSingleCluster": True}),
    ("single", {"minClusterSize": 5, "allowSingleCluster": True, "clusterSelectionEpsilon": 3.0}),
    ("single", {"minClusterSize": 5, "clusterSelectionMethod": "leaf", "allowSingleCluster": True}),
    ("ties", {"minClusterSize": 4}),
    ("ties", {"minClusterSize": 4, "minSamples": 2, "metric": "manhattan"}),
    ("ties", {"minClusterSize": 3, "clusterSelectionMethod": "leaf"}),
    ("ties", {"minClusterSize": 3, "minSamples": 2, "metric": "chebyshev"}),
]

SKLEARN_NAMES = {
    "minClusterSize": "min_cluster_size",
    "minSamples": "min_samples",
    "metric": "metric",
    "alpha": "alpha",
    "clusterSelectionMethod": "cluster_selection_method",
    "clusterSelectionEpsilon": "cluster_selection_epsilon",
    "allowSingleCluster": "allow_single_cluster",
    "maxClusterSize": "max_cluster_size",
}


def num(x):
    # JSON has no infinity; zero distances (duplicates) give lambda = inf.
    x = float(x)
    return x if np.isfinite(x) else ("Infinity" if x > 0 else "-Infinity")


def rows(structured):
    return [[int(r[0]), int(r[1]), num(r[2]), int(r[3])] for r in structured]


results = []
for name, options in cases:
    X = datasets[name]
    model = HDBSCAN(**{SKLEARN_NAMES[k]: v for k, v in options.items()}).fit(X)
    min_cluster_size = options.get("minClusterSize", 5)
    min_samples = options.get("minSamples", min_cluster_size)
    nbrs = NearestNeighbors(n_neighbors=min_samples, metric=options.get("metric", "euclidean")).fit(X)
    core = nbrs.kneighbors(X, min_samples)[0][:, -1]
    slt = model._single_linkage_tree_
    results.append({
        "dataset": name,
        "options": options,
        "labels": model.labels_.tolist(),
        "probabilities": model.probabilities_.tolist(),
        "coreDistances": core.tolist(),
        "singleLinkageTree": rows(slt),
        "condensedTree": rows(_condense_tree(slt, min_cluster_size)),
    })

fixture = {
    "meta": {
        "generator": "tests_compare-to-python/hdbscan_reference.py",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
    },
    "datasets": {k: v.tolist() for k, v in datasets.items()},
    "cases": results,
}
json.dumps(fixture, allow_nan=False)  # refuse NaN or inf that slipped through
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
with open(OUT, "w") as f:
    json.dump(fixture, f, separators=(",", ":"))
    f.write("\n")
