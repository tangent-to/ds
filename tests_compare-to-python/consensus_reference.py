"""scikit-learn/SciPy references for ds's ConsensusCluster.

Each case is a set of labelings of the same rows (-1 is noise) and a
threshold. The consensus is evidence accumulation (Fred & Jain 2005) as ds
computes it: the co-association of two rows is the share of labelings that put
both in the same non-noise cluster, rows are linked when it reaches the
threshold, and the consensus clusters are the connected components
(scipy.sparse.csgraph). Each labeling's agreement with the consensus is
sklearn's adjusted_rand_score (Hubert & Arabie 1985), noise counted as a
cluster of its own. `pairs` are further labelings with their adjusted Rand
index, including the degenerate cases sklearn sets to 1.

Writes tests/fixtures/consensus-sklearn.json, or the path given as the first
argument.
"""
import json
import os
import sys

import numpy as np
import scipy
import sklearn
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "tests", "fixtures", "consensus-sklearn.json")
rng = np.random.default_rng(20261129)


def consensus(labelings, threshold):
    L = np.asarray(labelings)
    m, n = L.shape
    co = np.zeros((n, n))
    for labels in L:
        same = (labels[:, None] == labels[None, :]) & (labels[:, None] != -1)
        co += same
    co /= m
    _, components = connected_components(co >= threshold, directed=False)
    return co, components


def case(labelings, threshold):
    co, components = consensus(labelings, threshold)
    return {
        "threshold": threshold,
        "labelings": [list(map(int, l)) for l in labelings],
        "consensus": components.tolist(),
        "coAssoc": co.tolist(),
        "ari": [float(adjusted_rand_score(l, components)) for l in labelings],
    }


truth = np.repeat([0, 1, 2], [9, 8, 7])
noisy = truth.copy()
flip = rng.choice(truth.size, 5, replace=False)
noisy[flip] = rng.integers(0, 3, 5)
merged = np.where(truth == 2, 1, truth)
with_noise = truth.copy()
with_noise[[0, 9, 20]] = -1
split = truth * 2 + (np.arange(truth.size) % 2)

cases = [
    case([truth, noisy, merged], 0.5),
    case([truth, with_noise, split, noisy], 0.5),
    case([noisy, split, merged], 0.6),
]

random_pairs = [(rng.integers(0, k1, 30), rng.integers(0, k2, 30)) for k1, k2 in [(2, 3), (4, 4), (5, 2)]]
pair_list = [
    (truth, noisy),
    (truth, merged),
    (with_noise, split),
    (np.zeros(10, int), np.zeros(10, int)),  # one cluster each: sklearn's 1
    (np.arange(10), np.arange(10)),  # all singletons each: sklearn's 1
    (np.zeros(10, int), np.arange(10)),  # 0
    *random_pairs,
]
pairs = [
    {"a": list(map(int, a)), "b": list(map(int, b)), "ari": float(adjusted_rand_score(a, b))}
    for a, b in pair_list
]

with open(OUT, "w") as f:
    json.dump({"sklearn": sklearn.__version__, "scipy": scipy.__version__, "cases": cases, "pairs": pairs}, f)
    f.write("\n")
