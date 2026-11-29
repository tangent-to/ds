"""scikit-learn reference for ds's ml.recipe() with a train/test split.

A recipe imputes `a` by its median, `b` by its mean, then standardizes a, b
and c; `split({ ratio, shuffle: false })` puts the first floor(n * ratio) rows
in the training set. The reference fits sklearn's SimpleImputer and
StandardScaler on those training rows only (R recipes' prep(training = train)),
then transforms the training and the test rows, as recipes' bake() does.
(R's recipes package is not installed here; its step_normalize divides by the
n - 1 standard deviation, where ds's scale(), like sklearn, uses n.)

Writes tests/fixtures/recipe-sklearn.json, or the path given as the first
argument.
"""
import json
import os
import sys

import numpy as np
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "tests", "fixtures", "recipe-sklearn.json")
rng = np.random.default_rng(20261129)

n = 40
ratio = 0.75
a = rng.normal(10.0, 2.0, n)
b = rng.normal(-3.0, 0.5, n)
c = rng.normal(0.0, 1.0, n)
# The test rows (the last quarter) are shifted, so statistics fitted on all
# rows differ clearly from those fitted on the training rows.
a[30:] += 25.0
b[30:] -= 4.0
c[30:] *= 6.0
a[[2, 11, 33]] = np.nan
b[[5, 17, 36, 38]] = np.nan
y = (a > 10.0).astype(np.float64)

n_train = int(np.floor(n * ratio))
train, test = slice(0, n_train), slice(n_train, n)

median_a = SimpleImputer(strategy="median").fit(a[train, None])
mean_b = SimpleImputer(strategy="mean").fit(b[train, None])


def impute(rows):
    return np.column_stack([
        median_a.transform(a[rows, None])[:, 0],
        mean_b.transform(b[rows, None])[:, 0],
        c[rows],
    ])


scaler = StandardScaler().fit(impute(train))


def nan_to_none(values):
    return [None if np.isnan(v) else float(v) for v in values]


fixture = {
    "sklearn": sklearn.__version__,
    "ratio": ratio,
    "nTrain": n_train,
    "data": [
        {"a": av, "b": bv, "c": cv, "y": yv}
        for av, bv, cv, yv in zip(nan_to_none(a), nan_to_none(b), nan_to_none(c), y.tolist())
    ],
    "median_a": float(median_a.statistics_[0]),
    "mean_b": float(mean_b.statistics_[0]),
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "train": scaler.transform(impute(train)).tolist(),
    "test": scaler.transform(impute(test)).tolist(),
}

with open(OUT, "w") as f:
    json.dump(fixture, f, indent=1)
    f.write("\n")
