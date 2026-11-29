"""scikit-learn references for ds's classifiers with string labels.

On the Palmer penguins rows written by tests_compare-to-R/factor_coding.R
(tests/fixtures/factor-coding-r.json), complete on the bill measurements and
species, split into train (rows i % 4 != 0) and test (i % 4 == 0):

- KNeighborsClassifier predictions, predict_proba and accuracy_score for a
  few k and weights. It searches a KD-tree, which computes each distance as
  sqrt(sum((x - y)^2)), as ds does (brute force expands the square and is off
  in the last digits). Test rows whose neighbours or vote are tied are left
  out: ds and sklearn break those ties by different rules (ds: the nearer
  neighbour, sklearn: the lower index or class).
- VotingClassifier(voting='hard') on fixed branch predictions, with and
  without weights, ties included (sklearn takes the first class in sorted
  order).

Writes tests/fixtures/classifiers-sklearn.json, or the path given as the
first argument.
"""
import json
import os
import sys

import numpy as np
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "..", "tests", "fixtures")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(FIXTURES, "classifiers-sklearn.json")

with open(os.path.join(FIXTURES, "factor-coding-r.json"), encoding="utf-8") as f:
    penguins = json.load(f)["data"]

FEATURES = ["bill_length_mm", "bill_depth_mm"]
rows = [
    {"bill_length_mm": a, "bill_depth_mm": b, "species": s}
    for a, b, s in zip(penguins["bill_length_mm"], penguins["bill_depth_mm"], penguins["species"])
    if a is not None and b is not None and s is not None
]
train = [r for i, r in enumerate(rows) if i % 4 != 0]
test = [r for i, r in enumerate(rows) if i % 4 == 0]
X_train = np.array([[r[c] for c in FEATURES] for r in train], dtype=np.float64)
y_train = np.array([r["species"] for r in train])
X_test = np.array([[r[c] for c in FEATURES] for r in test], dtype=np.float64)
y_test = np.array([r["species"] for r in test])


def untied(k, weights):
    """Test rows whose k neighbours and winning class are the same under any tie rule."""
    keep = []
    for i, x in enumerate(X_test):
        d = np.sqrt(((X_train - x) ** 2).sum(axis=1))
        order = np.sort(d)
        if order[k - 1] == order[k]:
            continue  # which rows are the k nearest depends on the tie rule
        if weights == "distance" and order[0] == 0:
            continue  # sklearn counts only the zero-distance rows
        nearest = np.argsort(d, kind="stable")[:k]
        w = np.ones(k) if weights == "uniform" else 1 / d[nearest]
        votes = {}
        for label, wi in zip(y_train[nearest], w):
            votes[label] = votes.get(label, 0) + wi
        top = sorted(votes.values(), reverse=True)
        if len(top) > 1 and top[0] == top[1]:
            continue  # the vote is tied
        keep.append(i)
    return keep


knn_cases = []
for k, weights in [(5, "uniform"), (8, "uniform"), (7, "distance")]:
    keep = untied(k, weights)
    model = KNeighborsClassifier(n_neighbors=k, weights=weights, algorithm="kd_tree").fit(X_train, y_train)
    predicted = model.predict(X_test[keep])
    knn_cases.append({
        "options": {"k": k, "weights": weights},
        "rows": keep,
        "classes": model.classes_.tolist(),
        "predicted": predicted.tolist(),
        "proba": model.predict_proba(X_test[keep]).tolist(),
        "accuracy": accuracy_score(y_test[keep], predicted),
    })


class Fixed(ClassifierMixin, BaseEstimator):
    """A branch whose prediction for row i (X = [[i], ...]) is labels[i].

    VotingClassifier fits its branches on the label-encoded y, so they predict
    codes: the labels are given as their index in the sorted classes.
    """

    def __init__(self, labels=None):
        self.labels = labels

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.asarray(self.labels)[np.asarray(X, dtype=int)[:, 0]]


SPECIES = ["Adelie", "Chinstrap", "Gentoo"]
# Every combination of three branch predictions, then some four-branch 2-2 ties
three = [[a, b, c] for a in SPECIES for b in SPECIES for c in SPECIES]
four = [["Gentoo", "Adelie", "Gentoo", "Adelie"], ["Chinstrap", "Gentoo", "Gentoo", "Chinstrap"],
        ["Gentoo", "Gentoo", "Chinstrap", "Adelie"], ["Adelie", "Chinstrap", "Gentoo", "Chinstrap"]]
vote_cases = []
for predictions, weights in [(three, None), (three, [1, 2, 1]), (three, [1, 1, 2]), (four, None), (four, [3, 1, 1, 2])]:
    branches = [Fixed([SPECIES.index(row[j]) for row in predictions]) for j in range(len(predictions[0]))]
    voting = VotingClassifier([(f"b{j}", b) for j, b in enumerate(branches)], voting="hard", weights=weights)
    index = np.arange(len(predictions)).reshape(-1, 1)
    voting.fit(index[: len(SPECIES)], SPECIES)
    vote_cases.append({
        "predictions": predictions,
        "weights": weights,
        "combined": voting.predict(index).tolist(),
    })

fixture = {
    "meta": {
        "generator": "tests_compare-to-python/classifiers_reference.py",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
    },
    "features": FEATURES,
    "train": train,
    "test": test,
    "knn": knn_cases,
    "vote": vote_cases,
}
json.dumps(fixture, allow_nan=False)  # refuse NaN or inf that slipped through
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
with open(OUT, "w") as f:
    json.dump(fixture, f, separators=(",", ":"))
    f.write("\n")
