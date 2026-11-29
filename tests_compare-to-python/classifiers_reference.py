"""scikit-learn references for ds's classifiers with string labels.

On the Palmer penguins rows written by tests_compare-to-R/factor_coding.R
(tests/fixtures/factor-coding-r.json), complete on the bill measurements and
species, split into train (rows i % 4 != 0) and test (i % 4 == 0):

- KNeighborsClassifier predictions, predict_proba and accuracy_score for a
  few k and weights. It searches a KD-tree, which computes each distance as
  sqrt(sum((x - y)^2)), as ds does (brute force expands the square and is off
  in the last digits). Tied votes (the lowest class wins) and neighbours at
  distance zero (with weights='distance', they alone count) are included;
  test rows whose k-th and (k+1)-th neighbours are equally far are left out,
  as which of them is among the k nearest depends on the search.
- GridSearchCV over KNeighborsClassifier's n_neighbors: fold scores, best
  k and the refit model's predictions.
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
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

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


def untied(k):
    """Test rows whose k nearest neighbours are the same under any tie rule."""
    keep = []
    for i, x in enumerate(X_test):
        d = np.sqrt(((X_train - x) ** 2).sum(axis=1))
        order = np.sort(d)
        if order[k - 1] == order[k]:
            continue  # which rows are the k nearest depends on the search
        keep.append(i)
    return keep


def tied_votes(k, rows):
    """How many of the rows have a tied uniform vote among their k neighbours."""
    tied = 0
    for i in rows:
        d = np.sqrt(((X_train - X_test[i]) ** 2).sum(axis=1))
        _, counts = np.unique(y_train[np.argsort(d, kind="stable")[:k]], return_counts=True)
        top = np.sort(counts)[::-1]
        tied += len(top) > 1 and top[0] == top[1]
    return int(tied)


knn_cases = []
for k, weights in [(5, "uniform"), (8, "uniform"), (7, "distance"), (4, "uniform"), (2, "uniform")]:
    keep = untied(k)
    model = KNeighborsClassifier(n_neighbors=k, weights=weights, algorithm="kd_tree").fit(X_train, y_train)
    predicted = model.predict(X_test[keep])
    knn_cases.append({
        "options": {"k": k, "weights": weights},
        "rows": keep,
        "classes": model.classes_.tolist(),
        "predicted": predicted.tolist(),
        "proba": model.predict_proba(X_test[keep]).tolist(),
        "accuracy": accuracy_score(y_test[keep], predicted),
        "tiedVotes": tied_votes(k, keep),
        "zeroDistance": int(sum(np.min(np.sqrt(((X_train - X_test[i]) ** 2).sum(axis=1))) == 0 for i in keep)),
    })

# KNeighborsRegressor with weights='distance' on one feature (bill length, to
# bill depth): many test rows have a training row at distance zero, whose
# targets alone are averaged
x_train = X_train[:, :1]
x_test = X_test[:, :1]
d_train = np.array([r["bill_depth_mm"] for r in train])
k_reg = 3
keep_reg = [i for i, x in enumerate(x_test) if np.sort(np.abs(x_train[:, 0] - x[0]))[k_reg - 1]
            != np.sort(np.abs(x_train[:, 0] - x[0]))[k_reg]]
regressor = KNeighborsRegressor(n_neighbors=k_reg, weights="distance", algorithm="kd_tree").fit(x_train, d_train)
knn_regression = {
    "options": {"k": k_reg, "weights": "distance"},
    "feature": "bill_length_mm",
    "target": "bill_depth_mm",
    "rows": keep_reg,
    "predicted": regressor.predict(x_test[keep_reg]).tolist(),
    "zeroDistance": int(sum(np.min(np.abs(x_train[:, 0] - x_test[i, 0])) == 0 for i in keep_reg)),
}

# GridSearchCV over KNeighborsClassifier's n_neighbors on the string species,
# unshuffled 5-fold, accuracy, refit on all the training rows
search = GridSearchCV(
    KNeighborsClassifier(algorithm="kd_tree"), {"n_neighbors": [1, 3, 5, 9, 15, 25]},
    scoring="accuracy", cv=KFold(5), refit=True,
).fit(X_train, y_train)
grid_search = {
    "grid": {"k": [1, 3, 5, 9, 15, 25]},
    "folds": 5,
    "bestK": int(search.best_params_["n_neighbors"]),
    "meanScores": search.cv_results_["mean_test_score"].tolist(),
    "predicted": search.predict(X_test).tolist(),
}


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
    "knnRegression": knn_regression,
    "gridSearch": grid_search,
    "vote": vote_cases,
}
json.dumps(fixture, allow_nan=False)  # refuse NaN or inf that slipped through
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
with open(OUT, "w") as f:
    json.dump(fixture, f, separators=(",", ":"))
    f.write("\n")
