"""scikit-learn references for multinomial logistic regression with missing values.

Reads the penguins rows written by tests_compare-to-R/multinomial_missing.R
(tests/fixtures/multinomial-missing-r.json), drops the rows missing the
response or a predictor (as R's na.omit), and fits an unpenalized multinomial
LogisticRegression in float64. sklearn's coefficients are symmetric across
classes; they are given relative to the first class, as R's and ds's are.

Writes tests/fixtures/multinomial-missing-sklearn.json, or the path given as
the first argument.
"""
import json
import os
import sys

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "..", "tests", "fixtures")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(FIXTURES, "multinomial-missing-sklearn.json")

with open(os.path.join(FIXTURES, "multinomial-missing-r.json")) as f:
    data = json.load(f)["data"]

cases = {
    "island": ("island", ["bill_length_mm", "body_mass_g"]),
    "island_depth": ("island", ["bill_length_mm", "bill_depth_mm"]),
}

fits = {}
for name, (response, predictors) in cases.items():
    columns = [response, *predictors]
    n = len(data[response])
    keep = [i for i in range(n) if all(data[c][i] is not None for c in columns)]
    omitted = [i for i in range(n) if i not in set(keep)]
    X = np.array([[data[c][i] for c in predictors] for i in keep], dtype=np.float64)
    y = np.array([data[response][i] for i in keep])
    # Standardize for the optimizer, then map the coefficients back
    mean, scale = X.mean(axis=0), X.std(axis=0)
    model = LogisticRegression(penalty=None, solver="newton-cg", tol=1e-12, max_iter=10_000)
    model.fit((X - mean) / scale, y)
    slopes = model.coef_ / scale
    intercepts = model.intercept_ - slopes @ mean
    coef = np.column_stack([intercepts, slopes])
    relative = coef[1:] - coef[0]
    proba = model.predict_proba((X - mean) / scale)
    fits[name] = {
        "classes": [str(c) for c in model.classes_],
        "coefficients": relative.tolist(),
        "logLik": float(np.sum(np.log(proba[np.arange(len(y)), np.searchsorted(model.classes_, y)]))),
        "nobs": len(keep),
        "omitted": omitted,
        "fitted": proba.tolist(),
    }

with open(OUT, "w") as f:
    json.dump({"generator": f"tests_compare-to-python/multinomial_missing.py, scikit-learn {sklearn.__version__}",
               "fits": fits}, f)
