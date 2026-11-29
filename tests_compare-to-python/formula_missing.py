"""NumPy/scikit-learn reference for formula fits on data with missing values.

Reads { columns: { name: [values with null] }, newdata: {...} } on stdin and
fits each model on the rows that are complete on its own variables, as R's
na.omit does.
"""
import json
import sys
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

fixture = json.load(sys.stdin)


def column(values):
    return np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64)


df = {name: column(values) for name, values in fixture["columns"].items() if name != "g"}
new = {name: column(values) for name, values in fixture["newdata"].items() if name != "g"}


def design(frame, terms):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cols = [np.log(frame[t[4:-1]]) if t.startswith("log(") else frame[t] for t in terms]
    return np.column_stack([np.ones(len(cols[0]))] + cols)


def result(response, terms, fit, extra=()):
    X = design(df, terms)
    y = df[response]
    complete = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    for name in extra:
        complete &= ~np.isnan(df[name])
    coefficients = fit(X[complete], y[complete], complete)
    new_X = design(new, terms)
    eta = new_X @ coefficients
    return coefficients, complete, eta


def ols(X, y, complete, weights=None):
    if weights is not None:
        root = np.sqrt(weights[complete])
        X, y = X * root[:, None], y * root
    return np.linalg.lstsq(X, y, rcond=None)[0]


def logistic(X, y, complete):
    model = LogisticRegression(
        penalty=None, fit_intercept=False, solver="newton-cholesky", tol=1e-14, max_iter=1000
    )
    model.fit(X, y)
    return model.coef_[0]


out = {}
for name, response, terms, fit, extra, link in [
    ("gaussian", "y", ["x", "z"], ols, (), None),
    ("binomial", "b", ["x"], logistic, (), "logit"),
    ("transform", "y", ["log(w)", "x"], ols, (), None),
    ("weighted", "y", ["x"], lambda X, y, c: ols(X, y, c, df["wt"]), ("wt",), None),
]:
    coefficients, complete, eta = result(response, terms, fit, extra)
    predicted = 1 / (1 + np.exp(-eta)) if link == "logit" else eta
    out[name] = {
        "coefficients": coefficients.tolist(),
        "nobs": int(complete.sum()),
        "omitted": np.flatnonzero(~complete).tolist(),
        "predicted": [None if np.isnan(p) else float(p) for p in predicted],
    }

json.dump(out, sys.stdout)
