"""patsy and statsmodels references for factor coding in formulas.

Reads the penguins rows and formulas written by
tests_compare-to-R/factor_coding.R (tests/fixtures/factor-coding-r.json) and
builds each design matrix with patsy's dmatrices (rows with a missing value
dropped, levels sorted by Python's sorted(), i.e. code point), with column
names translated to R's ('species[T.Chinstrap]' -> 'speciesChinstrap'). Where
patsy codes a formula differently from R (it chooses contrasts by its own
rule), the case is left out. The GLM cases are fitted with statsmodels on
patsy's design (IRLS to 1e-14).

Writes tests/fixtures/factor-coding-patsy.json, or the path given as the first
argument.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import patsy
import statsmodels
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "..", "tests", "fixtures")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(FIXTURES, "factor-coding-patsy.json")

with open(os.path.join(FIXTURES, "factor-coding-r.json"), encoding="utf-8") as f:
    ref = json.load(f)

frame = pd.DataFrame(ref["data"])
for col in ["body_mass_g", "flipper_length_mm", "bill_length_mm", "bill_depth_mm", "year"]:
    frame[col] = pd.to_numeric(frame[col], errors="coerce")


# Names the formulas call besides patsy's own
ENV = patsy.EvalEnvironment([{"log": np.log}])


def to_patsy(formula):
    """R formula -> patsy formula (factor() is C(); the rest is the same)"""
    return re.sub(r"factor\((\w+)\)", r"C(\1)", formula)


def r_name(name):
    """patsy column name -> R's"""
    if name == "Intercept":
        return "(Intercept)"
    parts = []
    for part in name.split(":"):
        m = re.fullmatch(r"(.+)\[(?:T\.)?(.+)\]", part)
        if m:
            var, level = m.groups()
            level = {"True": "TRUE", "False": "FALSE"}.get(level, level)
            var = re.sub(r"^C\(year\)$", "factor(year)", var)
            if var.startswith("C(") and var != "C(island)":
                var = var[2:-1]
            part = var + level
        parts.append(part)
    return ":".join(parts)


def design(formula):
    """patsy's design, on the rows complete in the response and the predictors"""
    _, X = patsy.dmatrices(to_patsy(formula), frame, NA_action="drop", return_type="dataframe", eval_env=ENV)
    return X


designs = []
skipped = []
for case in ref["designs"]:
    X = design(case["formula"])
    names = [r_name(c) for c in X.columns]
    if sorted(names) != sorted(case["columns"]):
        skipped.append({"formula": case["formula"], "patsy": names})
        continue
    order = [names.index(c) for c in case["columns"]]
    designs.append({
        "formula": case["formula"],
        "columns": case["columns"],
        "X": X.to_numpy(dtype=np.float64)[:, order].tolist(),
        "rows": [int(i) for i in X.index],
    })

families = {"gaussian": sm.families.Gaussian(), "binomial": sm.families.Binomial(), "poisson": sm.families.Poisson()}
glms = {}
for name, case in ref["glm"].items():
    lhs, rhs = case["formula"].split("~", 1)
    lhs = lhs.strip()
    X = patsy.dmatrix(to_patsy(rhs), frame, NA_action="drop", return_type="dataframe", eval_env=ENV)
    keep = X.index[frame.loc[X.index, lhs].notna()]
    X = X.loc[keep]
    y = frame.loc[keep, lhs]
    y = (y == "male").astype(float) if case["family"] == "binomial" else y.astype(float)
    model = sm.GLM(y.to_numpy(), X.to_numpy(dtype=np.float64), family=families[case["family"]])
    res = model.fit(tol=1e-14, maxiter=200)
    names = [r_name(c) for c in X.columns]
    order = [names.index(c) for c in case["names"]]
    glms[name] = {
        "names": case["names"],
        "coefficients": res.params[order].tolist(),
        "se": res.bse[order].tolist(),
        "logLik": float(res.llf),
        "nobs": int(res.nobs),
    }

out = {
    "generator": f"tests_compare-to-python/factor_coding.py, patsy {patsy.__version__}, "
                 f"statsmodels {statsmodels.__version__}, numpy {np.__version__}",
    "designs": designs,
    "skipped": skipped,
    "glm": glms,
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False)
print(f"{len(designs)} designs, skipped: {[s['formula'] for s in skipped]}")
