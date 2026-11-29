"""statsmodels references for one-vs-rest logistic regression.

Reads the penguins rows of tests/fixtures/multinomial-missing-r.json, drops
the rows missing the response or a predictor (as R's na.omit), and fits an
unpenalized statsmodels Logit in float64 on the indicator of each class.

Writes tests/fixtures/glm-ovr-statsmodels.json, or the path given as the
first argument.
"""
import json
import os
import sys

import numpy as np
import statsmodels
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "..", "tests", "fixtures")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(FIXTURES, "glm-ovr-statsmodels.json")

with open(os.path.join(FIXTURES, "multinomial-missing-r.json")) as f:
    data = json.load(f)["data"]

cases = {"island": ("island", ["bill_length_mm", "body_mass_g"])}

fits = {}
for name, (response, predictors) in cases.items():
    columns = [response, *predictors]
    keep = [i for i in range(len(data[response])) if all(data[c][i] is not None for c in columns)]
    X = sm.add_constant(np.array([[data[c][i] for c in predictors] for i in keep], dtype=np.float64))
    y = np.array([data[response][i] for i in keep])
    models = {}
    for cls in sorted(set(y)):
        res = sm.Logit((y == cls).astype(np.float64), X).fit(method="newton", tol=1e-14, maxiter=200, disp=0)
        models[cls] = {
            "coefficients": res.params.tolist(),
            "se": res.bse.tolist(),
            "p": res.pvalues.tolist(),
            "logLik": float(res.llf),
            "fitted": res.predict(X).tolist(),
        }
    fits[name] = {"classes": sorted(models), "nobs": len(keep), "models": models}

with open(OUT, "w") as f:
    json.dump({"generator": f"tests_compare-to-python/glm_ovr.py, statsmodels {statsmodels.__version__}",
               "fits": fits}, f)
