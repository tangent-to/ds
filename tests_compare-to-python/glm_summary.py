"""statsmodels references for the GLM coefficient tables of summary().

Reads the data and cases written by tests_compare-to-R/glm_loglik.R
(tests/fixtures/glm-loglik-r.json) and fits each with statsmodels' GLM in
float64, prior weights as var_weights. Where R's summary.glm estimates the
dispersion (gaussian, Gamma, inverse Gaussian, negative binomial at fixed
theta) the fit uses the Pearson scale (scale='X2') and t inference with the
residual df (use_t=True); binomial and poisson use scale 1 and z.

Writes tests/fixtures/glm-summary-statsmodels.json, or the path given as the
first argument.
"""
import json
import os
import sys

import numpy as np
import patsy
import statsmodels
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "..", "tests", "fixtures")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(FIXTURES, "glm-summary-statsmodels.json")

with open(os.path.join(FIXTURES, "glm-loglik-r.json")) as f:
    r = json.load(f)
data = {k: np.asarray(v, dtype=np.float64) for k, v in r["data"].items()}

L = sm.families.links
FAMILIES = {
    ("gaussian", "identity"): lambda f: sm.families.Gaussian(L.Identity()),
    ("gaussian", "log"): lambda f: sm.families.Gaussian(L.Log()),
    ("binomial", "logit"): lambda f: sm.families.Binomial(L.Logit()),
    ("binomial", "probit"): lambda f: sm.families.Binomial(L.Probit()),
    ("poisson", "log"): lambda f: sm.families.Poisson(L.Log()),
    ("gamma", "log"): lambda f: sm.families.Gamma(L.Log()),
    ("gamma", "inverse"): lambda f: sm.families.Gamma(L.InversePower()),
    ("inverse_gaussian", "log"): lambda f: sm.families.InverseGaussian(L.Log()),
    ("negative_binomial", "log"): lambda f: sm.families.NegativeBinomial(L.Log(), alpha=1 / f["theta"]),
}

fits = {}
for name, f in r["fits"].items():
    y, X = patsy.dmatrices(f["formula"], data, return_type="dataframe")
    family = FAMILIES[(f["family"], f["link"])](f)
    estimated = f["family"] not in ("binomial", "poisson")
    model = sm.GLM(y, X, family=family, var_weights=data["w"] if f["weights"] else None)
    res = model.fit(scale="X2" if estimated else 1.0, use_t=estimated, tol=1e-14, maxiter=200)
    ci = res.conf_int(0.05)
    fits[name] = {
        "estimate": res.params.tolist(),
        "se": res.bse.tolist(),
        "value": res.tvalues.tolist(),
        "p": res.pvalues.tolist(),
        "dispersion": float(res.scale),
        "dfResidual": float(res.df_resid),
        "confint": {"lower": ci.iloc[:, 0].tolist(), "upper": ci.iloc[:, 1].tolist()},
    }

with open(OUT, "w") as f:
    json.dump({"generator": f"tests_compare-to-python/glm_summary.py, statsmodels {statsmodels.__version__}",
               "fits": fits}, f)
