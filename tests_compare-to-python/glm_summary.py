"""statsmodels references for the GLM coefficient tables of summary().

Reads the data and cases written by tests_compare-to-R/glm_loglik.R
(tests/fixtures/glm-loglik-r.json) and fits each with statsmodels' GLM in
float64, prior weights as var_weights. Where R's summary.glm estimates the
dispersion (gaussian, Gamma, inverse Gaussian, negative binomial at fixed
theta) the fit uses the Pearson scale (scale='X2') and t inference with the
residual df (use_t=True); binomial and poisson use scale 1 and z.

Also: the null deviance of fits with an offset, intervals at new rows
(OLS/WLS get_prediction for gaussian identity, GLM get_prediction on the
linear predictor otherwise) and the influence measures of get_influence().

Writes tests/fixtures/glm-summary-statsmodels.json, or the path given as the
first argument.
"""
import json
import os
import sys

import numpy as np
import patsy
from scipy import stats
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



def glm_fit(f, offset=None):
    y, X = patsy.dmatrices(f["formula"], data, return_type="dataframe")
    family = FAMILIES[(f["family"], f["link"])](f)
    estimated = f["family"] not in ("binomial", "poisson")
    model = sm.GLM(y, X, family=family, var_weights=data["w"] if f["weights"] else None, offset=offset)
    return model.fit(scale="X2" if estimated else 1.0, use_t=estimated, tol=1e-14, maxiter=200)


# Null deviance with an offset: statsmodels refits the constant-only model
# with the offset, as R's glm (without an intercept it still fits a
# constant, unlike R, so those cases are left out)
offset = np.asarray(r["nullModel"]["offset"], dtype=np.float64)
null_model = {
    name: {"nullDeviance": float(glm_fit(f, offset).null_deviance)}
    for name, f in r["nullModel"]["fits"].items() if f["offset"] and "~ 0 +" not in f["formula"]
}

# Intervals at new rows: OLS/WLS get_prediction (t on the residual df; the
# observation interval for a new row at weight 1); GLM get_prediction's
# standard error of the linear predictor with normal quantiles (its own
# conf_int uses t where use_t is set)
newdata = {k: np.asarray(v, dtype=np.float64) for k, v in r["intervals"]["newdata"].items()}
intervals = {}
for name, f in r["intervals"]["fits"].items():
    alpha = 1 - f["level"]
    y, X = patsy.dmatrices(f["formula"], data, return_type="dataframe")
    Xnew = patsy.build_design_matrices([X.design_info], newdata, return_type="dataframe")[0]
    if f["family"] == "gaussian" and f["link"] == "identity":
        model = sm.WLS(y, X, weights=data["w"]) if f["weights"] else sm.OLS(y, X)
        frame = model.fit().get_prediction(Xnew).summary_frame(alpha)
        intervals[name] = {
            "fit": frame["mean"].tolist(),
            "lower": frame["mean_ci_lower"].tolist(), "upper": frame["mean_ci_upper"].tolist(),
            "predictionLower": frame["obs_ci_lower"].tolist(), "predictionUpper": frame["obs_ci_upper"].tolist(),
        }
    else:
        res = glm_fit(f)
        pred = res.get_prediction(Xnew, which="linear")
        eta, se = np.asarray(pred.predicted), np.asarray(pred.se)
        q = stats.norm.ppf(1 - alpha / 2)
        linkinv = res.model.family.link.inverse
        intervals[name] = {
            "seFit": se.tolist(), "fit": linkinv(eta).tolist(),
            "lower": linkinv(eta - q * se).tolist(), "upper": linkinv(eta + q * se).tolist(),
        }

# Influence: hat values, studentized (standardized) Pearson residuals and
# Cook's distance of GLMResults.get_influence(observed=False), from the
# expected information as R's (the observed default differs for non-canonical
# links such as Gamma(log))
influence = {}
for name, f in r["influence"].items():
    infl = glm_fit(f).get_influence(observed=False)
    influence[name] = {
        "hat": np.asarray(infl.hat_matrix_diag).tolist(),
        "rstandardPearson": np.asarray(infl.resid_studentized).tolist(),
        "cooks": np.asarray(infl.cooks_distance[0]).tolist(),
    }

with open(OUT, "w") as f:
    json.dump({"generator": f"tests_compare-to-python/glm_summary.py, statsmodels {statsmodels.__version__}",
               "fits": fits, "nullModel": null_model, "intervals": intervals, "influence": influence}, f)
