"""SciPy log-likelihoods for ds's GLM families.

Reads {name: {family, theta, y, w, mu, deviance}} on stdin (ds's fitted means)
and writes {name: logLik}, each the sum of SciPy log-densities with the
dispersion R's logLik.glm uses: gaussian deviance / n (variance / weight),
Gamma and inverse Gaussian deviance / sum(weights), binomial weights as
trials, negative binomial at fixed theta.
"""
import json
import sys

import numpy as np
from scipy import stats

out = {}
for name, f in json.load(sys.stdin).items():
    y, w, mu = (np.asarray(f[k], dtype=np.float64) for k in ("y", "w", "mu"))
    family, dev = f["family"], f["deviance"]
    if family == "gaussian":
        ll = np.sum(stats.norm.logpdf(y, mu, np.sqrt(dev / len(y) / w)))
    elif family == "binomial":
        ll = np.sum(stats.binom.logpmf(np.round(w * y), w, mu))
    elif family == "poisson":
        ll = np.sum(w * stats.poisson.logpmf(y, mu))
    elif family == "gamma":
        phi = dev / w.sum()
        ll = np.sum(w * stats.gamma.logpdf(y, 1 / phi, scale=mu * phi))
    elif family == "inverse_gaussian":
        phi = dev / w.sum()
        ll = np.sum(w * stats.invgauss.logpdf(y, mu * phi, scale=1 / phi))
    elif family == "negative_binomial":
        theta = f["theta"]
        ll = np.sum(w * stats.nbinom.logpmf(y, theta, theta / (theta + mu)))
    else:
        raise ValueError(family)
    out[name] = float(ll)
json.dump(out, sys.stdout)
