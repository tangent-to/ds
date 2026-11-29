import { special } from '@tangent.to/proba';

/**
 * GLM Family Definitions
 *
 * Each family defines:
 * - link functions (canonical and alternatives)
 * - variance function (relationship between mean and variance)
 * - deviance function (goodness of fit)
 * - initialization and valid ranges
 */

const EPS = 1e-12;
const PROBIT_THRESH = -special.normalQuantile(Number.EPSILON);

/** y log(y / mu), taken as 0 when y is 0 */
function ylogy(y, mu) {
  return y > 0 ? y * Math.log(y / mu) : 0;
}

// log-gamma via @tangent.to/proba's Lanczos implementation (was simple-statistics)
const logGamma = special.lgamma;

function logFactorial(k) {
  return logGamma(k + 1);
}

// ============================================================================
// Link Functions
// ============================================================================

/**
 * Identity link: η = μ
 */
export class IdentityLink {
  name = 'identity';

  linkfun(mu) {
    return mu;
  }

  linkinv(eta) {
    return eta;
  }

  mu_eta(eta) {
    return Array(eta.length).fill(1);
  }

  valideta(_eta) {
    return true; // always valid
  }

  validmu(mu) {
    return mu.every((m) => isFinite(m));
  }
}

/**
 * Log link: η = log(μ)
 */
export class LogLink {
  name = 'log';

  linkfun(mu) {
    return mu.map((m) => Math.log(Math.max(m, 1e-10)));
  }

  linkinv(eta) {
    return eta.map((e) => Math.exp(Math.min(e, 700))); // prevent overflow
  }

  mu_eta(eta) {
    return eta.map((e) => Math.exp(Math.min(e, 700)));
  }

  valideta(eta) {
    return eta.every((e) => isFinite(e));
  }

  validmu(mu) {
    return mu.every((m) => m > 0 && isFinite(m));
  }
}

/**
 * Logit link: η = log(μ/(1-μ))
 */
export class LogitLink {
  name = 'logit';

  linkfun(mu) {
    return mu.map((m) => {
      const p = Math.max(1e-10, Math.min(1 - 1e-10, m));
      return Math.log(p / (1 - p));
    });
  }

  linkinv(eta) {
    return eta.map((e) => {
      const exp_e = Math.exp(Math.min(e, 700));
      return exp_e / (1 + exp_e);
    });
  }

  mu_eta(eta) {
    return eta.map((e) => {
      const exp_e = Math.exp(Math.min(e, 700));
      return exp_e / Math.pow(1 + exp_e, 2);
    });
  }

  valideta(eta) {
    return eta.every((e) => isFinite(e));
  }

  validmu(mu) {
    return mu.every((m) => m > 0 && m < 1 && isFinite(m));
  }
}

/**
 * Probit link: η = Φ^{-1}(μ)
 */
export class ProbitLink {
  name = 'probit';

  dnorm(x) {
    // Standard normal PDF
    return Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
  }

  linkfun(mu) {
    return mu.map((m) => {
      const p = Math.max(1e-10, Math.min(1 - 1e-10, m));
      return special.normalQuantile(p);
    });
  }

  // As R's binomial(link = "probit"): eta is clamped where pnorm reaches 0 or
  // 1 in double precision, and dmu/deta is kept above machine epsilon.
  linkinv(eta) {
    return eta.map((e) => special.normalCdf(Math.min(Math.max(e, -PROBIT_THRESH), PROBIT_THRESH)));
  }

  mu_eta(eta) {
    return eta.map((e) => Math.max(this.dnorm(e), Number.EPSILON));
  }

  valideta(eta) {
    return eta.every((e) => isFinite(e));
  }

  validmu(mu) {
    return mu.every((m) => m > 0 && m < 1 && isFinite(m));
  }
}

/**
 * Inverse link: η = 1/μ
 */
export class InverseLink {
  name = 'inverse';

  linkfun(mu) {
    return mu.map((m) => 1 / Math.max(m, 1e-10));
  }

  linkinv(eta) {
    return eta.map((e) => 1 / Math.max(Math.abs(e), 1e-10));
  }

  mu_eta(eta) {
    return eta.map((e) => -1 / Math.max(e * e, 1e-10));
  }

  valideta(eta) {
    return eta.every((e) => e !== 0 && isFinite(e));
  }

  validmu(mu) {
    return mu.every((m) => m > 0 && isFinite(m));
  }
}

/**
 * Inverse squared link: η = 1/μ²
 */
export class InverseSquaredLink {
  name = 'inverse_squared';

  linkfun(mu) {
    return mu.map((m) => 1 / Math.max(m * m, 1e-10));
  }

  linkinv(eta) {
    return eta.map((e) => 1 / Math.sqrt(Math.max(e, 1e-10)));
  }

  mu_eta(eta) {
    return eta.map((e) => -0.5 / Math.pow(Math.max(e, 1e-10), 1.5));
  }

  valideta(eta) {
    return eta.every((e) => e > 0 && isFinite(e));
  }

  validmu(mu) {
    return mu.every((m) => m > 0 && isFinite(m));
  }
}

/**
 * Square root link: η = √μ
 */
export class SqrtLink {
  name = 'sqrt';

  linkfun(mu) {
    return mu.map((m) => Math.sqrt(Math.max(m, 0)));
  }

  linkinv(eta) {
    return eta.map((e) => e * e);
  }

  mu_eta(eta) {
    return eta.map((e) => 2 * e);
  }

  valideta(eta) {
    return eta.every((e) => e >= 0 && isFinite(e));
  }

  validmu(mu) {
    return mu.every((m) => m >= 0 && isFinite(m));
  }
}

// ============================================================================
// Family Classes
// ============================================================================

/**
 * Gaussian family (normal distribution)
 * Canonical link: identity
 * Variance: constant (φ)
 */
export class Gaussian {
  constructor(link = 'identity') {
    this.family = 'gaussian';
    this.link = this._getLink(link);
  }

  _getLink(linkName) {
    const links = {
      identity: new IdentityLink(),
      log: new LogLink(),
      inverse: new InverseLink(),
    };

    if (!links[linkName]) {
      throw new Error(
        `Invalid link '${linkName}' for Gaussian family. Valid links: ${
          Object.keys(links).join(', ')
        }`,
      );
    }

    return links[linkName];
  }

  variance(mu) {
    return mu.map(() => 1); // constant variance
  }

  deviance(y, mu, weights = null) {
    const w = weights || Array(y.length).fill(1);
    let dev = 0;
    for (let i = 0; i < y.length; i++) {
      const d = y[i] - mu[i];
      dev += w[i] * d * d;
    }
    return dev;
  }

  initialize(y, weights = null) {
    const _w = weights || Array(y.length).fill(1);
    const mu = [...y]; // start with observed values
    const eta = this.link.linkfun(mu);
    return { mu, eta };
  }

  validmu(mu) {
    return this.link.validmu(mu);
  }

  /**
   * Log-likelihood as R's `logLik.glm`: the variance is the ML estimate
   * deviance / n, and each observation has variance sigma^2 / weight.
   * Rows with zero weight are left out.
   */
  logLikelihood(y, mu, weights = null) {
    const w = weights || Array(y.length).fill(1);
    let dev = 0;
    let nobs = 0;
    let sumLogW = 0;
    for (let i = 0; i < y.length; i++) {
      if (!(w[i] > 0)) continue;
      const d = y[i] - mu[i];
      dev += w[i] * d * d;
      nobs++;
      sumLogW += Math.log(w[i]);
    }
    return -0.5 * nobs * (Math.log(2 * Math.PI * dev / nobs) + 1) + 0.5 * sumLogW;
  }
}

/**
 * Binomial family (binary or proportion)
 * Canonical link: logit
 * Variance: μ(1-μ)
 */
export class Binomial {
  constructor(link = 'logit') {
    this.family = 'binomial';
    this.link = this._getLink(link);
  }

  _getLink(linkName) {
    const links = {
      logit: new LogitLink(),
      probit: new ProbitLink(),
      log: new LogLink(),
      identity: new IdentityLink(),
    };

    if (!links[linkName]) {
      throw new Error(
        `Invalid link '${linkName}' for Binomial family. Valid links: ${
          Object.keys(links).join(', ')
        }`,
      );
    }

    return links[linkName];
  }

  variance(mu) {
    return mu.map((m) => {
      const p = Math.max(1e-10, Math.min(1 - 1e-10, m));
      return p * (1 - p);
    });
  }

  deviance(y, mu, weights = null) {
    const w = weights || Array(y.length).fill(1);
    let dev = 0;
    for (let i = 0; i < y.length; i++) {
      const mui = Math.max(1e-10, Math.min(1 - 1e-10, mu[i]));
      dev += 2 * w[i] * (ylogy(y[i], mui) + ylogy(1 - y[i], 1 - mui));
    }
    return dev;
  }

  initialize(y, weights = null) {
    const _w = weights || Array(y.length).fill(1);
    // Initialize mu as (y + 0.5) / (n + 1) to avoid 0 and 1
    const mu = y.map((yi) => (yi + 0.5) / 2);
    const eta = this.link.linkfun(mu);
    return { mu, eta };
  }

  validmu(mu) {
    return this.link.validmu(mu);
  }

  /**
   * Log-likelihood as R's binomial()$aic: y is a proportion and the weight the
   * number of trials, so each row is a binomial count with its binomial
   * coefficient (which is 1 for 0/1 data with unit weights).
   */
  logLikelihood(y, mu, weights = null) {
    const w = weights || Array(y.length).fill(1);
    let logLik = 0;
    for (let i = 0; i < y.length; i++) {
      if (!(w[i] > 0)) continue;
      const m = Math.round(w[i]);
      const k = Math.round(w[i] * y[i]);
      const mui = mu[i];
      let term = logGamma(m + 1) - logGamma(k + 1) - logGamma(m - k + 1);
      if (k > 0) term += k * Math.log(mui);
      if (m - k > 0) term += (m - k) * Math.log1p(-mui);
      logLik += m > 0 ? (w[i] / m) * term : 0;
    }
    return logLik;
  }
}

/**
 * Poisson family (count data)
 * Canonical link: log
 * Variance: μ
 */
export class Poisson {
  constructor(link = 'log') {
    this.family = 'poisson';
    this.link = this._getLink(link);
  }

  _getLink(linkName) {
    const links = {
      log: new LogLink(),
      identity: new IdentityLink(),
      sqrt: new SqrtLink(),
    };

    if (!links[linkName]) {
      throw new Error(
        `Invalid link '${linkName}' for Poisson family. Valid links: ${
          Object.keys(links).join(', ')
        }`,
      );
    }

    return links[linkName];
  }

  variance(mu) {
    return mu.map((m) => Math.max(m, 1e-10));
  }

  deviance(y, mu, weights = null) {
    const w = weights || Array(y.length).fill(1);
    let dev = 0;
    for (let i = 0; i < y.length; i++) {
      const yi = y[i];
      const mui = Math.max(mu[i], 1e-10);
      if (yi > 0) {
        dev += 2 * w[i] * (yi * Math.log(yi / mui) - (yi - mui));
      } else {
        dev += 2 * w[i] * mui;
      }
    }
    return dev;
  }

  initialize(y, weights = null) {
    const _w = weights || Array(y.length).fill(1);
    // Initialize mu as y + 0.1 to avoid log(0)
    const mu = y.map((yi) => Math.max(yi + 0.1, 0.1));
    const eta = this.link.linkfun(mu);
    return { mu, eta };
  }

  validmu(mu) {
    return this.link.validmu(mu);
  }

  logLikelihood(y, mu, weights = null) {
    const w = weights || Array(y.length).fill(1);
    let logLik = 0;
    for (let i = 0; i < y.length; i++) {
      const yi = Math.max(y[i], 0);
      const mui = Math.max(mu[i], EPS);
      logLik += w[i] * (yi * Math.log(mui) - mui - logFactorial(yi));
    }
    return logLik;
  }
}

/**
 * Gamma family (positive continuous data)
 * Canonical link: inverse
 * Variance: μ²
 */
export class Gamma {
  constructor(link = 'inverse') {
    this.family = 'gamma';
    this.link = this._getLink(link);
  }

  _getLink(linkName) {
    const links = {
      inverse: new InverseLink(),
      log: new LogLink(),
      identity: new IdentityLink(),
    };

    if (!links[linkName]) {
      throw new Error(
        `Invalid link '${linkName}' for Gamma family. Valid links: ${
          Object.keys(links).join(', ')
        }`,
      );
    }

    return links[linkName];
  }

  variance(mu) {
    return mu.map((m) => {
      const mui = Math.max(m, 1e-10);
      return mui * mui;
    });
  }

  deviance(y, mu, weights = null) {
    const w = weights || Array(y.length).fill(1);
    let dev = 0;
    for (let i = 0; i < y.length; i++) {
      const yi = Math.max(y[i], 1e-10);
      const mui = Math.max(mu[i], 1e-10);
      dev += 2 * w[i] * ((yi - mui) / mui - Math.log(yi / mui));
    }
    return dev;
  }

  initialize(y, weights = null) {
    const _w = weights || Array(y.length).fill(1);
    // Initialize mu as max(y, 0.1) to ensure positive values
    const mu = y.map((yi) => Math.max(yi, 0.1));
    const eta = this.link.linkfun(mu);
    return { mu, eta };
  }

  validmu(mu) {
    return this.link.validmu(mu);
  }

  /**
   * Log-likelihood as R's Gamma()$aic: gamma densities with shape 1 / phi,
   * phi = deviance / sum(weights).
   */
  logLikelihood(y, mu, weights = null) {
    const w = weights || Array(y.length).fill(1);
    const phi = this.deviance(y, mu, w) / w.reduce((a, b) => a + b, 0);
    const shape = 1 / phi;
    let logLik = 0;
    for (let i = 0; i < y.length; i++) {
      if (!(w[i] > 0)) continue;
      const scale = mu[i] * phi;
      logLik += w[i] *
        ((shape - 1) * Math.log(y[i]) - y[i] / scale - shape * Math.log(scale) - logGamma(shape));
    }
    return logLik;
  }
}

/**
 * Inverse Gaussian family (skewed positive data)
 * Canonical link: inverse squared
 * Variance: μ³
 */
export class InverseGaussian {
  constructor(link = 'inverse_squared') {
    this.family = 'inverse_gaussian';
    this.link = this._getLink(link);
  }

  _getLink(linkName) {
    const links = {
      inverse_squared: new InverseSquaredLink(),
      inverse: new InverseLink(),
      log: new LogLink(),
      identity: new IdentityLink(),
    };

    if (!links[linkName]) {
      throw new Error(
        `Invalid link '${linkName}' for InverseGaussian family. Valid links: ${
          Object.keys(links).join(', ')
        }`,
      );
    }

    return links[linkName];
  }

  variance(mu) {
    return mu.map((m) => {
      const mui = Math.max(m, 1e-10);
      return mui * mui * mui;
    });
  }

  deviance(y, mu, weights = null) {
    const w = weights || Array(y.length).fill(1);
    let dev = 0;
    for (let i = 0; i < y.length; i++) {
      const yi = Math.max(y[i], 1e-10);
      const mui = Math.max(mu[i], 1e-10);
      const d = yi - mui;
      dev += w[i] * d * d / (yi * mui * mui);
    }
    return dev;
  }

  initialize(y, weights = null) {
    const _w = weights || Array(y.length).fill(1);
    const mu = y.map((yi) => Math.max(yi, 0.1));
    const eta = this.link.linkfun(mu);
    return { mu, eta };
  }

  validmu(mu) {
    return this.link.validmu(mu);
  }

  /**
   * Log-likelihood as R's inverse.gaussian()$aic, with the dispersion at
   * deviance / sum(weights).
   */
  logLikelihood(y, mu, weights = null) {
    const w = weights || Array(y.length).fill(1);
    const sumW = w.reduce((a, b) => a + b, 0);
    const phi = this.deviance(y, mu, w) / sumW;
    let sumLogY = 0;
    for (let i = 0; i < y.length; i++) {
      if (w[i] > 0) sumLogY += w[i] * Math.log(y[i]);
    }
    return -0.5 * (sumW * (Math.log(phi * 2 * Math.PI) + 1) + 3 * sumLogY);
  }
}

/**
 * Negative Binomial family (overdispersed count data)
 * Canonical link: log
 * Variance: μ + μ²/θ (where θ is dispersion parameter)
 */
export class NegativeBinomial {
  constructor(link = 'log', theta = 1) {
    this.family = 'negative_binomial';
    this.theta = theta; // dispersion parameter
    this.link = this._getLink(link);
  }

  _getLink(linkName) {
    const links = {
      log: new LogLink(),
      identity: new IdentityLink(),
      sqrt: new SqrtLink(),
    };

    if (!links[linkName]) {
      throw new Error(
        `Invalid link '${linkName}' for NegativeBinomial family. Valid links: ${
          Object.keys(links).join(', ')
        }`,
      );
    }

    return links[linkName];
  }

  variance(mu) {
    return mu.map((m) => {
      const mui = Math.max(m, 1e-10);
      return mui + (mui * mui) / this.theta;
    });
  }

  deviance(y, mu, weights = null) {
    const w = weights || Array(y.length).fill(1);
    let dev = 0;
    for (let i = 0; i < y.length; i++) {
      const yi = y[i];
      const mui = Math.max(mu[i], 1e-10);
      const theta = this.theta;

      // As MASS's negative.binomial()$dev.resids
      dev += 2 * w[i] *
        (yi * Math.log(Math.max(1, yi) / mui) - (yi + theta) * Math.log((yi + theta) / (mui + theta)));
    }
    return dev;
  }

  initialize(y, weights = null) {
    const _w = weights || Array(y.length).fill(1);
    const mu = y.map((yi) => Math.max(yi + 0.1, 0.1));
    const eta = this.link.linkfun(mu);
    return { mu, eta };
  }

  validmu(mu) {
    return this.link.validmu(mu);
  }

  /**
   * Log-likelihood with theta fixed, as MASS's negative.binomial(theta)$aic.
   */
  logLikelihood(y, mu, weights = null) {
    const w = weights || Array(y.length).fill(1);
    const theta = this.theta;
    let logLik = 0;
    for (let i = 0; i < y.length; i++) {
      if (!(w[i] > 0)) continue;
      const yi = y[i];
      const mui = mu[i];
      logLik += w[i] * (
        logGamma(theta + yi) - logGamma(theta) - logGamma(yi + 1) +
        theta * Math.log(theta) + (yi > 0 ? yi * Math.log(mui) : 0) -
        (yi + theta) * Math.log(mui + theta)
      );
    }
    return logLik;
  }
}

// ============================================================================
// Factory Function
// ============================================================================

/**
 * Create a family object from string or config
 * @param {string|Object} config - Family name, or a config object
 * @param {string} [config.family] - Family name (e.g. 'gaussian', 'binomial', 'poisson')
 * @param {string} [config.link] - Link function name, or 'canonical' for the family default
 * @param {number} [config.theta] - Dispersion/shape parameter (used for negative binomial)
 * @returns {Object} Family object with link and variance functions
 */
export function createFamily(config) {
  if (typeof config === 'string') {
    config = { family: config };
  }

  const familyName = config.family || 'gaussian';
  let { link, theta } = config;
  const normalizedFamily = familyName.toLowerCase();

  if (
    link === undefined || link === null ||
    (typeof link === 'string' && link.toLowerCase() === 'canonical')
  ) {
    link = getCanonicalLink(normalizedFamily);
  }

  switch (normalizedFamily) {
    case 'gaussian':
    case 'normal':
      return new Gaussian(link);
    case 'binomial':
      return new Binomial(link);
    case 'poisson':
      return new Poisson(link);
    case 'gamma':
      return new Gamma(link);
    case 'inverse_gaussian':
    case 'inverse.gaussian':
      return new InverseGaussian(link);
    case 'negative_binomial':
    case 'negativebinomial':
    case 'nb':
      return new NegativeBinomial(link, theta);
    default:
      throw new Error(
        `Unknown family: ${familyName}. Valid families: gaussian, binomial, poisson, gamma, inverse_gaussian, negative_binomial`,
      );
  }
}

/**
 * Get canonical link for a family
 * @param {string} family - Family name (case-insensitive)
 * @returns {string} Canonical link function name for the family
 */
export function getCanonicalLink(family) {
  const canonical = {
    gaussian: 'identity',
    binomial: 'logit',
    poisson: 'log',
    gamma: 'inverse',
    inverse_gaussian: 'inverse_squared',
    negative_binomial: 'log',
  };

  return canonical[family.toLowerCase()] || 'identity';
}
