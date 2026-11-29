/**
 * Generalized Linear Models (GLM) and Generalized Linear Mixed Models (GLMM)
 *
 * Implements:
 * - GLM fitting via IRLS (Iteratively Reweighted Least Squares)
 * - GLMM fitting (lme4's lmer and glmer) in mixed.js
 * - Support for weights, offsets, regularization
 */

import { inverse, Matrix, SingularValueDecomposition, solve } from '../core/linalg.js';
import { createFamily } from './families.js';
import { normal } from './distribution.js';
import { studentT } from '@tangent.to/proba';
import { mean as _mean, sum } from '../core/math.js';

// ============================================================================
// GLM Fitting (Fixed Effects Only)
// ============================================================================

/**
 * Fit GLM via IRLS
 *
 * @param {Array<Array<number>>} X - Design matrix (n × p)
 * @param {Array<number>} y - Response vector
 * @param {Object} options - Fitting options
 * @returns {Object} Fitted model
 */
export function fitGLM(X, y, options = {}) {
  const {
    family = 'gaussian',
    link = null,
    weights = null,
    offset = null,
    intercept = true,
    maxIter = 100,
    tol = 1e-8,
    regularization = null,
    dispersion = 'estimate', // 'estimate', 'fixed', or numeric value
    theta = undefined, // negative binomial theta
  } = options;

  const n = X.length;
  const _p = X[0].length;

  // Create family object
  const familyObj = createFamily({ family, link, theta });

  // Add intercept if requested
  const Xmat = intercept ? addIntercept(X) : X.map((row) => [...row]);
  const ncoef = Xmat[0].length;

  // Initialize weights and offset
  const w = weights || Array(n).fill(1);
  const off = offset || Array(n).fill(0);

  const { coefficients, mu, eta, deviance, converged, iterations } = irls(
    Xmat, y, w, off, familyObj, { maxIter, tol, regularization, intercept },
  );

  // Compute fitted values and residuals
  const fitted = mu.map((m, _i) => m);
  const residuals = y.map((yi, i) => yi - fitted[i]);
  const pearsonResiduals = computePearsonResiduals(y, mu, w, familyObj);
  const devianceResiduals = computeDevianceResiduals(y, mu, w, familyObj);

  // Rows with zero weight do not count, as R's glm (n.ok = nobs - sum(w == 0))
  const nobs = w.filter((wi) => wi !== 0).length;
  const dfResidual = nobs - ncoef;

  // Compute dispersion parameter
  let phi;
  if (typeof dispersion === 'number') {
    phi = dispersion;
  } else if (dispersion === 'fixed') {
    phi = 1.0; // Fixed at 1 for Binomial and Poisson
  } else {
    // Estimate dispersion from Pearson chi-square
    const pearsonChiSq = sum(pearsonResiduals.map((r) => r * r));
    phi = pearsonChiSq / dfResidual;
    if (familyObj.family === 'binomial' || familyObj.family === 'poisson') {
      phi = 1.0;
    }
  }

  // Compute standard errors, and the hat values of the IRLS weights
  const { standardErrors, covarianceMatrix, hat } = computeStandardErrors(
    Xmat,
    mu,
    eta,
    w,
    phi,
    familyObj,
  );

  // Compute confidence intervals (95%)
  const confidenceIntervals = coefficients.map((coef, i) => {
    const se = standardErrors[i];
    return {
      lower: coef - 1.96 * se,
      upper: coef + 1.96 * se,
    };
  });

  // Log-likelihood, AIC and BIC as R's logLik.glm: the families with a free
  // dispersion count it as a parameter, and BIC uses the number of rows with
  // nonzero weight.
  const logLik = familyObj.logLikelihood(y, mu, w);
  const dfLogLik = ncoef + (DISPERSION_FAMILIES.has(familyObj.family) ? 1 : 0);
  const aic = -2 * logLik + 2 * dfLogLik;
  const bic = -2 * logLik + Math.log(nobs) * dfLogLik;

  // Null deviance as R's glm: the intercept-only model (refitted with the
  // offset when there is one), or without an intercept mu = linkinv(offset)
  const nullDeviance = computeNullDeviance(y, w, off, familyObj, intercept, { maxIter, tol });

  // Pseudo R², the deviance explained: 1 - deviance / null deviance
  const pseudoR2 = 1 - deviance / nullDeviance;

  return {
    coefficients,
    fitted,
    residuals,
    pearsonResiduals,
    devianceResiduals,
    mu,
    eta,
    standardErrors,
    confidenceIntervals,
    covarianceMatrix,
    hat,
    deviance,
    nullDeviance,
    pseudoR2,
    dispersion: phi,
    // estimated from the Pearson residuals (R's summary.glm), not fixed or given
    dispersionEstimated: typeof dispersion !== 'number' && dispersion !== 'fixed' &&
      familyObj.family !== 'binomial' && familyObj.family !== 'poisson',
    logLikelihood: logLik,
    aic,
    bic,
    iterations,
    converged,
    n,
    p: ncoef,
    df: dfLogLik,
    dfResidual,
    // R's df.null: rows with nonzero weight, less one for the intercept
    dfNull: nobs - (intercept ? 1 : 0),
    family: familyObj.family,
    link: familyObj.link.name,
    intercept,
  };
}

/**
 * Iteratively reweighted least squares from the family's starting values;
 * stops when the deviance changes by less than `tol`.
 * @returns {{coefficients: number[], mu: number[], eta: number[], deviance: number,
 *   converged: boolean, iterations: number}}
 */
function irls(Xmat, y, w, off, familyObj, { maxIter, tol, regularization = null, intercept = false }) {
  // Initialize mu and eta, the offset in eta
  let { mu, eta } = familyObj.initialize(y, w);
  eta = eta.map((e, i) => e + off[i]);

  let coefficients = null;
  let converged = false;
  let iteration = 0;
  let deviance = Infinity;

  for (iteration = 0; iteration < maxIter; iteration++) {
    const deviancePrev = deviance;

    // Compute working response and weights
    const { z, wt } = computeWorkingWeights(y, mu, eta, off, w, familyObj);

    // Weighted least squares
    coefficients = weightedLeastSquares(Xmat, z, wt, regularization, intercept);

    // Update eta and mu (eta is the full linear predictor, including offset)
    eta = matrixVectorMultiply(Xmat, coefficients).map((e, i) => e + off[i]);
    mu = familyObj.link.linkinv(eta);

    // Compute deviance
    deviance = familyObj.deviance(y, mu, w);

    // Check convergence
    if (iteration > 0 && Math.abs(deviance - deviancePrev) < tol) {
      converged = true;
      break;
    }
  }

  return { coefficients, mu, eta, deviance, converged, iterations: converged ? iteration + 1 : iteration };
}

/**
 * Compute working weights and response for IRLS
 */
function computeWorkingWeights(y, mu, eta, offset, weights, family) {
  const n = y.length;
  const z = new Array(n);
  const wt = new Array(n);

  const variance = family.variance(mu);
  // dmu/deta is evaluated at the full linear predictor (which includes the offset)
  const mu_eta = family.link.mu_eta(eta);

  for (let i = 0; i < n; i++) {
    const v = Math.max(variance[i], 1e-10);
    let dmu = mu_eta[i];
    if (Math.abs(dmu) < 1e-10) {
      dmu = (dmu >= 0 ? 1 : -1) * 1e-10;
    }

    // Working response
    z[i] = eta[i] - offset[i] + (y[i] - mu[i]) / dmu;

    // Working weight
    wt[i] = weights[i] * dmu * dmu / v;
  }

  return { z, wt };
}

/**
 * Weighted least squares with optional ridge regularization.
 *
 * @param {Array<Array<number>>} X - Design matrix, intercept already in column 0
 *   when `hasIntercept`
 * @param {Array<number>} y - Working response
 * @param {Array<number>} weights - IRLS weights
 * @param {Object} [regularization] - `{ alpha, l1_ratio }`; ridge is
 *   `l1_ratio: 0`, and the penalty is `alpha * (1 - l1_ratio)`
 * @param {boolean} [hasIntercept] - Whether column 0 of X is the intercept, so
 *   it can be left out of the penalty
 * @returns {Array<number>} Coefficients
 */
function weightedLeastSquares(X, y, weights, regularization = null, hasIntercept = false) {
  const _n = X.length;
  const p = X[0].length;

  // Create weighted design matrix: W^(1/2) * X
  const sqrtW = weights.map((w) => Math.sqrt(Math.max(w, 0)));
  const WX = X.map((row, i) => row.map((x) => sqrtW[i] * x));
  const Wy = y.map((yi, i) => sqrtW[i] * yi);

  const XtX = new Matrix(WX).transpose().mmul(new Matrix(WX));
  const Xty = new Matrix(WX).transpose().mmul(Matrix.columnVector(Wy));

  // Add regularization if specified
  if (regularization) {
    const { alpha = 0, l1_ratio = 0 } = regularization;
    const lambda2 = alpha * (1 - l1_ratio);

    // Ridge regularization (L2). The intercept is NOT penalized: it carries the
    // scale of y rather than the influence of a predictor, so shrinking it
    // toward zero pulls the whole fit down and the slopes distort to
    // compensate — badly enough to flip their signs on a target with a large
    // mean. Leaving column 0 out is equivalent to centring X and y first, and
    // is what sklearn's Ridge, glmnet and MASS::lm.ridge all do.
    if (lambda2 > 0) {
      for (let i = hasIntercept ? 1 : 0; i < p; i++) {
        XtX.set(i, i, XtX.get(i, i) + lambda2);
      }
    }

    // L1 regularization would require coordinate descent, not implemented yet
    if (alpha * l1_ratio > 0) {
      throw new Error(
        'L1 regularization is not implemented for GLM; set l1_ratio to 0 to use ridge (L2) regularization',
      );
    }
  }

  // Solve: (X'WX)β = X'Wy
  try {
    const beta = solve(XtX, Xty);
    return Array.from(beta.getColumn(0));
  } catch (_e) {
    // Singular normal equations: solve the original weighted least-squares
    // problem with an SVD-based pseudoinverse (minimum-norm solution)
    const WXmat = new Matrix(WX);
    const Wymat = Matrix.columnVector(Wy);
    const svd = new SingularValueDecomposition(WXmat);
    const beta = svd.solve(Wymat);
    return Array.from(beta.getColumn(0));
  }
}

/**
 * Standard errors and covariance of the coefficients, phi (X'WX)^-1, and the
 * hat values W_i x_i' (X'WX)^-1 x_i of the working weights W (R's
 * hatvalues() of a glm)
 */
function computeStandardErrors(X, mu, eta, weights, phi, family) {
  const n = X.length;
  const p = X[0].length;

  // Compute working weights (dmu/deta at the final linear predictor;
  // using eta directly avoids a lossy mu -> linkfun(mu) round-trip)
  const variance = family.variance(mu);
  const mu_eta = family.link.mu_eta(eta);

  const W = new Array(n);
  for (let i = 0; i < n; i++) {
    const v = Math.max(variance[i], 1e-10);
    const dmu = Math.max(Math.abs(mu_eta[i]), 1e-10);
    W[i] = weights[i] * dmu * dmu / v;
  }

  // Information matrix: I = X'WX
  const sqrtW = W.map((w) => Math.sqrt(Math.max(w, 0)));
  const WX = X.map((row, i) => row.map((x) => sqrtW[i] * x));
  const XtWX = new Matrix(WX).transpose().mmul(new Matrix(WX));

  // Covariance matrix: Cov = φ * (X'WX)^(-1)
  let covMatrix;
  try {
    covMatrix = inverse(XtWX);
  } catch (_e) {
    // If singular, use SVD-based pseudoinverse
    const svd = new SingularValueDecomposition(XtWX);
    const s = svd.diagonal;
    const V = svd.rightSingularVectors;

    // Compute pseudoinverse: V * S^+ * V'
    const Sinv = new Matrix(s.length, s.length);
    for (let i = 0; i < s.length; i++) {
      if (Math.abs(s[i]) > 1e-10) {
        Sinv.set(i, i, 1 / s[i]);
      }
    }

    const VMatrix = new Matrix(V);
    covMatrix = VMatrix.mmul(Sinv).mmul(VMatrix.transpose());
  }

  // Hat values from the unscaled covariance, before it is scaled in place
  const unscaled = covMatrix.to2DArray();
  const hat = X.map((row, i) => {
    let q = 0;
    for (let a = 0; a < p; a++) {
      let s = 0;
      for (let b = 0; b < p; b++) s += unscaled[a][b] * row[b];
      q += row[a] * s;
    }
    return W[i] * q;
  });
  covMatrix.mul(phi);

  // Standard errors are square roots of diagonal
  const standardErrors = new Array(p);
  for (let i = 0; i < p; i++) {
    standardErrors[i] = Math.sqrt(Math.max(covMatrix.get(i, i), 0));
  }

  return {
    standardErrors,
    covarianceMatrix: covMatrix.to2DArray(),
    hat,
  };
}

/**
 * Compute Pearson residuals
 */
function computePearsonResiduals(y, mu, weights, family) {
  const variance = family.variance(mu);
  return y.map((yi, i) => {
    const v = Math.max(variance[i], 1e-10);
    return (yi - mu[i]) / Math.sqrt(v / weights[i]);
  });
}

/**
 * Compute deviance residuals
 */
function computeDevianceResiduals(y, mu, weights, family) {
  const n = y.length;
  const residuals = new Array(n);

  for (let i = 0; i < n; i++) {
    const di = family.deviance([y[i]], [mu[i]], [weights[i]]);
    residuals[i] = Math.sign(y[i] - mu[i]) * Math.sqrt(di);
  }

  return residuals;
}

/** Families whose log-likelihood has a dispersion parameter, counted in df */
const DISPERSION_FAMILIES = new Set(['gaussian', 'gamma', 'inverse_gaussian']);

/**
 * Null deviance as R's glm(): with an intercept, the deviance of the
 * intercept-only model (the weighted mean of y, or with an offset the
 * intercept-only fit with that offset); without an intercept, of
 * mu = linkinv(offset)
 */
function computeNullDeviance(y, weights, offset, family, intercept, { maxIter, tol }) {
  const n = y.length;
  if (!intercept) return family.deviance(y, family.link.linkinv(offset), weights);
  if (offset.some((o) => o !== 0)) {
    const ones = Array.from({ length: n }, () => [1]);
    return irls(ones, y, weights, offset, family, { maxIter, tol }).deviance;
  }
  const muNull = sum(y.map((yi, i) => weights[i] * yi)) / sum(weights);
  return family.deviance(y, Array(n).fill(muNull), weights);
}

// ============================================================================
// GLMM: see mixed.js (lme4's lmer and glmer)
// ============================================================================

export { fitMixed as fitGLMM, predictMixed as predictGLMM } from './mixed.js';

// ============================================================================
// Prediction Functions
// ============================================================================

/**
 * Predict from GLM.
 *
 * Intervals: for a gaussian identity model with an estimated dispersion,
 * R's `predict.lm(interval = 'confidence' | 'prediction')`, t quantiles on
 * the residual df (prediction intervals add the residual variance, new rows
 * at weight 1). Otherwise, Wald intervals on the link scale with normal
 * quantiles from R's `predict.glm(se.fit = TRUE)` standard errors, mapped
 * through the inverse link for `type: 'response'`; prediction intervals are
 * refused there.
 * @param {Object} model - Fitted GLM model (with coefficients, family, link, intercept)
 * @param {Array<Array<number>>} X - Design matrix (n × p)
 * @param {Object} options - Prediction options
 * @param {'link'|'response'} [options.type='response'] - Prediction scale
 * @param {boolean|'confidence'|'prediction'} [options.interval=false] - `true` or `'confidence'`: intervals for
 *   the mean; `'prediction'` (gaussian identity only): for a new observation
 * @param {number} [options.level=0.95] - Confidence level, strictly between zero and one
 * @param {Array<number>} [options.offset] - Optional offset added to the linear predictor
 * @returns {number[]|Array<{fit: number, lower: number, upper: number}>} One prediction or interval per row
 */
export function predictGLM(model, X, options = {}) {
  const {
    type = 'response',
    interval = false,
    level = 0.95,
    offset = null,
  } = options;

  const n = X.length;
  const Xmat = model.intercept ? addIntercept(X) : X;
  const off = offset || Array(n).fill(0);

  // Linear predictor
  const eta = matrixVectorMultiply(Xmat, model.coefficients).map((e, i) => e + off[i]);

  const { link } = createFamily({ family: model.family, link: model.link });

  if (interval !== false && interval !== true && interval !== 'confidence' && interval !== 'prediction') {
    throw new Error(`GLM interval must be true, 'confidence' or 'prediction', got ${JSON.stringify(interval)}`);
  }
  if (!interval) return type === 'link' ? eta : link.linkinv(eta);
  return computeIntervals(eta, Xmat, model, level, interval === 'prediction', type === 'link' ? null : link);
}

/**
 * Form Wald intervals on the linear predictor and optionally map them to the
 * response scale: t on the residual df for a gaussian identity model with an
 * estimated dispersion (R's predict.lm), normal quantiles otherwise.
 */
function computeIntervals(eta, X, model, level, prediction, link = null) {
  if (!Number.isFinite(level) || level <= 0 || level >= 1) {
    throw new Error('GLM confidence level must be strictly between 0 and 1');
  }
  const linear = model.family === 'gaussian' && model.link === 'identity';
  if (prediction && !linear) {
    throw new Error(
      "GLM prediction intervals are for gaussian identity models (R's predict.lm); use interval: 'confidence'",
    );
  }
  const t = linear && model.dispersionEstimated && model.dfResidual > 0;
  const q = t
    ? studentT.quantile(1 - (1 - level) / 2, { nu: model.dfResidual, mu: 0, sigma: 1 })
    : -normal.quantile((1 - level) / 2);
  const residualVariance = prediction ? model.dispersion : 0;
  const covMatrix = new Matrix(model.covarianceMatrix);

  return eta.map((fit, i) => {
    const xi = Matrix.rowVector(X[i]);
    const variance = xi.mmul(covMatrix).mmul(xi.transpose()).get(0, 0) + residualVariance;
    const margin = q * Math.sqrt(Math.max(0, variance));
    const lower = fit - margin;
    const upper = fit + margin;
    if (!link) return { fit, lower, upper };

    // The square-root and reciprocal links implemented here both turn at
    // zero. Include that extremum when the interval spans both sides.
    const predictors = [fit, lower, upper];
    if (lower < 0 && upper > 0 && (link.name === 'sqrt' || link.name === 'inverse')) {
      predictors.push(0);
    }
    const [response, ...bounds] = link.linkinv(predictors);
    return { fit: response, lower: Math.min(...bounds), upper: Math.max(...bounds) };
  });
}

// ============================================================================
// Helper Functions
// ============================================================================

/**
 * Add intercept column to design matrix
 */
function addIntercept(X) {
  return X.map((row) => {
    // Handle both 1D (single predictor) and 2D (multiple predictors) input
    if (Array.isArray(row)) {
      return [1, ...row];
    } else {
      // Single value - wrap it in an array
      return [1, row];
    }
  });
}

/**
 * Matrix-vector multiplication
 */
function matrixVectorMultiply(A, x) {
  return A.map((row) => sum(row.map((aij, j) => aij * x[j])));
}

// ============================================================================
// Functional API Wrappers (for backward compatibility)
// ============================================================================

/**
 * Fit linear model (functional API)
 * @param {Array<Array<number>>} X - Design matrix (n × p)
 * @param {Array<number>} y - Response vector
 * @param {Object} options - Fitting options passed through to fitGLM
 * @returns {Object} Fitted model
 */
export function fitLM(X, y, options = {}) {
  return fitGLM(X, y, { ...options, family: 'gaussian' });
}

/**
 * Predict from linear model (functional API)
 * @param {Array<number>} coefficients - Model coefficients
 * @param {Array<Array<number>>} X - Design matrix (n × p)
 * @param {Object} options - Prediction options
 * @param {boolean} [options.intercept] - Whether the model includes an intercept term
 * @returns {Array<number>|Object} Predicted values, or an interval object when interval is requested
 */
export function predictLM(coefficients, X, options = {}) {
  const model = {
    coefficients,
    family: 'gaussian',
    link: 'identity',
    intercept: options.intercept !== false,
    p: coefficients.length,
  };
  return predictGLM(model, X, options);
}

/**
 * Fit logistic model (functional API)
 * @param {Array<Array<number>>} X - Design matrix (n × p)
 * @param {Array<number>} y - Response vector (0/1 outcomes)
 * @param {Object} options - Fitting options passed through to fitGLM
 * @returns {Object} Fitted model
 */
export function fitLogit(X, y, options = {}) {
  return fitGLM(X, y, { ...options, family: 'binomial', link: 'logit' });
}

/**
 * Predict from logistic model (functional API)
 * @param {Array<number>} coefficients - Model coefficients
 * @param {Array<Array<number>>} X - Design matrix (n × p)
 * @param {Object} options - Prediction options
 * @param {boolean} [options.intercept] - Whether the model includes an intercept term
 * @returns {Array<number>|Object} Predicted probabilities, or an interval object when interval is requested
 */
export function predictLogit(coefficients, X, options = {}) {
  const model = {
    coefficients,
    family: 'binomial',
    link: 'logit',
    intercept: options.intercept !== false,
    p: coefficients.length,
  };
  return predictGLM(model, X, options);
}
