/**
 * Gaussian process regressor (scikit-learn style).
 */

import { checkOptions, withoutOptionCheck } from '../../core/estimators/options.js';
import { Regressor, registerSerializable } from '../../core/estimators/estimator.js';
import { cholesky, choleskySolve, toMatrix } from '../../core/linalg.js';
import { prepareXY } from '../../core/table.js';
import { lbfgs, makeBoundsTransform } from '../../core/optimize.js';
import {
  add, addDiag, cholesky as gCholesky, compile, diagPart, dot, exp as gExp, log as gLog,
  maximum, mul, sqrt as gSqrt, sub as gSub, sum as gSum, triangularSolve, valueAndGrad,
} from '@tangent.to/grad';
import { crossKernelAD, isStationary, kernelConstants, kernelMatrixAD, supportsAutodiff } from '../kernels/autodiff.js';
import {
  Kernel,
  RBF,
  Periodic,
  RationalQuadratic,
  ConstantKernel,
  Matern,
  SumKernel,
  WhiteKernel,
  DotProduct,
} from '../kernels/index.js';

/**
 * Rebuild a kernel from its `{ type, params }` (the class name and
 * `getParams()`), sums recursively; bounds and blocks included.
 * @param {{type: string, params: Object}} json
 * @returns {Kernel}
 */
function kernelFromJSON({ type, params = {} }) {
  switch (type) {
    case 'RBF':
      return new RBF(params);
    case 'Matern':
      // JSON writes Infinity as null
      return new Matern({ ...params, nu: params.nu === null ? Infinity : params.nu });
    case 'Periodic':
      return new Periodic(params.lengthScale, params.period, params.variance);
    case 'RationalQuadratic':
      return new RationalQuadratic(params);
    case 'ConstantKernel':
      return new ConstantKernel(params);
    case 'DotProduct':
      return new DotProduct(params);
    case 'WhiteKernel':
      return new WhiteKernel(params);
    case 'SumKernel':
      return new SumKernel({ kernels: params.kernels.map(kernelFromJSON) });
    default:
      throw new Error(`Unknown kernel type: ${type} (fromJSON rebuilds the kernels of ds only)`);
  }
}

/**
 * Seeded random number generator (Mulberry32)
 * @param {number} seed - Seed value
 * @returns {Function} Random number generator function
 */
function mulberry32(seed) {
  return function() {
    let t = seed += 0x6D2B79F5;
    t = Math.imul(t ^ t >>> 15, t | 1);
    t ^= t + Math.imul(t ^ t >>> 7, t | 61);
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

/**
 * Sample from multivariate normal distribution
 * @param {Array<number>} mean - Mean vector
 * @param {Matrix} cov - Covariance matrix
 * @param {Function} rng - Random number generator
 * @returns {Array<number>} Sample
 */
function sampleMultivariateNormal(mean, cov, rng = Math.random) {
  const n = mean.length;
  let L;
  
  try {
    L = cholesky(cov);
  } catch {
    // Add jitter if not positive definite
    const jitter = 1e-6;
    for (let i = 0; i < n; i++) {
      cov.set(i, i, cov.get(i, i) + jitter);
    }
    L = cholesky(cov);
  }

  // Generate standard normal samples using Box-Muller
  const z = new Array(n);
  for (let i = 0; i < n; i++) {
    const u1 = rng();
    const u2 = rng();
    z[i] = Math.sqrt(-2 * Math.log(u1 || 1e-10)) * Math.cos(2 * Math.PI * u2);
  }

  // Transform: sample = mean + L * z
  const sample = new Array(n);
  for (let i = 0; i < n; i++) {
    sample[i] = mean[i];
    for (let j = 0; j <= i; j++) {
      sample[i] += L.get(i, j) * z[j];
    }
  }

  return sample;
}

/**
 * Is `a` a per-observation noise vector rather than a scalar noise level?
 * Typed arrays count, so a Float64Array of measurement variances works. @private
 */
function isAlphaVector(a) {
  return Array.isArray(a) || (ArrayBuffer.isView(a) && !(a instanceof DataView));
}

/**
 * Normalize the user's `alpha` into the per-observation noise variances added
 * to the diagonal of K. Returns `null` for a scalar, which _addNoise() then
 * reads straight off `this.alpha` rather than materializing n copies of one
 * number. Mirrors sklearn, where `alpha` is a float or an array of shape (n,).
 * @private
 * @param {number|Array<number>} alpha
 * @param {number} n - number of training observations
 * @returns {Array<number>|null}
 */
function buildAlphaDiag(alpha, n) {
  if (!isAlphaVector(alpha)) {
    if (typeof alpha !== "number" || !Number.isFinite(alpha)) {
      throw new Error(`alpha must be a finite number or an array of length ${n}; got ${alpha}`);
    }
    return null;
  }
  if (alpha.length !== n) {
    throw new Error(
      `alpha has length ${alpha.length} but there are ${n} training observations; ` +
        "a per-observation noise vector must have one variance per point in y.",
    );
  }
  const diag = new Array(n);
  for (let i = 0; i < n; i++) {
    const v = Number(alpha[i]);
    if (!Number.isFinite(v) || v < 0) {
      throw new Error(`alpha[${i}] must be a finite non-negative variance; got ${alpha[i]}`);
    }
    diag[i] = v;
  }
  return diag;
}

/**
 * Collect the tunable positive hyperparameters of a kernel as get/set/min
 * handles, descending into SumKernel children. Length-scale arrays (ARD)
 * contribute one entry per dimension. @private
 */
/** `{min, max}` from a kernel's `[low, high]` bounds, with a default floor. @private */
function bounds(b, floor) {
  if (b === undefined || b === null) return { min: floor };
  if (!Array.isArray(b) || b.length !== 2 || !(b[0] > 0) || !(b[1] >= b[0])) {
    throw new Error(`hyperparameter bounds must be [low, high] with 0 < low <= high; got ${JSON.stringify(b)}`);
  }
  return { min: b[0], max: b[1] };
}

function collectHypers(kernel) {
  const entries = [];
  const visit = (k) => {
    if (!k) return;
    const name = k.constructor.name;
    if (name === "SumKernel") {
      (k.kernels || []).forEach(visit);
      return;
    }
    if (name === "Matern" || name === "RBF") {
      // One entry per length scale: per dimension for plain ARD, per block
      // with `blocks`, one for an isotropic scale. Bounds come from the kernel
      // when it carries them, sklearn's length_scale_bounds, else the floor
      // that keeps the scale positive.
      const lb = bounds(k.lengthScaleBounds, 1e-5);
      if (Array.isArray(k.lengthScale)) {
        k.lengthScale.forEach((_, i) =>
          entries.push({ get: () => k.lengthScale[i], set: (v) => { k.lengthScale[i] = v; }, ...lb }),
        );
      } else {
        entries.push({ get: () => k.lengthScale, set: (v) => { k.lengthScale = v; }, ...lb });
      }
      entries.push({ get: () => k.variance, set: (v) => { k.variance = v; }, ...bounds(k.varianceBounds, 1e-8) });
    } else if (name === "RationalQuadratic") {
      entries.push({ get: () => k.lengthScale, set: (v) => { k.lengthScale = v; }, min: 1e-5 });
      entries.push({ get: () => k.variance, set: (v) => { k.variance = v; }, min: 1e-8 });
      if (k.alpha !== undefined) {
        // The shape parameter is degenerate upward: as alpha grows the kernel
        // converges to an RBF, so the likelihood surface has an unbounded
        // ridge and an exact gradient will happily march along it forever —
        // observed running to 1e13 and costing 24s before this bound. The
        // derivative-free search never exploited it because it was too weak to
        // follow. sklearn bounds this at 1e5 for the same reason.
        entries.push({ get: () => k.alpha, set: (v) => { k.alpha = v; }, min: 1e-5, max: 1e5 });
      }
    } else if (name === "WhiteKernel") {
      entries.push({ get: () => k.noiseLevel, set: (v) => { k.noiseLevel = v; }, ...bounds(k.noiseLevelBounds, 1e-10) });
    } else if (name === "DotProduct") {
      entries.push({ get: () => k.sigma0, set: (v) => { k.sigma0 = v; }, min: 1e-8 });
    } else if (name === "ConstantKernel") {
      const key = k.value !== undefined ? "value" : "variance";
      entries.push({ get: () => k[key], set: (v) => { k[key] = v; }, min: 1e-8 });
    }
    // Other kernels (e.g. Periodic) are left fixed.
  };
  visit(kernel);
  return entries;
}

/**
 * Hold a hyperparameter inside its own bounds. `max` is optional and only set
 * where the likelihood surface is unbounded in that direction. @private
 */
function clampHyper(h, v) {
  const lo = Math.max(h.min, v);
  return h.max === undefined ? lo : Math.min(h.max, lo);
}

/**
 * Derivative-free coordinate pattern search in log-space. Minimizes `evalNeg`
 * by stepping each hyperparameter up/down by a shrinking factor. Robust for the
 * smooth, low-dimensional marginal-likelihood surface. @private
 *
 * @returns {{ vals:number[], f:number }} best raw values and objective.
 */
function _patternSearch(hypers, evalNeg) {
  const apply = (logVals) => hypers.forEach((h, i) => h.set(clampHyper(h, Math.exp(logVals[i]))));
  let x = hypers.map((h) => Math.log(h.get()));
  apply(x);
  let f = evalNeg();
  let step = 1.0; // a factor of e per step
  const minStep = 0.05;
  const maxIter = 300;
  let it = 0;
  while (step > minStep && it < maxIter) {
    let improved = false;
    for (let d = 0; d < x.length; d++) {
      for (const s of [step, -step]) {
        const xt = x.slice();
        xt[d] += s;
        apply(xt);
        const ft = evalNeg();
        if (ft < f - 1e-9) {
          f = ft;
          x = xt;
          improved = true;
          break;
        }
      }
    }
    if (!improved) step *= 0.5;
    it++;
  }
  apply(x);
  return { vals: hypers.map((h) => h.get()), f };
}

/**
 * Gaussian process regression, scikit-learn style: posterior mean, standard
 * deviation, covariance and samples, with the kernel's hyperparameters
 * optionally fitted by maximum marginal likelihood.
 *
 * Kernels: `RBF`, `Matern`, `RationalQuadratic`, `Periodic`, `DotProduct`,
 * `ConstantKernel`, `WhiteKernel` (noise to estimate), summed with
 * `SumKernel`. `alpha` is known noise, never tuned.
 *
 * @example
 * const gp = new ml.GaussianProcessRegressor({ kernel: 'rbf', optimize: true });
 * gp.fit([[0], [1], [2], [3]], [0, 0.8, 0.9, 0.1]);
 * gp.predict([[1.5]], { returnStd: true }); // { mean: [1.007], std: [0.033] }
 * gp.kernel.getParams();                    // { lengthScale: 1.195, variance: 0.394 }
 */
export class GaussianProcessRegressor extends Regressor {
  /**
   * @param {Object} [opts]
   * @param {Kernel|'rbf'|'matern'|'periodic'|'rational_quadratic'|'constant'} [opts.kernel='rbf'] - A kernel, or a
   *   name built with the options below
   * @param {number} [opts.lengthScale=1] - Named kernel: length scale
   * @param {number} [opts.variance=1] - Named kernel: signal variance (alias `amplitude`)
   * @param {number} [opts.period=1] - `'periodic'`: period
   * @param {number} [opts.nu=1.5] - `'matern'`: 0.5, 1.5, 2.5 or Infinity
   * @param {number|Array<number>} [opts.alpha=1e-10] - Known noise variance on the diagonal of K, a scalar or one
   *   per observation (alias `noiseLevel`); a scalar is also `'rational_quadratic'`'s alpha
   * @param {boolean} [opts.normalizeY=false] - Standardize y for the fit; outputs on y's scale (alias `normalize_y`)
   * @param {boolean} [opts.optimize=false] - Fit the kernel's hyperparameters (also `optimizer` set to anything
   *   but false/null)
   * @param {number} [opts.nRestarts=0] - Random restarts of the optimizer (alias `nRestartsOptimizer`)
   * @param {number} [opts.randomState=42] - Seed of the restarts (alias `seed`)
   */
  constructor(opts = {}) {
    checkOptions('GaussianProcessRegressor', opts);
    super(opts);
    
    // Create kernel
    if (opts.kernel instanceof Kernel) {
      this.kernel = opts.kernel;
    } else {
      const kernelType = (opts.kernel || 'rbf').toLowerCase();
      const lengthScale = opts.lengthScale ?? 1.0;
      const variance = opts.variance ?? opts.amplitude ?? 1.0;
      
      switch (kernelType) {
        case 'rbf':
          this.kernel = new RBF(lengthScale, variance);
          break;
        case 'periodic':
          this.kernel = new Periodic(lengthScale, opts.period || 1.0, variance);
          break;
        case 'rational_quadratic':
        case 'rationalquadratic':
          // `opts.alpha` doubles as this kernel's shape parameter, but only
          // when it is a scalar — a per-observation noise vector is noise, not
          // a kernel parameter.
          this.kernel = new RationalQuadratic(
            lengthScale,
            (!isAlphaVector(opts.alpha) && opts.alpha) || 1.0,
            variance,
          );
          break;
        case 'matern':
          this.kernel = new Matern({ lengthScale, nu: opts.nu ?? 1.5, amplitude: variance });
          break;
        case 'constant':
        case 'constantkernel':
          this.kernel = new ConstantKernel({ value: variance });
          break;
        default:
          throw new Error(`Unknown kernel type: ${kernelType}`);
      }
    }
    
    // Support both alpha and noiseLevel. Kept exactly as supplied (scalar or
    // array) so it round-trips through toJSON and reads back like sklearn's.
    this.alpha = opts.alpha ?? opts.noiseLevel ?? 1e-10;

    // Optionally standardize the target before fitting (sklearn `normalize_y`).
    // A GP has a zero-mean prior, so on a target with a large mean the posterior
    // reverts toward 0 away from the training data and the kernel amplitude must
    // absorb the offset. Centring (and scaling) y fixes both; predictions,
    // std, covariance and posterior samples are back-transformed automatically.
    this.normalizeY = opts.normalizeY ?? opts.normalize_y ?? false;
    this._yMean = 0;
    this._yStd = 1;

    // Hyperparameter optimization (maximize the log marginal likelihood).
    // Off by default for backward compatibility; opt in with `optimize: true`
    // (or sklearn-style `optimizer`/`nRestartsOptimizer`). When enabled, fit()
    // tunes the kernel's own hyperparameters — length scale(s), variance, and
    // the `noiseLevel` of any WhiteKernel term. `alpha` is never tuned.
    this.optimize =
      opts.optimize === true ||
      (opts.optimizer !== undefined && opts.optimizer !== false && opts.optimizer !== null);
    this.nRestarts = opts.nRestarts ?? opts.nRestartsOptimizer ?? 0;
    this._seed = opts.randomState ?? opts.seed ?? 42;

    // Internal state
    this._XTrain = null;
    this._yTrain = null;
    this._L = null;
    this._alphaVector = null;
    // Per-observation noise variances resolved at fit time; null while `alpha`
    // is a scalar. Distinct from `_alphaVector`, which is the solve K⁻¹y.
    this._alphaDiag = null;
    this.logMarginalLikelihood_ = null;
  }

  /**
   * Fit to `X` (n × d) and `y`, or to a table `{ X: columns, y: column, data }`.
   * @param {number[][]|Object} X
   * @param {number[]|null} [y]
   * @param {Object} [opts]
   * @param {number|Array<number>} [opts.alpha] - Known noise variance, replacing the constructor's
   * @returns {this}
   */
  fit(X, y = null, opts = {}) {
    // Handle declarative input
    let dataX, dataY, specAlpha;
    if (X && typeof X === 'object' && !Array.isArray(X) && (X.data || X.X)) {
      const prepared = prepareXY({
        X: X.X || X.columns,
        y: X.y,
        data: X.data,
        omit_missing: X.omit_missing !== undefined ? X.omit_missing : true
      });
      dataX = prepared.X;
      dataY = prepared.y;
      specAlpha = X.alpha;
    } else {
      dataX = X;
      dataY = y;
    }

    const alphaOpt = opts.alpha ?? opts.noiseLevel ?? specAlpha;
    if (alphaOpt !== undefined) this.alpha = alphaOpt;

    // Convert to matrix
    this._XTrain = toMatrix(dataX);
    const yRaw = Array.isArray(dataY) ? [...dataY] : Array.from(dataY);

    // Standardize the target if requested; factorization below works on the
    // transformed y, and predict()/sample() invert the transform.
    if (this.normalizeY) {
      const m = yRaw.reduce((a, b) => a + b, 0) / yRaw.length;
      const v = yRaw.reduce((a, b) => a + (b - m) ** 2, 0) / yRaw.length;
      this._yMean = m;
      this._yStd = v > 0 ? Math.sqrt(v) : 1;
      this._yTrain = yRaw.map((val) => (val - this._yMean) / this._yStd);
    } else {
      this._yMean = 0;
      this._yStd = 1;
      this._yTrain = yRaw;
    }

    // Resolve the observation noise into per-point variances (or null when it
    // is a plain scalar). Must happen before _optimizeHypers(), so the
    // optimizer scores candidate kernels under the very same K + noise that
    // _refit() will factorize below.
    this._alphaDiag = buildAlphaDiag(this.alpha, this._yTrain.length);

    // Optionally tune hyperparameters by maximizing the log marginal likelihood.
    if (this.optimize) {
      this._optimizeHypers();
    }

    // Factorize with the final hyperparameters. The log marginal likelihood
    // is read off the factor just computed — recomputing it via _negLogML()
    // would rebuild the kernel matrix and redo the O(n³) Cholesky for the
    // exact same numbers, doubling every fit.
    this._refit();
    this.logMarginalLikelihood_ = this._logMLFromFactor();

    this.fitted = true;
    return this;
  }

  /**
   * Add the observation noise to the diagonal of a signal-kernel matrix in
   * place: the scalar `alpha` everywhere, or `alpha[i]` per row when a
   * per-observation noise vector was supplied. Every place that forms K + noise
   * — the fit factorization and both likelihood paths — goes through here, so
   * the optimizer can never tune the kernel under a different noise model than
   * the final fit uses. @private
   * @param {Matrix} K - signal kernel matrix, mutated
   * @returns {Matrix} the same matrix
   */
  _addNoise(K) {
    const diag = this._alphaDiag;
    for (let i = 0; i < K.rows; i++) {
      K.set(i, i, K.get(i, i) + (diag === null ? this.alpha : diag[i]));
    }
    return K;
  }

  /**
   * Compute K + noise, its Cholesky factor, and the solve vector α = K⁻¹y.
   * Uses the current kernel hyperparameters and noise. @private
   */
  _refit() {
    this._predictAD = null; // built lazily by predictGradient, against the factor below
    const K = this._addNoise(this.kernel.call(this._XTrain));
    try {
      this._L = cholesky(K);
    } catch (error) {
      throw new Error(`Failed to fit GP: ${error.message}. Try increasing alpha.`);
    }
    this._alphaVector = choleskySolve(this._L, this._yTrain);
    return this;
  }

  /**
   * Log marginal likelihood of the training data at the current
   * hyperparameters (after `fit`), `log p(y | X)`.
   * @returns {number}
   */
  logMarginalLikelihood() {
    if (!this._XTrain) {
      throw new Error("logMarginalLikelihood() requires training data; call fit() first.");
    }
    return -this._negLogML();
  }

  /**
   * Log marginal likelihood computed from the cached Cholesky factor and
   * solve vector left by _refit(): -½ yᵀα - Σ log Lᵢᵢ - n/2 log(2π).
   * Identical to -_negLogML() but with no kernel rebuild or refactorization.
   * @private
   */
  _logMLFromFactor() {
    const n = this._L.rows;
    let yAlpha = 0;
    for (let i = 0; i < n; i++) yAlpha += this._yTrain[i] * this._alphaVector[i];
    let logDet = 0; // ½ log|K| = Σ log L_ii
    for (let i = 0; i < n; i++) logDet += Math.log(this._L.get(i, i));
    return -0.5 * yAlpha - logDet - 0.5 * n * Math.log(2 * Math.PI);
  }

  /**
   * Negative log marginal likelihood for the current kernel + alpha.
   * Returns a large finite penalty if K is not positive definite. @private
   */
  _negLogML() {
    const K = this._addNoise(this.kernel.call(this._XTrain));
    const n = K.rows;
    let L;
    try {
      L = cholesky(K);
    } catch {
      return 1e12; // not PD under these hypers -> heavy penalty
    }
    const alphaVec = choleskySolve(L, this._yTrain);
    let yAlpha = 0;
    for (let i = 0; i < n; i++) yAlpha += this._yTrain[i] * alphaVec[i];
    let logDet = 0; // ½ log|K| = Σ log L_ii
    for (let i = 0; i < n; i++) logDet += Math.log(L.get(i, i));
    const logML = -0.5 * yAlpha - logDet - 0.5 * n * Math.log(2 * Math.PI);
    return -logML;
  }

  /**
   * Decompose the kernel for the analytic-gradient path, in the exact order
   * collectHypers() visits it, or null if it has no closed form here. Eligible:
   * a Matérn with ν ∈ {1.5, 2.5, ∞}, on its own or summed with a WhiteKernel
   * (learning the noise level is the common reason to optimize at all, and
   * dropping that case to the derivative-free search would cost the fast path
   * exactly where it matters most). Order is preserved rather than assumed, so
   * `White + Matérn` stays analytic too. @private
   * @returns {Array<{kind:'matern'|'white', kernel:Kernel}>|null}
   */
  _analyticParts() {
    // ARD by block is not in the hand-derived gradient; it goes through the
    // autodiff path, which reads the block map. Without this guard the
    // analytic path indexed lengthScale by dimension, found undefined past the
    // block count, and handed the optimizer NaN, which stopped it at the
    // initial values without a word.
    const ok = (k) => k instanceof Matern && [1.5, 2.5, Infinity].includes(k.nu) && !k.blocks;
    const k = this.kernel;
    if (ok(k)) return [{ kind: "matern", kernel: k }];
    if (!(k instanceof SumKernel)) return null;
    const parts = [];
    for (const child of k.kernels) {
      if (ok(child)) parts.push({ kind: "matern", kernel: child });
      else if (child instanceof WhiteKernel) parts.push({ kind: "white", kernel: child });
      else return null;
    }
    return parts.filter((p) => p.kind === "matern").length === 1 ? parts : null;
  }

  /**
   * Negative log marginal likelihood and its gradient w.r.t. log(hyperparameter)
   * for the kernels _analyticParts() accepts, in the collectHypers order
   * — [length scales…, variance] for the Matérn, one slot per WhiteKernel,
   * interleaved as the kernel itself orders them. `alpha` never appears: it is
   * fixed noise, not a hyperparameter. Uses the exact identity
   * ∂/∂θ(−log p) = ½·tr((K⁻¹ − ααᵀ)·∂K/∂θ): one Cholesky + one inverse gives
   * every partial, so a gradient step costs ~one likelihood evaluation instead
   * of the 2·(#hypers) the derivative-free search spends. `logVals` are applied
   * to `hypers` first. @private
   * @returns {{loss:number, gradient:number[]}}
   */
  _negLogMLGrad(logVals, hypers) {
    hypers.forEach((h, i) => h.set(clampHyper(h, Math.exp(logVals[i]))));
    const parts = this._analyticParts();
    const k = parts.find((p) => p.kind === "matern").kernel;
    const whites = parts.filter((p) => p.kind === "white").map((p) => p.kernel);
    const v = k.variance;
    const nu = k.nu;
    const l = k.lengthScale;
    const isArr = Array.isArray(l);
    const X = this._XTrain.to2DArray();
    const y = this._yTrain;
    const n = X.length;
    const D = X[0].length;

    // Ksig is the Matérn term ALONE: the variance gradient differentiates that
    // term, so a white component must not be folded into it. Noise — fixed
    // `alpha` plus every WhiteKernel level — goes on the diagonal separately.
    const Ksig = k.call(this._XTrain);
    const Kmat = this._addNoise(Ksig.clone());
    for (const w of whites) {
      for (let i = 0; i < n; i++) Kmat.set(i, i, Kmat.get(i, i) + w.noiseLevel);
    }
    let L;
    try { L = cholesky(Kmat); } catch { return { loss: 1e12, gradient: logVals.map(() => 0) }; }

    const alphaVec = choleskySolve(L, y);
    // K⁻¹ by solving against the whole identity in a single triangular walk.
    const I = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
    const Kinv = choleskySolve(L, I);
    // M = K⁻¹ − ααᵀ.
    const M = new Array(n);
    for (let i = 0; i < n; i++) {
      M[i] = new Array(n);
      for (let j = 0; j < n; j++) M[i][j] = Kinv[i][j] - alphaVec[i] * alphaVec[j];
    }

    let yAlpha = 0;
    for (let i = 0; i < n; i++) yAlpha += y[i] * alphaVec[i];
    let logDet = 0;
    for (let i = 0; i < n; i++) logDet += Math.log(L.get(i, i));
    const loss = 0.5 * yAlpha + logDet + 0.5 * n * Math.log(2 * Math.PI);

    // Gradients. ∂k_ij/∂l_d = F·δ_d²/l_d³ with F depending on ν; ∂k/∂v = k/v
    // (so ∂/∂log v cancels v); ∂K/∂noiseLevel = I → ∂/∂log noiseLevel
    // = noiseLevel·½·tr(M).
    const gLlog = isArr ? new Array(l.length).fill(0) : [0];
    let gVarLog = 0;
    for (let i = 0; i < n; i++) {
      gVarLog += 0.5 * M[i][i] * Ksig.get(i, i);
      for (let j = i + 1; j < n; j++) {
        const w = 2 * M[i][j]; // symmetric off-diagonal counted once
        gVarLog += 0.5 * w * Ksig.get(i, j);
        let scaledSq = 0;
        for (let d = 0; d < D; d++) { const ld = isArr ? l[d] : l; const del = (X[i][d] - X[j][d]) / ld; scaledSq += del * del; }
        if (scaledSq === 0) continue;
        let F;
        if (nu === Infinity) F = v * Math.exp(-scaledSq / 2);
        else {
          const sc = Math.sqrt(2 * nu) * Math.sqrt(scaledSq);
          const es = Math.exp(-sc);
          F = nu === 1.5 ? 3 * v * es : (5 / 3) * v * (1 + sc) * es;
        }
        const hwF = 0.5 * w * F;
        if (isArr) {
          for (let d = 0; d < l.length; d++) { const del = X[i][d] - X[j][d]; gLlog[d] += hwF * (del * del) / (l[d] * l[d] * l[d]); }
        } else {
          let acc = 0; for (let d = 0; d < D; d++) { const del = X[i][d] - X[j][d]; acc += del * del; }
          gLlog[0] += hwF * acc / (l * l * l);
        }
      }
    }
    // chain length-scale grads to log space (× l).
    if (isArr) for (let d = 0; d < l.length; d++) gLlog[d] *= l[d];
    else gLlog[0] *= l;

    let trM = 0;
    if (whites.length) for (let i = 0; i < n; i++) trM += M[i][i];
    // Emit slots in kernel order so they line up with collectHypers().
    const gradient = [];
    for (const part of parts) {
      if (part.kind === "matern") gradient.push(...gLlog, gVarLog);
      else gradient.push(0.5 * trM * part.kernel.noiseLevel);
    }
    return { loss, gradient };
  }

  /**
   * Negative log marginal likelihood and its gradient w.r.t. log-hyperparameters,
   * by reverse-mode autodiff over a kernel matrix rebuilt in @tangent.to/grad
   * ops.
   *
   * This is what closes the gap the hand-derived {@link _negLogMLGrad} left.
   * That one covers the Matérn family only; every other kernel used to fall
   * back to a derivative-free coordinate search, which stops early at a
   * markedly worse optimum — the quality of a fit depended on which kernel you
   * happened to choose. Here the same six lines serve every kernel
   * {@link supportsAutodiff} accepts.
   *
   * Differentiating with respect to LOG hyperparameters directly, rather than
   * differentiating in the raw parameters and chaining by hand, is what makes
   * it short: the exp() is on the tape.
   *
   * `alpha` stays out of it — it is fixed, known noise, never a hyperparameter
   * (a learnable noise level belongs in a WhiteKernel, which this does cover).
   *
   * @private
   * @param {number[]} logVals - log hyperparameters, collectHypers order
   * @param {Array<Object>} hypers - accessors, applied before evaluating
   * @param {Object} consts - from kernelConstants(X), reused across steps
   * @returns {{loss: number, gradient: number[]}}
   */
  _negLogMLGradAD(logVals, hypers, consts) {
    hypers.forEach((h, i) => h.set(clampHyper(h, Math.exp(logVals[i]))));
    const y = this._yTrain;
    const n = y.length;
    const noise = this._alphaDiag === null ? this.alpha : this._alphaDiag;

    const build = (logTheta) => {
      const { K } = kernelMatrixAD(this.kernel, consts, gExp(logTheta), 0);
      const Kn = addDiag(K, noise);
      // ONE factorization for both halves. Writing this as
      // solvePSD(Kn, y) + logdetPSD(Kn) would be shorter and would factorize
      // Kn twice — and the Cholesky adjoint is itself O(n³), so the second one
      // costs as much again on the way back. With b = L⁻¹y:
      //   yᵀK⁻¹y = bᵀb   and   log|K| = 2·Σ log Lᵢᵢ
      const L = gCholesky(Kn);
      const b = triangularSolve(L, y, { lower: true });
      // ½ bᵀb + Σ log Lᵢᵢ; the n/2·log(2π) term is constant in θ.
      return add(mul(0.5, dot(b, b)), gSum(gLog(diagPart(L))));
    };

    let out;
    try {
      out = valueAndGrad(build)(logVals);
    } catch {
      // K left the positive-definite cone under these hyperparameters. Same
      // heavy penalty the likelihood path reports, with a zero gradient so the
      // line search backs off instead of chasing a meaningless direction.
      return { loss: 1e12, gradient: logVals.map(() => 0) };
    }
    const loss = out.value + 0.5 * n * Math.log(2 * Math.PI);
    if (!Number.isFinite(loss)) {
      return { loss: 1e12, gradient: logVals.map(() => 0) };
    }
    return { loss, gradient: out.gradient };
  }

  /**
   * Maximize the log marginal likelihood over the kernel's hyperparameters:
   * length scale(s), variance, and the `noiseLevel` of any WhiteKernel term.
   *
   * `alpha` is NOT among them. It is noise the caller declares as known, so
   * tuning it would silently reinterpret the variances they supplied; a noise
   * level to be *estimated* belongs in the kernel, as a WhiteKernel. sklearn
   * draws the line the same way.
   *
   * For a Matérn kernel (ν ∈ {1.5, 2.5, ∞}), optionally plus a WhiteKernel, it
   * uses analytic gradients + L-BFGS (fast); otherwise a derivative-free
   * log-space pattern search. Random restarts in both cases. @private
   */
  _optimizeHypers() {
    const hypers = collectHypers(this.kernel);
    if (hypers.length === 0) return;

    const analytic = this._analyticParts() !== null;
    // Everything the specialized Matérn path does not cover, but autodiff can.
    // Only what neither reaches falls through to the derivative-free search.
    const autodiff = !analytic && supportsAutodiff(this.kernel);
    const consts = autodiff ? kernelConstants(this._XTrain.to2DArray()) : null;
    const initial = hypers.map((h) => h.get());
    const evalNeg = () => this._negLogML();
    const rng = mulberry32(this._seed);

    let bestVals = initial.slice();
    let bestF = evalNeg();

    for (let r = 0; r <= this.nRestarts; r++) {
      if (r === 0) {
        hypers.forEach((h, i) => h.set(initial[i]));
      } else {
        // Random restart: perturb each hyperparameter in log-space.
        hypers.forEach((h, i) => {
          const factor = Math.exp((rng() * 2 - 1) * 2.0); // ×[e⁻², e²]
          h.set(clampHyper(h, initial[i] * factor));
        });
      }
      let vals;
      if (analytic || autodiff) {
        const x0 = hypers.map((h) => Math.log(h.get()));
        const gradFn = analytic
          ? (x) => this._negLogMLGrad(x, hypers)
          : (x) => this._negLogMLGradAD(x, hypers, consts);
        // Bounds matter for any hyperparameter whose likelihood ridge is
        // unbounded — RationalQuadratic's alpha converges the kernel to an RBF
        // as it grows, so an exact gradient marches along it indefinitely.
        // Clamping the value is not enough: the optimizer does not see the
        // clamp and keeps pushing. @tangent.to/opt's MINUIT-style transform
        // reparameterizes into unbounded internal coordinates and chain-rules
        // the gradient, so the search itself cannot leave the box.
        // Everything here is already in log space, so the box is too.
        const bounded = hypers.some((h) => h.max !== undefined);
        let res;
        if (bounded) {
          const box = hypers.map((h) => [
            Math.log(h.min),
            h.max === undefined ? null : Math.log(h.max),
          ]);
          const T = makeBoundsTransform(box, x0.length);
          // Chain the gradient through the transform: d/d(internal) =
          // d/d(external) · d ext/d int. opt ships a wrapObjective helper that
          // does this, but not in the published 0.1.1, so it is spelled out.
          const inner = lbfgs(
            (xInt) => {
              const out = gradFn(T.toExternal(xInt));
              const d = T.dExtDInt(xInt);
              return { loss: out.loss, gradient: out.gradient.map((g, i) => g * d[i]) };
            },
            T.toInternal(x0),
            { maxIter: 100, tol: 1e-5 },
          );
          res = { x: T.toExternal(inner.x) };
        } else {
          res = lbfgs(gradFn, x0, { maxIter: 100, tol: 1e-5 });
        }
        hypers.forEach((h, i) => h.set(clampHyper(h, Math.exp(res.x[i]))));
        vals = hypers.map((h) => h.get());
      } else {
        ({ vals } = _patternSearch(hypers, evalNeg));
      }
      const f = evalNeg(); // score consistently via the plain likelihood
      if (f < bestF) { bestF = f; bestVals = vals; }
    }
    hypers.forEach((h, i) => h.set(bestVals[i]));
  }

  /**
   * Posterior mean at `X` (m × d), with standard deviations or covariance on request.
   * @param {number[][]} X
   * @param {Object} [opts]
   * @param {boolean} [opts.returnStd=false]
   * @param {boolean} [opts.returnCov=false] - The m × m posterior covariance
   * @returns {Array<number>|{mean: Array<number>, std?: Array<number>, covariance?: Array<Array<number>>}}
   *   The means, or `{ mean, std, covariance }` when either option is set
   */
  predict(X, opts = {}) {
    this._ensureFitted('predict');
    const { returnStd = false, returnCov = false } = opts;

    const XTest = toMatrix(X);
    const KStar = this.kernel.call(this._XTrain, XTest);

    // Compute mean: K* @ alpha (in standardized-y space), then back-transform.
    const mean = new Array(XTest.rows);
    for (let i = 0; i < XTest.rows; i++) {
      mean[i] = 0;
      for (let j = 0; j < this._XTrain.rows; j++) {
        mean[i] += KStar.get(j, i) * this._alphaVector[j];
      }
      mean[i] = mean[i] * this._yStd + this._yMean;
    }

    if (!returnStd && !returnCov) {
      return mean;
    }

    const result = { mean };

    if (returnCov) {
      const { covarianceMatrix, diag } = this._computePosteriorCovariance(XTest, KStar);
      if (returnStd) {
        // std scales with y; variance (diag) scales with y².
        result.std = diag.map(v => Math.sqrt(Math.max(0, v)) * this._yStd);
      }
      const s2 = this._yStd * this._yStd;
      result.covariance = covarianceMatrix.to2DArray().map(row => row.map(x => x * s2));
    } else {
      // std only: the posterior VARIANCE is the covariance diagonal, so skip
      // building the m×m test-kernel matrix and the O(m²·n) full-covariance
      // loop — O(m·n²) and O(m) memory instead, same numbers.
      const diag = this._posteriorVariance(XTest, KStar);
      result.std = diag.map(v => Math.sqrt(Math.max(0, v)) * this._yStd);
    }

    return result;
  }

  /**
   * Predictive mean and standard deviation at one input, with their gradients
   * with respect to that input (for gradient-based search over inputs).
   * Stationary kernels only: RBF, Matern, WhiteKernel, ConstantKernel and sums.
   *
   * @param {number[]} x - one input, length d
   * @returns {{mean: number, std: number, meanGradient: number[], stdGradient: number[]}}
   */
  predictGradient(x) {
    this._ensureFitted('predictGradient');
    if (!Array.isArray(x) || x.length !== this._XTrain.columns) {
      throw new Error(`predictGradient: expected one input of length ${this._XTrain.columns}`);
    }
    if (!this._predictAD) {
      if (!isStationary(this.kernel)) {
        throw new Error('predictGradient: needs a stationary kernel (RBF, Matern, WhiteKernel, ConstantKernel or a sum of them)');
      }
      const XTrain = this._XTrain.to2DArray();
      const L = this._L.to2DArray();
      const alpha = Array.from(this._alphaVector);
      const kss = this.kernel.compute(x, x); // constant for a stationary kernel
      const yStd = this._yStd;
      const yMean = this._yMean;
      const meanFn = compile((xv) => add(mul(dot(crossKernelAD(this.kernel, XTrain, xv), alpha), yStd), yMean));
      const stdFn = compile((xv) => {
        const k = crossKernelAD(this.kernel, XTrain, xv);
        const v = triangularSolve(L, k);
        // The clamp guards a variance that rounds negative at a training
        // point; its gradient is then zero, which is the honest answer there.
        return mul(gSqrt(maximum(gSub(kss, dot(v, v)), 1e-300)), yStd);
      });
      this._predictAD = { meanFn, stdFn };
    }
    const m = this._predictAD.meanFn(x);
    const s = this._predictAD.stdFn(x);
    return { mean: m.value, std: s.value, meanGradient: m.gradient, stdGradient: s.gradient };
  }

  /**
   * Draws from the posterior at `X`.
   * @param {number[][]} X
   * @param {number} [nSamples=1]
   * @param {number|null} [seed] - Seed; `Math.random` without one
   * @returns {number[][]} `nSamples` arrays, one value per row of `X`
   */
  sample(X, nSamples = 1, seed = null) {
    this._ensureFitted('sample');

    const rng = seed !== null ? mulberry32(seed) : Math.random;
    const XTest = toMatrix(X);
    const KStar = this.kernel.call(this._XTrain, XTest);

    // Mean of posterior
    const mean = new Array(XTest.rows);
    for (let i = 0; i < XTest.rows; i++) {
      mean[i] = 0;
      for (let j = 0; j < this._XTrain.rows; j++) {
        mean[i] += KStar.get(j, i) * this._alphaVector[j];
      }
    }

    const { covarianceMatrix } = this._computePosteriorCovariance(XTest, KStar);

    const samples = [];
    for (let s = 0; s < nSamples; s++) {
      samples.push(sampleMultivariateNormal(mean, covarianceMatrix, rng));
    }

    // Draws are in standardized-y space; back-transform to the original scale.
    if (this.normalizeY) {
      return samples.map((row) => row.map((v) => v * this._yStd + this._yMean));
    }
    return samples;
  }

  /**
   * Draws from the prior (the kernel alone, no fit needed) at `X`.
   * @param {number[][]} X
   * @param {number} [nSamples=1]
   * @param {number|null} [seed]
   * @returns {number[][]} `nSamples` arrays, one value per row of `X`
   */
  samplePrior(X, nSamples = 1, seed = null) {
    const rng = seed !== null ? mulberry32(seed) : Math.random;
    const XMatrix = toMatrix(X);
    const n = XMatrix.rows;
    
    // Compute kernel matrix
    const K = this.kernel.call(XMatrix);
    
    // Add small noise for numerical stability
    for (let i = 0; i < n; i++) {
      K.set(i, i, K.get(i, i) + 1e-10);
    }

    const mean = new Array(n).fill(0);
    
    const samples = [];
    for (let s = 0; s < nSamples; s++) {
      samples.push(sampleMultivariateNormal(mean, K, rng));
    }

    return samples;
  }

  /**
   * Posterior variance (the covariance diagonal only) at the test points:
   * diag[i] = k(xᵢ*, xᵢ*) − ‖L⁻¹ k*ᵢ‖², in standardized-y space. Exactly the
   * `diag` of _computePosteriorCovariance, without the off-diagonal work.
   * @private
   */
  _posteriorVariance(XTest, KStar) {
    const nTrain = this._XTrain.rows;
    const nTest = XTest.rows;
    const diag = new Array(nTest);
    const kStarColumn = new Array(nTrain);

    for (let col = 0; col < nTest; col++) {
      for (let row = 0; row < nTrain; row++) {
        kStarColumn[row] = KStar.get(row, col);
      }
      const v = this._forwardSubstitution(this._L, kStarColumn);
      const x = XTest.getRow(col);
      let cov = this.kernel.compute(x, x);
      for (let k = 0; k < nTrain; k++) {
        cov -= v[k] * v[k];
      }
      diag[col] = cov;
    }

    return diag;
  }

  _computePosteriorCovariance(XTest, KStar) {
    const nTrain = this._XTrain.rows;
    const nTest = XTest.rows;

    // Solve L @ V = K*
    const V = new Array(nTrain);
    for (let i = 0; i < nTrain; i++) {
      V[i] = new Array(nTest).fill(0);
    }

    for (let col = 0; col < nTest; col++) {
      const kStarColumn = new Array(nTrain);
      for (let row = 0; row < nTrain; row++) {
        kStarColumn[row] = KStar.get(row, col);
      }
      const solved = this._forwardSubstitution(this._L, kStarColumn);
      for (let row = 0; row < nTrain; row++) {
        V[row][col] = solved[row];
      }
    }

    const covarianceMatrix = this.kernel.call(XTest);
    const diag = new Array(nTest);

    for (let i = 0; i < nTest; i++) {
      for (let j = 0; j <= i; j++) {
        let cov = covarianceMatrix.get(i, j);
        for (let k = 0; k < nTrain; k++) {
          cov -= V[k][i] * V[k][j];
        }
        covarianceMatrix.set(i, j, cov);
        if (i !== j) {
          covarianceMatrix.set(j, i, cov);
        }
        if (i === j) {
          diag[i] = cov;
        }
      }
    }

    return { covarianceMatrix, diag };
  }

  /**
   * Forward substitution alone: solve L v = b. The predictive variance needs
   * v = L⁻¹k* on its own (var = k** − vᵀv), not the full solve, and lina
   * exposes only the combined forward+back `choleskySolve`. @private
   */
  _forwardSubstitution(L, b) {
    const n = L.rows;
    const x = new Array(n);

    for (let i = 0; i < n; i++) {
      x[i] = b[i];
      for (let j = 0; j < i; j++) {
        x[i] -= L.get(i, j) * x[j];
      }
      x[i] /= L.get(i, i);
    }

    return x;
  }

  /** Serialize the kernel, settings and fitted state. @returns {Object} */
  toJSON() {
    return {
      type: 'GaussianProcessRegressor',
      kernel: {
        type: this.kernel.constructor.name,
        params: this.kernel.getParams()
      },
      // A typed-array alpha would stringify to {"0":…}, which reads back as a
      // scalar; emit a plain array so the noise vector survives the round trip.
      alpha: isAlphaVector(this.alpha) ? Array.from(this.alpha) : this.alpha,
      normalizeY: this.normalizeY,
      yMean: this._yMean,
      yStd: this._yStd,
      fitted: this.fitted,
      XTrain: this._XTrain ? this._XTrain.to2DArray() : null,
      yTrain: this._yTrain,
      L: this._L ? this._L.to2DArray() : null,
      alphaVector: this._alphaVector,
      optimize: this.optimize,
      nRestarts: this.nRestarts,
      randomState: this._seed,
      logMarginalLikelihood: this.logMarginalLikelihood_
    };
  }

  /**
   * Rebuild a regressor from `toJSON()` output, with any of ds's kernels
   * (sums included); a custom `Kernel` subclass cannot be rebuilt.
   * @param {Object} json
   * @returns {GaussianProcessRegressor}
   */
  static fromJSON(json) {
    return withoutOptionCheck(() => {
      const kernel = kernelFromJSON(json.kernel);

      const gp = new GaussianProcessRegressor({
        kernel,
        alpha: json.alpha,
        normalizeY: json.normalizeY,
        optimize: json.optimize,
        nRestarts: json.nRestarts,
        randomState: json.randomState,
    });
    gp._yMean = json.yMean ?? 0;
    gp._yStd = json.yStd ?? 1;
    gp.logMarginalLikelihood_ = json.logMarginalLikelihood ?? null;

    if (json.fitted) {
      gp._XTrain = toMatrix(json.XTrain);
      gp._yTrain = json.yTrain;
      gp._L = toMatrix(json.L);
      gp._alphaVector = json.alphaVector;
      // predict()/sample() need only _L and _alphaVector, but restoring the
      // noise vector keeps a re-fit of the deserialized model consistent.
      gp._alphaDiag = buildAlphaDiag(gp.alpha, gp._yTrain.length);
      gp.fitted = true;
    }

    return gp;
  
    });
  }
}

registerSerializable({ GaussianProcessRegressor });
