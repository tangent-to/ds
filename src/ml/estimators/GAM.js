/**
 * Generalized additive models (regression and classification) with
 * penalized regression splines, fitted as R's mgcv (1.9) fits
 * `gam(y ~ s(x1, bs = "cr", k) + ... + z1 + ...)`:
 *
 * - bases 'cr' (cubic regression spline, the default), 'ps' (P-spline) and
 *   'bs' (B-spline), built as mgcv builds them, centred by its sum-to-zero
 *   constraint and with its penalty scaling;
 * - smoothing parameters fixed (`lambda`, mgcv's `sp`), or estimated by GCV
 *   (UBRE for the binomial, mgcv's "GCV.Cp") or REML;
 * - Gaussian regression, binomial (logit) and multinomial (mgcv's multinom)
 *   classification;
 * - mgcv's inference: edf, Bayesian covariance Vp, Wood (2013) smooth-term
 *   p-values, R-sq.(adj), deviance explained, standard errors of predictions.
 */

import { Classifier, Regressor } from '../../core/estimators/estimator.js';
import { prepareX, prepareXY } from '../../core/table.js';
import { special } from '@tangent.to/proba';
import { buildSmooth } from '../splines.js';
import { fitGAMModel, fitMultinomialGAM, gamInference, multinomialInference, preparePenalties } from '../gam_utils.js';

function toNumericMatrix(X) {
  return X.map((row, i) => {
    if (Array.isArray(row)) return row.map(Number);
    // A plain object row (e.g. { x1, x2 }) would silently become [NaN] via
    // Number(object), collapsing every row to a single NaN "feature". Catch it
    // with an actionable message instead of fitting a degenerate model.
    if (row !== null && typeof row === 'object') {
      throw new Error(
        `GAM fit(X, y): X must be a 2D array of numbers, but row ${i} is an object ` +
          `(keys: ${Object.keys(row).join(', ')}). For row-object/table input, use the ` +
          `declarative form: fit({ data, X: ['col1', 'col2'], y: 'target' }).`,
      );
    }
    return [Number(row)];
  });
}

function prepareDataset(X, y) {
  if (X && typeof X === 'object' && !Array.isArray(X) && (X.data || X.X || X.columns)) {
    const prepared = prepareXY({
      X: X.X || X.columns,
      y: X.y,
      data: X.data,
      omit_missing: X.omit_missing !== undefined ? X.omit_missing : true,
      encoders: X.encoders, // Pass encoders so prepareXY can encode categorical y values
    });
    return {
      X: toNumericMatrix(prepared.X),
      y: Array.isArray(prepared.y) ? prepared.y.slice() : Array.from(prepared.y),
      columns: prepared.columnsX,
      encoders: prepared.encoders,
    };
  }
  return {
    X: toNumericMatrix(X),
    y: Array.isArray(y) ? y.slice() : Array.from(y),
    columns: null,
    encoders: null,
  };
}

function preparePredictInput(X, columns) {
  if (X && typeof X === 'object' && !Array.isArray(X) && (X.data || X.X || X.columns)) {
    const prepared = prepareX({
      columns: X.X || X.columns || columns,
      data: X.data,
      omit_missing: X.omit_missing !== undefined ? X.omit_missing : true,
    });
    return toNumericMatrix(prepared.X);
  }
  return toNumericMatrix(X);
}

const perFeature = (value, j, name) => {
  if (Array.isArray(value)) {
    if (value[j] === undefined) throw new Error(`GAM: ${name} has no entry for feature ${j}`);
    return value[j];
  }
  return value;
};

// Options of the former grid search over lambda, now ignored
const REMOVED_OPTIONS = ['lambdaMin', 'lambdaMax', 'nSteps'];
function warnRemoved(estimator, opts) {
  const used = REMOVED_OPTIONS.filter((k) => opts[k] !== undefined);
  if (used.length) {
    estimator._addWarning('deprecation', `GAM: ${used.join(', ')} ${used.length > 1 ? 'are' : 'is'} ignored: ` +
      'the smoothing parameters are found by Newton on GCV/REML, as mgcv');
  }
}

function normalizeMethod(method) {
  if (method === null || method === undefined) return null;
  const m = String(method).toUpperCase();
  if (m === 'GCV' || m === 'GCV.CP' || m === 'UBRE') return 'GCV';
  if (m === 'REML') return 'REML';
  throw new Error(`GAM: unknown smoothMethod '${method}' (use 'GCV', 'REML' or null)`);
}

class GAMBase {
  constructor({
    nSplines = 4, // basis dimension k per smooth (mgcv's k), a number or one per feature
    basis = 'cr', // 'cr', 'ps' or 'bs' (mgcv's bs), a string or one per feature
    smoothMethod = null, // 'GCV' (GCV / UBRE), 'REML', or null (unpenalized unless lambda is set)
    lambda = null, // fixed smoothing parameters (mgcv's sp): a number or one per smooth
    penaltyOrder = 2, // 'ps': difference order; 'bs': derivative order; 'cr': 2 only
    knotPlacement = 'quantile', // 'cr' knots: 'quantile' (mgcv) or 'uniform'
    linear = [], // features entered as linear (parametric) terms: indices or column names
    task = 'regression',
    maxIter = 100,
    tol = 1e-11,
  } = {}) {
    if (basis === 'tp' || (Array.isArray(basis) && basis.includes('tp'))) {
      throw new Error(
        "GAM: basis 'tp' is no longer available. ds's 'tp' was a truncated power basis, " +
          "not mgcv's thin-plate spline; use 'cr' (the default), 'ps' or 'bs'.",
      );
    }
    this.nSplines = nSplines;
    this.basis = basis;
    this.smoothMethod = normalizeMethod(smoothMethod);
    this.lambda = lambda;
    this.penaltyOrder = penaltyOrder;
    this.knotPlacement = knotPlacement;
    this.linear = linear;
    this.task = task;
    this.maxIter = maxIter;
    this.tol = tol;

    this.terms = null;
    this.smooths = null;
    this.columns = null;
    this.coef = null;
    this.sp = null;
    this.edf = null; // total effective degrees of freedom (trace of F)
    this.smoothEDFs = null;
    this.smoothPValues = null;
    this.covMatrix = null; // Bayesian posterior covariance Vp
    this.rss = null;
    this.r2 = null;
    this.n = null;
  }

  _isLinear(j) {
    const name = this.columns ? this.columns[j] : null;
    return this.linear.some((l) => l === j || (name !== null && l === name));
  }

  _buildTerms(X) {
    const p = X[0].length;
    const terms = [{ type: 'intercept', name: '(Intercept)', start: 0, size: 1 }];
    const linear = [];
    const smoothFeatures = [];
    for (let j = 0; j < p; j++) (this._isLinear(j) ? linear : smoothFeatures).push(j);
    const fixed = this.smoothMethod === null && this.lambda === null;
    let col = 1;
    for (const j of linear) {
      terms.push({ type: 'linear', name: this.columns ? this.columns[j] : `x${j}`, variable: j, start: col, size: 1 });
      col++;
    }
    const smooths = [];
    smoothFeatures.forEach((j) => {
      const label = this.columns ? this.columns[j] : `x${j}`;
      const sm = buildSmooth(X.map((row) => row[j]), {
        name: `s(${label})`,
        basis: perFeature(this.basis, j, 'basis'),
        k: perFeature(this.nSplines, j, 'nSplines'),
        penaltyOrder: perFeature(this.penaltyOrder, j, 'penaltyOrder'),
        knotPlacement: perFeature(this.knotPlacement, j, 'knotPlacement'),
        fixed,
      });
      sm.variable = j;
      sm.start = col;
      terms.push({ type: 'smooth', name: sm.name, variable: j, start: col, size: sm.X[0].length });
      col += sm.X[0].length;
      smooths.push(sm);
    });
    this.terms = terms;
    this.smooths = smooths;
    this.p = col;
  }

  _designMatrix(X) {
    const n = X.length;
    const design = Array.from({ length: n }, () => new Array(this.p).fill(0));
    for (const term of this.terms) {
      if (term.type === 'intercept') for (let i = 0; i < n; i++) design[i][0] = 1;
      else if (term.type === 'linear') for (let i = 0; i < n; i++) design[i][term.start] = X[i][term.variable];
    }
    for (const sm of this.smooths) {
      const rows = sm.design(X.map((row) => row[sm.variable]));
      for (let i = 0; i < n; i++) for (let c = 0; c < rows[i].length; c++) design[i][sm.start + c] = rows[i][c];
    }
    return design;
  }

  /** Coefficient names as mgcv's: (Intercept), linear terms, s(x).1, s(x).2, ... */
  _coefNames() {
    const names = [];
    for (const term of this.terms) {
      if (term.type !== 'smooth') names.push(term.name);
      else for (let i = 1; i <= term.size; i++) names.push(`${term.name}.${i}`);
    }
    return names;
  }

  _penalties() {
    if (this.smoothMethod === null && this.lambda === null) return [];
    return preparePenalties(this.smooths.map((sm) => ({ start: sm.start, S: sm.S, rank: sm.rank })));
  }

  _fixedSp(m) {
    if (this.lambda === null) return null;
    const sp = Array.isArray(this.lambda) ? this.lambda.slice() : new Array(m).fill(this.lambda);
    if (sp.length !== m) throw new Error(`GAM: lambda has ${sp.length} values for ${m} smooth terms`);
    if (sp.some((v) => !(v >= 0))) throw new Error('GAM: lambda must be >= 0');
    return sp;
  }

  _model(X, y, family) {
    this.n = X.length;
    this._buildTerms(X);
    const design = this._designMatrix(X);
    const penalties = this._penalties();
    const rankSum = penalties.reduce((a, pen) => a + pen.rank, 0);
    return {
      X: design,
      y,
      family,
      penalties,
      terms: this.terms,
      p: this.p,
      n: this.n,
      Mp: this.p - rankSum,
      maxIter: this.maxIter,
    };
  }

  _storeInference(model, result, inf) {
    this.coef = result.fit.beta;
    this.coefNames = this._coefNames();
    this.converged = result.converged;
    this.optimizer = result.optim
      ? { iterations: result.optim.iterations, gradient: result.optim.gradient, converged: result.optim.converged }
      : null;
    this.sp = model.penalties.length ? result.sp.slice() : null;
    this.criterion = result.score === null ? null : { method: this.smoothMethod, score: result.score };
    this.edf = inf.totalEdf;
    this.edfPerCoef = inf.edf;
    this.smoothEDFs = inf.smooths.map((s) => s.edf);
    this.smoothRefDF = inf.smooths.map((s) => s.refDf);
    this.smoothStats = inf.smooths.map((s) => s.statistic);
    this.smoothPValues = inf.smooths.map((s) => s.pValue);
    this.covMatrix = inf.Vp;
    this.scale = inf.scale;
    this.residualDf = inf.residualDf;
    this.deviance = inf.deviance;
    this.nullDeviance = inf.nullDeviance;
    this.devExplained = inf.devExplained;
    this.adjR2 = inf.rSqAdj;
    this.inference = inf;
    this.fittedValues = result.fit.mu;
    this.linearPredictors = result.fit.eta;
  }

  _summaryTerms(statName) {
    const inf = this.inference;
    return {
      parametricTerms: inf.parametric.map((t) => ({
        term: t.term,
        estimate: t.estimate,
        se: t.se,
        [statName]: t.statistic,
        pValue: t.pValue,
      })),
      smoothTerms: inf.smooths.map((s, i) => ({
        term: s.term,
        edf: s.edf,
        refDf: s.refDf,
        [this.task === 'regression' ? 'F' : 'chiSq']: s.statistic,
        pValue: s.pValue,
        sp: this.sp ? this.sp[i] : null,
        nBasis: this.smooths[s.smoothIndex ?? i].k,
        basis: this.smooths[s.smoothIndex ?? i].basis,
      })),
    };
  }
}

function normalQuantile(p) {
  return special.normalQuantile(p);
}

/**
 * Generalized additive regression model (Gaussian, identity link), fitted as
 * mgcv's `gam(y ~ s(x1, bs = "cr", k) + ...)`: same bases, coefficients,
 * smoothing parameters (GCV or REML), edf, Bayesian covariance Vp and
 * smooth-term p-values (Wood 2013).
 *
 * @example
 * const gam = new GAMRegressor({ nSplines: 10, smoothMethod: 'REML' });
 * gam.fit({ data, X: ['x1', 'x2'], y: 'y' });
 * gam.summary().smoothTerms; // edf, refDf, F, pValue per smooth
 */
export class GAMRegressor extends Regressor {
  /**
   * @param {Object} [opts]
   * @param {number|Array<number>} [opts.nSplines] - Basis dimension k of each smooth, mgcv's
   *   `k` (default 4; one smooth then has k - 1 coefficients, after centring). One value or one per feature.
   * @param {string|Array<string>} [opts.basis] - 'cr' (cubic regression spline, default), 'ps'
   *   (P-spline) or 'bs' (B-spline), as mgcv's `bs`.
   * @param {string|null} [opts.smoothMethod] - 'GCV' (GCV, UBRE for the binomial: mgcv's
   *   "GCV.Cp"), 'REML', or null for unpenalized smooths (mgcv's `fx = TRUE`; default).
   * @param {number|Array<number>|null} [opts.lambda] - Fixed smoothing parameters, mgcv's `sp`
   *   (penalties scaled as mgcv's), one value or one per smooth; overrides smoothMethod.
   * @param {number} [opts.penaltyOrder] - 'ps': difference order; 'bs': derivative order (default 2).
   * @param {string} [opts.knotPlacement] - 'cr' knots: 'quantile' (mgcv's, default) or 'uniform'.
   * @param {Array<number|string>} [opts.linear] - Features entered as linear (parametric) terms,
   *   by index or column name, as `y ~ z + s(x)`.
   * @param {number} [opts.maxIter] - Maximum P-IRLS / Newton iterations of a classifier fit (default 100).
   */
  constructor(opts = {}) {
    super(opts);
    this.gam = new GAMBase({ ...opts, task: 'regression' });
    warnRemoved(this, opts);
  }

  /**
   * Fit the additive regression model on training data, as mgcv's
   * `gam(y ~ s(x1) + ..., family = gaussian)`.
   * @param {Array<Array<number>>|Object} X - Feature matrix (n samples × p features), or a declarative options object ({ data, X/columns, y, ... }).
   * @param {Array<number>} [y] - Continuous target values; omitted when using the declarative form.
   * @returns {this} The fitted estimator (for chaining).
   */
  fit(X, y = null) {
    const prepared = prepareDataset(X, y);
    const g = this.gam;
    g.columns = prepared.columns;
    const yy = prepared.y.map(Number);
    const model = g._model(prepared.X, yy, 'gaussian');
    const result = fitGAMModel(model, {
      method: g.lambda === null ? g.smoothMethod : null,
      sp: g._fixedSp(model.penalties.length),
    });
    const inf = gamInference(model, result.fit);
    g._storeInference(model, result, inf);
    g.rss = inf.deviance;
    g.r2 = inf.devExplained; // 1 - RSS/TSS
    if (!g.converged) this._addWarning('convergence', 'GAMRegressor: the smoothing-parameter search did not converge');
    this.fitted = true;
    return this;
  }

  /**
   * Predict continuous target values for each sample.
   * @param {Array<Array<number>>|Object} X - Feature matrix, or a declarative options object ({ data, X/columns, ... }).
   * @returns {Array<number>} Predicted values (one per sample).
   */
  predict(X) {
    this._ensureFitted('predict');
    const data = preparePredictInput(X, this.gam.columns);
    const design = this.gam._designMatrix(data);
    return design.map((row) => row.reduce((s, v, j) => s + v * this.gam.coef[j], 0));
  }

  /**
   * Predictions with standard errors from the Bayesian covariance Vp (as
   * mgcv's `predict.gam(se.fit = TRUE)`) and normal confidence bands.
   * @param {Array} X - Input data
   * @param {number} level - Confidence level (default: 0.95)
   * @returns {Array<Object>} Array of { fitted, se, lower, upper } for each observation
   */
  predictWithInterval(X, level = 0.95) {
    this._ensureFitted('predict');
    const data = preparePredictInput(X, this.gam.columns);
    const design = this.gam._designMatrix(data);
    const V = this.gam.covMatrix;
    const z = normalQuantile((1 + level) / 2);
    return design.map((row) => {
      const fitted = row.reduce((s, v, j) => s + v * this.gam.coef[j], 0);
      let variance = 0;
      for (let i = 0; i < row.length; i++) {
        if (row[i] === 0) continue;
        for (let j = 0; j < row.length; j++) variance += row[i] * V[i][j] * row[j];
      }
      const se = Math.sqrt(Math.max(0, variance));
      return { fitted, se, lower: fitted - z * se, upper: fitted + z * se };
    });
  }

  /**
   * Summary as mgcv's summary.gam: parametric coefficients with t tests,
   * smooth terms with edf, Ref.df, F and p-value, R-sq.(adj), deviance
   * explained and the scale estimate.
   * @returns {Object} { parametricTerms, smoothTerms, sp, criterion, scale,
   *   residualStdError, rSquared, adjRSquared, devExplained, edf, residualDf, n, ... }
   */
  summary() {
    this._ensureFitted('summary');
    const g = this.gam;
    const inf = g.inference;
    const terms = g._summaryTerms('tValue');
    const intercept = terms.parametricTerms[0];
    return {
      call: g.smoothMethod
        ? `GAM fitted with penalized regression splines (${g.lambda === null ? g.smoothMethod : 'fixed lambda'})`
        : g.lambda === null
          ? 'GAM fitted with unpenalized regression splines'
          : 'GAM fitted with penalized regression splines (fixed lambda)',
      family: 'gaussian',
      link: 'identity',
      coefficients: {
        intercept: intercept.estimate,
        se: intercept.se,
        tValue: intercept.tValue,
        pValue: intercept.pValue,
      },
      ...terms,
      sp: g.sp,
      criterion: g.criterion,
      residualStdError: Math.sqrt(inf.scale),
      scale: inf.scale,
      rSquared: g.r2,
      adjRSquared: inf.rSqAdj,
      devExplained: inf.devExplained,
      edf: inf.totalEdf,
      residualDf: inf.residualDf,
      n: g.n,
    };
  }
}

/**
 * Generalized additive classifier: binomial (logit) for two classes, as
 * mgcv's `gam(..., family = binomial)`, and mgcv's multinomial logit
 * `multinom(K - 1)` for more, the first of the sorted classes as reference.
 * Smoothing parameters by UBRE ('GCV') or Laplace REML; mgcv fits multinom by
 * REML only, and so does ds.
 */
export class GAMClassifier extends Classifier {
  /**
   * @param {Object} [opts]
   * @param {number|Array<number>} [opts.nSplines] - Basis dimension k of each smooth, mgcv's
   *   `k` (default 4; one smooth then has k - 1 coefficients, after centring). One value or one per feature.
   * @param {string|Array<string>} [opts.basis] - 'cr' (cubic regression spline, default), 'ps'
   *   (P-spline) or 'bs' (B-spline), as mgcv's `bs`.
   * @param {string|null} [opts.smoothMethod] - 'GCV' (GCV, UBRE for the binomial: mgcv's
   *   "GCV.Cp"), 'REML', or null for unpenalized smooths (mgcv's `fx = TRUE`; default).
   * @param {number|Array<number>|null} [opts.lambda] - Fixed smoothing parameters, mgcv's `sp`
   *   (penalties scaled as mgcv's), one value or one per smooth; overrides smoothMethod.
   * @param {number} [opts.penaltyOrder] - 'ps': difference order; 'bs': derivative order (default 2).
   * @param {string} [opts.knotPlacement] - 'cr' knots: 'quantile' (mgcv's, default) or 'uniform'.
   * @param {Array<number|string>} [opts.linear] - Features entered as linear (parametric) terms,
   *   by index or column name, as `y ~ z + s(x)`.
   * @param {number} [opts.maxIter] - Maximum P-IRLS / Newton iterations of a classifier fit (default 100).
   */
  constructor(opts = {}) {
    super(opts);
    this.gam = new GAMBase({ ...opts, task: 'classification' });
    warnRemoved(this, opts);
  }

  /**
   * Fit the additive classification model: binomial (logit link) for two
   * classes, as mgcv's `gam(..., family = binomial)`; for K > 2 classes the
   * multinomial logit of mgcv's `multinom(K - 1)` with the first class as
   * reference, every smooth repeated in each of the K - 1 linear predictors.
   * @param {Array<Array<number>>|Object} X - Feature matrix (n samples × p features), or a declarative options object ({ data, X/columns, y, ... }).
   * @param {Array<number>|Array<string>} [y] - Class labels; omitted when using the declarative form.
   * @returns {this} The fitted estimator (for chaining).
   */
  fit(X, y = null) {
    const prepared = prepareDataset(X, y);
    this._extractLabelEncoder(prepared);
    // Classes in sorted order (code-point order for strings), as R's factor
    // levels: the first is the reference class, the second the binomial "1"
    const labels = this.labelEncoder_ ? this.labelEncoder_.inverseTransform(prepared.y) : prepared.y;
    const unique = Array.from(new Set(labels));
    const classes = unique.every((v) => typeof v === 'number')
      ? unique.sort((a, b) => a - b)
      : unique.sort((a, b) => (String(a) < String(b) ? -1 : String(a) > String(b) ? 1 : 0));
    const g = this.gam;
    g.classes = classes;
    g.K = classes.length;
    if (g.K < 2) throw new Error('GAMClassifier: y needs at least two classes');
    g.columns = prepared.columns;
    const index = new Map(classes.map((c, i) => [c, i]));
    const yIdx = labels.map((v) => index.get(v));
    g.y_train = prepared.y;
    g.X_train = prepared.X;
    if (g.K === 2) {
      const model = g._model(prepared.X, yIdx.map((v) => (v === 1 ? 1 : 0)), 'binomial');
      const result = fitGAMModel(model, {
        method: g.lambda === null ? g.smoothMethod : null,
        sp: g._fixedSp(model.penalties.length),
      });
      const inf = gamInference(model, result.fit);
      g._storeInference(model, result, inf);
      g.coef = [result.fit.beta];
    } else {
      const model = g._model(prepared.X, yIdx, 'multinomial');
      model.K = g.K - 1;
      const m = model.penalties.length;
      let sp = null;
      if (g.lambda !== null) {
        // one value, one per smooth (repeated for each linear predictor), or
        // one per smooth and linear predictor
        if (Array.isArray(g.lambda) && g.lambda.length === m * model.K && model.K > 1) sp = g.lambda.slice();
        else {
          const base = g._fixedSp(m);
          sp = [];
          for (let k = 0; k < model.K; k++) sp.push(...base);
        }
      }
      const result = fitMultinomialGAM(model, { method: g.lambda === null ? g.smoothMethod : null, sp });
      const inf = multinomialInference(model, result.fit);
      g._storeInference(model, result, inf);
      // mgcv fits multinom by REML only; 'GCV' falls back to it, as gam() does
      if (g.criterion) g.criterion.method = 'REML';
      g.coef = result.fit.betas;
      const names = g._coefNames();
      g.coefNames = result.fit.betas.flatMap((_, k) => (k === 0 ? names : names.map((nm) =>
        nm.startsWith('s(') ? nm.replace(/^s\(/, `s.${k}(`) : `${nm}.${k}`)));
      g.fittedValues = result.fit.pi;
    }
    if (!g.converged) {
      this._addWarning('convergence', 'GAMClassifier: the fit did not converge (P-IRLS or the smoothing-parameter search); separated classes are a common cause');
    }
    this.fitted = true;
    return this;
  }

  _linearPredictors(X) {
    const design = this.gam._designMatrix(X);
    return design.map((row) => this.gam.coef.map((b) => row.reduce((s, v, j) => s + v * b[j], 0)));
  }

  /**
   * Class probabilities for each sample.
   * @param {Array<Array<number>>|Object} X - Feature matrix, or a declarative options object.
   * @returns {Array<Object>} One { class: probability } object per sample.
   */
  predictProba(X) {
    this._ensureFitted('predict');
    const data = preparePredictInput(X, this.gam.columns);
    const etas = this._linearPredictors(data);
    const classes = this.gam.classes;
    return etas.map((eta) => {
      const full = [0, ...eta];
      const mx = Math.max(...full);
      const ex = full.map((e) => Math.exp(e - mx));
      const tot = ex.reduce((a, b) => a + b, 0);
      const out = {};
      classes.forEach((c, k) => {
        out[c] = ex[k] / tot;
      });
      return out;
    });
  }

  /**
   * Predict class labels for each sample.
   * @param {Array<Array<number>>|Object} X - Feature matrix, or a declarative options object ({ data, X/columns, ... }).
   * @returns {Array<number>|Array<string>} Predicted class labels (the highest-probability class per sample).
   */
  predict(X) {
    const probs = this.predictProba(X);
    return probs.map((probObj) => {
      let maxProb = -1;
      let maxClass = null;
      for (const [className, prob] of Object.entries(probObj)) {
        if (prob > maxProb) {
          maxProb = prob;
          maxClass = className;
        }
      }
      const numeric = this.gam.classes.find((c) => String(c) === maxClass);
      return numeric !== undefined ? numeric : maxClass;
    });
  }

  /**
   * Summary as mgcv's summary.gam for a binomial (or multinom) fit:
   * parametric coefficients with z tests, smooth terms with edf, Ref.df,
   * Chi.sq and p-value, deviance explained, plus training accuracy.
   * @returns {Object} { parametricTerms, smoothTerms, sp, criterion, adjRSquared,
   *   devExplained, deviance, edf, trainingAccuracy, perClassAccuracy, n, ... }
   */
  summary() {
    this._ensureFitted('summary');
    const g = this.gam;
    const inf = g.inference;
    const trainPredictions = this.predict(g.X_train);
    const trainActual = this._decodeLabels(g.y_train);
    const n = trainActual.length;
    let correct = 0;
    const counts = {};
    const hits = {};
    for (const c of g.classes) {
      counts[c] = 0;
      hits[c] = 0;
    }
    for (let i = 0; i < n; i++) {
      counts[trainActual[i]]++;
      if (trainPredictions[i] === trainActual[i]) {
        correct++;
        hits[trainActual[i]]++;
      }
    }
    const perClassAccuracy = {};
    for (const c of g.classes) perClassAccuracy[c] = counts[c] > 0 ? hits[c] / counts[c] : 0;
    return {
      call: g.smoothMethod && g.lambda === null
        ? `GAM classifier with penalized regression splines (${g.smoothMethod === 'GCV' ? 'UBRE' : 'REML'})`
        : g.lambda === null
          ? 'GAM classifier with unpenalized regression splines'
          : 'GAM classifier with penalized regression splines (fixed lambda)',
      family: g.K === 2 ? 'binomial' : 'multinom',
      link: 'logit',
      nClasses: g.K,
      classes: g.classes,
      nCoefficients: g.K - 1, // coefficient vectors (linear predictors)
      ...g._summaryTerms('zValue'),
      sp: g.sp,
      criterion: g.criterion,
      adjRSquared: g.K === 2 ? inf.rSqAdj : null,
      devExplained: inf.devExplained,
      deviance: inf.deviance,
      edf: inf.totalEdf,
      trainingAccuracy: correct / n,
      perClassAccuracy,
      n,
    };
  }
}

export default {
  GAMRegressor,
  GAMClassifier,
};
