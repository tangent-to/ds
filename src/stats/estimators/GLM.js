/**
 * Generalized Linear Model (GLM) Estimator
 *
 * Unified interface for GLM and GLMM with all families:
 * - Gaussian, Binomial, Poisson, Gamma, InverseGaussian, NegativeBinomial
 * - Optional random effects (intercepts and slopes)
 * - Supports weights, offsets, regularization
 * - lme4-style output (no p-values for mixed models)
 */

import { checkOptions, withoutOptionCheck } from '../../core/estimators/options.js';
import { studentT } from '@tangent.to/proba';
import { Estimator } from '../../core/estimators/estimator.js';
import { decodeState, encodeState } from '../../core/estimators/state.js';
import { normalize, prepareX, prepareXY, sortedLabels } from '../../core/table.js';
import { fitGLM, fitGLMM, predictGLM, predictGLMM } from '../glm.js';
import { fitMultinomial, predictMultinomial } from '../multinomial.js';
import { createFamily as _createFamily, getCanonicalLink } from '../families.js';
import { normal } from '../distribution.js';
import { mean } from '../../core/math.js';
import { applyFormula, factorLevels, levelLabel, parseFormula } from '../../core/formula.js';

/** Rows of a mixed model's random-effects table, lme4 style, with the residual */
function randomEffectRows(m) {
  const rows = m.varianceComponents.map((c) => ({
    group: c.group,
    name: c.name,
    variance: c.variance,
    corr: (m.correlations || [])
      .filter((r) => r.group === c.group && r.names[1] === c.name)
      .map((r) => r.correlation),
  }));
  if (m.family === 'gaussian') rows.push({ group: 'Residual', name: '', variance: m.sigma ** 2, corr: [] });
  return rows;
}

function formatNumber(v) {
  return Math.abs(v) >= 1e-3 || v === 0 ? v.toFixed(4) : v.toExponential(3);
}

/**
 * Header of a summary's Wald interval column, naming its quantiles:
 * `95% CI (t, 57 df)` or `95% CI (z)`
 */
function intervalHeader(alpha, df = null) {
  const confidence = ((1 - alpha) * 100).toFixed(0);
  return `${confidence}% CI (${df ? `t, ${df} df` : 'z'})`;
}

/** A p-value as R prints it: four significant digits, `<2e-16` below */
function formatP(p) {
  return p < 2e-16 ? '<2e-16' : String(Number(p.toPrecision(4)));
}

/** Columns the random-effects terms of a formula read */
function randomVariables(formula) {
  const bars = parseFormula(formula).random?.bars || [];
  return [...new Set(bars.flatMap((bar) => [...bar.factors, ...bar.names.filter((n) => n !== '(Intercept)')]))];
}

/** Missing as in ds's tables: null, undefined or NaN */
function isMissingValue(v) {
  return v === null || v === undefined || (typeof v === 'number' && Number.isNaN(v));
}

/**
 * Generalized linear model, with optional random effects, fitted as R's
 * `glm()`, lme4's `lmer()`/`glmer()` or `nnet::multinom()`.
 *
 * Data: `fit(X, y)` with numeric arrays, or a table (an array of row objects,
 * or an Arquero table) with an R formula, `fit('y ~ x1 + x2', rows)`, or with
 * column names, `fit({ X: ['x1', 'x2'], y: 'y', data: rows })`.
 *
 * Formulas: `+`, `:`, `*`, `0 +` or `- 1`, `log(x)`, `I(x^2)`, `poly(x, 3)`.
 * String and boolean columns, `factor(x)` and `C(x)` are factors coded as R's
 * `model.matrix` (treatment contrasts, first level in code-point order as
 * reference; columns named as R's, `speciesGentoo`). Random effects in lme4
 * syntax: `(1 | g)`, `(x | g)`, `(0 + x | g)`, `(x || g)`, `(1 | a/b)`. Rows
 * missing a formula variable are dropped, as R's `na.omit`.
 *
 * Mixed models: gaussian (identity link) as `lmer` (REML unless
 * `REML: false`), binomial and poisson as `glmer` (Laplace); other families
 * are refused.
 *
 * After `fit`: `coefficients`, `logLik`, `aic`, `bic` (R's `logLik()`,
 * `AIC()`, `BIC()`), `summary()`, `confint()`, `pvalues()`, `predict()`,
 * `score()`. The whole fit is `glm._model`: `coefficients`,
 * `standardErrors`, `logLikelihood`, `aic`, `bic` and `df`, `deviance`,
 * `nullDeviance`, `dispersion`, `dfResidual`, `fitted`, `residuals`, `n`;
 * one-vs-rest fits keep one GLM per class in `glm._models`; mixed models:
 * `fixedEffects`, `varianceComponents`
 * (`{ group, name, variance, sd }`), `ranef` (`{ group, names, levels,
 * values }`), `sigma`, `REMLcriterion`, `singular`.
 *
 * @example
 * const glm = new stats.GLM({ family: 'binomial' });
 * glm.fit('male ~ mass', rows);   // rows: [{ male: true, mass: 3750 }, ...]
 * glm.coefficients;               // [-6.33, 0.00147]: (Intercept), mass
 * glm.summary();                  // R-style text: estimates, SEs, z values, p-values, AIC, BIC
 * glm.aic;                        // as R's AIC(glm(male ~ mass, binomial))
 * glm.predict({ data: rows });    // P(male), NaN where mass is missing
 */
export class GLM extends Estimator {
  /**
   * @param {Object} [params]
   * @param {'gaussian'|'binomial'|'poisson'|'gamma'|'inverse_gaussian'|'negative_binomial'} [params.family='gaussian']
   * @param {'identity'|'log'|'logit'|'probit'|'inverse'|'inverse_squared'|'sqrt'} [params.link] - Defaults to the
   *   family's canonical link (identity, logit, log, inverse, inverse_squared, log)
   * @param {'ovr'|'multinomial'|null} [params.multiclass=null] - Binomial family, response of three or more
   *   classes: one multinomial logit as `nnet::multinom` (first class the reference), or one-vs-rest models
   *   (`'ovr'`: R's `glm(binomial)` on each class's indicator, normalized to sum to one in `predict`)
   * @param {Object} [params.randomEffects] - Random effects for array fits: `{ intercept: groups, slopes: { name:
   *   { groups, values } } }`, each an independent term. With a formula, write them in the formula instead
   * @param {boolean} [params.intercept=true] - Include an intercept
   * @param {number} [params.maxIter=100] - Maximum IRLS iterations (mixed models: Newton steps of the final optimization)
   * @param {number} [params.tol] - Convergence tolerance; 1e-8, or 1e-6 with `randomEffects`
   * @param {{alpha: number, l1_ratio?: number}} [params.regularization] - Ridge penalty `alpha` (intercept not
   *   penalized); `l1_ratio` must be 0, L1 is not implemented
   * @param {'estimate'|'fixed'|number} [params.dispersion='estimate'] - Estimated from Pearson residuals (1 for
   *   binomial and poisson), fixed at 1, or a given value
   * @param {number} [params.theta=1] - Negative binomial theta
   * @param {boolean} [params.REML] - Gaussian mixed models: REML (the default, as lmer) or ML (`false`)
   * @param {number} [params.alpha=0.05] - Significance level of the confidence intervals in `summary` and `confint`
   * @param {boolean} [params.compress=false] - Shrink the stored fit to save memory
   * @param {boolean} [params.keepFittedValues=true] - Keep fitted values and residuals
   * @param {boolean} [params.warnOnNoConvergence=true] - `console.warn` when the fit does not converge
   * @param {boolean} [params.warnLargeDataset=true] - Column-name fits: `console.warn` for over 10,000 rows in a
   *   browser, or many predictors
   */
  constructor(params = {}) {
    checkOptions('GLM', params);
    super(params);

    // Default parameters
    this.params = {
      family: 'gaussian',
      link: null,
      multiclass: null, // 'ovr' for one-vs-rest, 'multinomial' for softmax multiclass
      randomEffects: null,
      intercept: true,
      maxIter: 100,
      tol: null, // Will be set based on whether GLMM
      regularization: null,
      dispersion: 'estimate',
      theta: 1,
      REML: null, // gaussian mixed models: REML (true, lmer's default) or ML (false)
      alpha: 0.05, // Default 95% confidence intervals
      compress: false, // Memory optimization
      keepFittedValues: true, // Keep fitted values and residuals
      warnOnNoConvergence: true,
      warnLargeDataset: true,
      ...params,
    };

    // Set default link if not specified
    if (!this.params.link) {
      this.params.link = getCanonicalLink(this.params.family);
    }

    // Set default tolerance based on model type
    if (this.params.tol === null) {
      this.params.tol = this.params.randomEffects ? 1e-6 : 1e-8;
    }

    this._model = null;
    this._models = null; // For multiclass/multi-output: stores multiple models
    this._classes = null; // Unique class labels for multiclass
    this._targetNames = null; // Target names for multi-output
    this._isMulticlass = false;
    this._isMultiOutput = false;
    this._isMixed = false;
    this._columnsX = null;
    this._columnY = null;
  }

  /**
   * Fitted coefficients, intercept first (mixed models: the fixed effects);
   * multinomial: one row per non-reference class. `null` before `fit`.
   * @type {any}
   */
  get coefficients() {
    if (!this.fitted) return null;
    return this._isMixed ? this._model.fixedEffects : this._model.coefficients;
  }

  /**
   * Log-likelihood at the fit, as R's `logLik()`: of `glm()` (the families
   * with an estimated dispersion count it among the `df`), `lmer()` (REML
   * unless `REML: false`), `glmer()` or `nnet::multinom()`. `null` before
   * `fit` and for one-vs-rest fits (one model per class: see their summaries).
   * @type {number|null}
   */
  get logLik() {
    return this.fitted && this._model ? this._model.logLikelihood : null;
  }

  /**
   * Akaike information criterion, as R's `AIC()`: `-2 logLik + 2 df`.
   * `null` before `fit` and for one-vs-rest fits.
   * @type {number|null}
   */
  get aic() {
    return this.fitted && this._model ? this._model.aic : null;
  }

  /**
   * Bayesian information criterion, as R's `BIC()`: `-2 logLik + log(n) df`,
   * n the rows with nonzero weight. `null` before `fit` and for one-vs-rest fits.
   * @type {number|null}
   */
  get bic() {
    return this.fitted && this._model ? this._model.bic : null;
  }

  /**
   * Whether the model has an intercept (the `intercept` option).
   * @type {boolean}
   */
  get intercept() {
    return this.params.intercept;
  }

  /**
   * Fit the model.
   *
   * - `fit('y ~ x1 + x2', data, { weights, offset })`: R formula on a table
   * - `fit({ formula, data, weights, offset })`: the same
   * - `fit({ X: ['x1', 'x2'], y: 'y', data, groups, weights, offset })`: column
   *   names; `groups` is a column of random intercepts; `y` an array of
   *   columns fits one model per column
   * - `fit(X, y, weights, offset)`: arrays, a numeric matrix and a response
   *   of numbers or labels
   *
   * `weights` and `offset` are column names or arrays (binomial weights are
   * trials). Factor levels are kept for `predict`; a new level there is an
   * error. However given, a binomial response of strings is a factor whose
   * first level (sorted, as R's) is failure (0); booleans are false 0, true 1;
   * with `multiclass` and three or more classes, the classes in sorted order,
   * the first the multinomial reference.
   *
   * @overload
   * @param {string} formula - R formula, `'y ~ x1 + x2 + (1 | g)'`
   * @param {Array<Object>|{objects: () => Array<Object>}} data - Array of row objects, or an Arquero table
   * @param {{weights?: string|number[], offset?: string|number[]}} [options]
   * @returns {this}
   */
  /**
   * @overload
   * @param {{formula?: string, X?: string[], y?: string|string[], data: Array<Object>|{objects: () => Array<Object>},
   *   groups?: string, weights?: string|number[], offset?: string|number[]}} spec
   * @returns {this}
   */
  /**
   * @overload
   * @param {number[][]} X - Predictors, one row per observation (no intercept column)
   * @param {number[]|string[]|boolean[]} y - Response: numbers, or labels (binomial)
   * @param {number[]} [weights]
   * @param {number[]} [offset]
   * @returns {this}
   */
  /**
   * @param {...any} args
   * @returns {this}
   */
  fit(...args) {
    let X, y, weights, offset, _groups, randomEffectsData;
    // Forget a previous formula fit's formula, omitted rows and levels
    this._formula = undefined;
    this._omitted = undefined;
    this._xlevels = undefined;
    this._formulaIntercept = undefined;
    this._responseLevels = undefined;

    // Check for formula-based input
    if (args.length >= 1 && typeof args[0] === 'string') {
      // Formula string: fit('y ~ x1 + x2', data)
      const formula = args[0];
      const data = args[1];

      if (!data) {
        throw new Error('Data is required when using formula syntax');
      }

      return this._fitWithFormula(formula, data, args[2] || {});
    }

    // Parse arguments
    if (args.length === 1 && typeof args[0] === 'object' && !Array.isArray(args[0])) {
      // Check if it's a formula-style object
      if (args[0].formula) {
        return this._fitWithFormula(args[0].formula, args[0].data, args[0]);
      }

      // Table-style: { X, y, data, groups, weights, offset }
      const opts = args[0];

      // Check if y is an array (multi-output)
      if (Array.isArray(opts.y)) {
        // Multi-output: fit separate model for each target
        return this._fitMultiOutput(opts);
      }

      // Check if multiclass is enabled and we have table-style data
      if (this.params.multiclass === 'ovr' && this.params.family === 'binomial' && opts.data) {
        // Multiclass one-vs-rest
        return this._fitMulticlass(opts);
      }

      // Check if multinomial is enabled
      if (this.params.multiclass === 'multinomial' && this.params.family === 'binomial' && opts.data) {
        // Multiclass multinomial (softmax)
        return this._fitMultinomial(opts);
      }

      // Standard single-model fitting
      return this._fitSingleFromOpts(opts);
    } else {
      // Array-style: (X, y) or (X, y, weights, offset)
      X = args[0];
      y = args[1];
      weights = args[2];
      offset = args[3];
    }

    // Determine if this is a mixed model
    this._isMixed = !!(randomEffectsData || this.params.randomEffects);

    // Fit the model
    const options = {
      family: this.params.family,
      link: this.params.link,
      weights,
      offset,
      intercept: this.params.intercept,
      maxIter: this.params.maxIter,
      tol: this.params.tol,
      regularization: this.params.regularization,
      dispersion: this.params.dispersion,
      theta: this.params.theta,
      REML: this.params.REML,
    };

    // Forget a previous multiclass or multi-output fit
    this._models = null;
    this._classes = null;
    this._targetNames = null;
    this._isMulticlass = false;
    this._isMultiOutput = false;
    this._isMultinomial = false;
    // A response of labels is a factor, as in a formula or table fit: with
    // `multiclass` and three or more classes (sorted, the first the
    // multinomial reference), one multinomial or one-vs-rest fit; else
    // binomial strings code the first level 0 and the others 1, booleans
    // false 0 and true 1
    if (Array.isArray(y)) {
      const labels = y.some((v) => typeof v === 'string' || typeof v === 'boolean');
      if (labels && y.some(isMissingValue)) {
        throw new Error('GLM: y has missing values among its labels; drop those rows before fitting');
      }
      if (this.params.family === 'binomial' && this.params.multiclass && !this._isMixed) {
        const classes = factorLevels(y);
        if (classes.length > 2) {
          return this.params.multiclass === 'multinomial'
            ? this._fitMultinomialDesign({ X, y }, classes)
            : this._fitOneVsRestDesign({ X, y }, classes, options);
        }
      }
      if (labels && !y.every((v) => typeof v === 'boolean') && this.params.family !== 'binomial') {
        throw new Error('GLM: y has text values; only the binomial family takes a factor response');
      }
      if (labels) y = this.params.family === 'binomial' ? this._codeResponse(y) : y.map((v) => (v ? 1 : 0));
    }

    if (this._isMixed) {
      // Fit GLMM
      const randomEffects = randomEffectsData || this.params.randomEffects;
      this._model = fitGLMM(X, y, randomEffects, options);
    } else {
      // Fit GLM
      this._model = fitGLM(X, y, options);
    }

    this._postFitProcessing();
    this.fitted = true;
    return this;
  }

  /**
   * Fit using R-style formula
   * @private
   */
  _fitWithFormula(formula, data, options = {}) {
    // Weights and offset may be column names or arrays aligned with data
    const { weights: weightsOpt, offset: offsetOpt } = options;
    const columnOpts = [weightsOpt, offsetOpt].filter((v) => typeof v === 'string');
    // The model has an intercept unless the formula ('0 + x', 'x - 1') or the
    // intercept option removes it; factors are coded for that
    const hasIntercept = this.params.intercept !== false && parseFormula(formula).intercept;

    // Parse formula and apply to data. Do not bake the intercept column into
    // the design matrix here; let fitGLM/fitGLMM add it so model.intercept is
    // tracked correctly for predict(). Rows with a missing value in any
    // variable the formula uses are dropped, as R's na.omit does.
    const result = applyFormula(formula, data, {
      intercept: false,
      modelIntercept: hasIntercept,
      naOmit: options.naOmit ?? options.omit_missing ?? true,
      naVariables: columnOpts,
    });

    // Store predictor column names (without "(Intercept)") so predict() can
    // resolve them from the input data table.
    this._columnsX = result.columnNames;
    this._columnY = result.parsed.response.variable;
    this._formula = formula;
    this._omitted = result.omitted;
    this._xlevels = result.xlevels;
    this._formulaIntercept = hasIntercept;
    this._responseLevels = undefined;
    this._models = null;
    this._classes = null;
    this._targetNames = null;
    this._isMulticlass = false;
    this._isMultiOutput = false;
    this._isMultinomial = false;

    if (this.params.multiclass === 'multinomial' && this.params.family === 'binomial' && !result.randomEffects) {
      const classes = factorLevels(result.y);
      if (classes.length > 2) return this._fitMultinomialDesign(result, classes);
    }

    const perRow = (v) => {
      if (v == null) return undefined;
      if (typeof v === 'string') return result.rows.map((row) => row[v]);
      return result.rowIndices.map((i) => v[i]);
    };
    const weights = perRow(weightsOpt);
    const offset = perRow(offsetOpt);

    // Determine if this is a mixed model
    this._isMixed = !!result.randomEffects;

    // Fit the model
    const fitOptions = {
      family: this.params.family,
      link: this.params.link,
      weights,
      offset,
      intercept: hasIntercept,
      maxIter: this.params.maxIter,
      tol: this.params.tol,
      regularization: this.params.regularization,
      dispersion: this.params.dispersion,
      theta: this.params.theta,
      REML: this.params.REML,
    };

    if (this.params.multiclass === 'ovr' && this.params.family === 'binomial' && !this._isMixed) {
      const classes = factorLevels(result.y);
      if (classes.length > 2) return this._fitOneVsRestDesign(result, classes, fitOptions);
    }
    const y = this._codeResponse(result.y);

    if (this._isMixed) {
      // Fit GLMM with random effects from formula
      this._model = fitGLMM(result.X, y, result.randomEffects, fitOptions);
    } else {
      // Fit GLM
      this._model = fitGLM(result.X, y, fitOptions);
    }

    this._postFitProcessing();
    this.fitted = true;
    return this;
  }

  /**
   * A formula fit's response as numbers. A binomial response of strings is a
   * factor, as in R's glm: its first level (code-point order) is failure (0)
   * and every other level success (1); booleans are FALSE 0 and TRUE 1.
   * @private
   */
  _codeResponse(values) {
    if (!values.some((v) => typeof v === 'string' || typeof v === 'boolean')) return values;
    if (this.params.family !== 'binomial') {
      throw new Error(
        `Response '${this._columnY}' has text or logical values; only the binomial family takes a factor response`,
      );
    }
    if (values.every((v) => typeof v === 'boolean')) {
      this._responseLevels = ['FALSE', 'TRUE'];
      return values.map((v) => (v ? 1 : 0));
    }
    this._responseLevels = factorLevels(values);
    return values.map((v) => (levelLabel(v) === this._responseLevels[0] ? 0 : 1));
  }

  /**
   * Multinomial logistic regression on a formula's design matrix: the first
   * class (code-point order) is the reference, as nnet::multinom
   * @private
   */
  _fitMultinomialDesign(result, classes) {
    const index = new Map(classes.map((c, k) => [c, k]));
    const y = result.y.map((v) => index.get(levelLabel(v)));
    this._classes = classes;
    this._targetNames = classes.slice(1);
    this._model = fitMultinomial(result.X, y, {
      intercept: this._formulaIntercept ?? this.params.intercept,
      maxIter: this.params.maxIter,
      tol: this.params.tol,
    });
    this._isMixed = false;
    this._isMultiOutput = true;
    this._isMultinomial = true;
    this.fitted = true;
    return this;
  }

  /**
   * One-vs-rest on a formula's design matrix: a binomial GLM per class (in
   * code-point order) on its indicator, as a column-name 'ovr' fit
   * @private
   */
  _fitOneVsRestDesign(result, classes, fitOptions) {
    this._addWarning(
      'multiclass',
      `Multiclass: fitting ${classes.length} binary models using one-vs-rest strategy.`,
    );
    this._classes = classes;
    this._models = {};
    for (const cls of classes) {
      const model = new GLM({ ...this.params, multiclass: null });
      // Each class model is a formula fit of the same design, so it predicts
      // from a table as this one does
      Object.assign(model, {
        _formula: this._formula,
        _omitted: this._omitted,
        _xlevels: this._xlevels,
        _formulaIntercept: this._formulaIntercept,
        _columnsX: this._columnsX,
        _columnY: this._columnY,
        _isMixed: false,
      });
      const y = result.y.map((v) => (levelLabel(v) === cls ? 1 : 0));
      model._model = fitGLM(result.X, y, fitOptions);
      model._postFitProcessing();
      model.fitted = true;
      this._models[cls] = model;
    }
    this._isMixed = false;
    this._isMulticlass = true;
    this.fitted = true;
    return this;
  }

  /**
   * The design of a formula fit on new data, coded with the fit's factor
   * levels
   * @private
   */
  _formulaDesign(data, options = {}) {
    return applyFormula(this._formula, data, {
      intercept: false,
      modelIntercept: this._formulaIntercept ?? this.params.intercept,
      xlevels: this._xlevels,
      ...options,
    });
  }

  /**
   * Fit multiclass GLM using one-vs-rest strategy
   * @private
   */
  _fitMulticlass(opts) {
    const { y: yColumn } = opts;
    // Rows with a missing response belong to no class; leave them out
    const data = normalize(opts.data).filter((row) => !isMissingValue(row[yColumn]));
    opts = { ...opts, data };

    // Store original column names for predictions
    this._columnsX = opts.X;
    this._columnY = yColumn;

    // Extract y values to find classes
    const yValues = data.map((row) => row[yColumn]);
    this._classes = sortedLabels(yValues);

    if (this._classes.length < 2) {
      throw new Error('Multiclass requires at least 2 classes');
    }

    if (this._classes.length === 2) {
      // Binary case - fit single model with 0/1 encoding
      this._addWarning(
        'multiclass',
        'Only 2 classes detected. Consider using binary GLM without multiclass option.',
      );
      this._isMulticlass = false;

      // Encode as 0/1
      const binaryData = data.map((row) => ({
        ...row,
        __binary_target__: row[yColumn] === this._classes[1] ? 1 : 0,
      }));

      return this._fitSingleFromOpts({
        ...opts,
        y: '__binary_target__',
        data: binaryData,
      });
    }

    // Multiclass case - fit one model per class
    this._addWarning(
      'multiclass',
      `Multiclass: fitting ${this._classes.length} binary models using one-vs-rest strategy.`,
    );
    this._models = {};

    for (const targetClass of this._classes) {
      // Create binary target: 1 if this class, 0 otherwise
      const binaryData = data.map((row) => ({
        ...row,
        __binary_target__: row[yColumn] === targetClass ? 1 : 0,
      }));

      // Create new GLM instance for this class
      const classModel = new GLM({
        ...this.params,
        multiclass: null, // Prevent recursion
      });

      classModel.fit({
        ...opts,
        y: '__binary_target__',
        data: binaryData,
      });

      this._models[targetClass] = classModel;
    }

    this._isMulticlass = true;
    this.fitted = true;
    return this;
  }

  /**
   * Fit multiclass GLM using true multinomial logistic regression (softmax)
   * Automatically converts categorical y column into K-1 binary indicators
   * @private
   */
  _fitMultinomial(opts) {
    const { y: yColumn } = opts;
    // A row with a missing response is not a class: leave it out (as R's
    // na.omit) before the classes are found
    const data = normalize(opts.data).filter((row) => !isMissingValue(row[yColumn]));

    // Store original column names for predictions
    this._columnsX = opts.X;
    this._columnY = yColumn;

    // Extract y values to find classes
    const yValues = data.map((row) => row[yColumn]);
    this._classes = sortedLabels(yValues);

    if (this._classes.length < 2) {
      throw new Error('Multinomial requires at least 2 classes');
    }

    if (this._classes.length === 2) {
      // Binary case - fit single model with 0/1 encoding
      this._addWarning(
        'multiclass',
        'Only 2 classes detected. Consider using binary GLM without multiclass option.',
      );
      this._isMulticlass = false;

      // Encode as 0/1
      const binaryData = data.map((row) => ({
        ...row,
        __binary_target__: row[yColumn] === this._classes[1] ? 1 : 0,
      }));

      return this._fitSingleFromOpts({
        ...opts,
        y: '__binary_target__',
        data: binaryData,
      });
    }

    // Multiclass case - create K-1 binary indicators and fit true multinomial
    this._addWarning(
      'multinomial',
      `Multinomial: fitting true multinomial model with K=${this._classes.length} classes (K-1=${
        this._classes.length - 1
      } parameters, joint optimization with softmax).`,
    );

    // Use first class as reference category (coded as all zeros)
    const _referenceClass = this._classes[0];
    const nonReferenceClasses = this._classes.slice(1);

    // Create binary indicator columns for K-1 classes
    const indicatorColumns = nonReferenceClasses.map((cls) => `__indicator_${cls}__`);
    const dataWithIndicators = data.map((row) => {
      const newRow = { ...row };
      for (let i = 0; i < nonReferenceClasses.length; i++) {
        newRow[indicatorColumns[i]] = row[yColumn] === nonReferenceClasses[i] ? 1 : 0;
      }
      return newRow;
    });

    // Store original class names (not indicator column names) for summary and predictions
    this._targetNames = nonReferenceClasses;
    this._indicatorColumns = indicatorColumns; // Store mapping for internal use

    // Fit true multinomial using multi-output infrastructure
    return this._fitTrueMultinomial({
      ...opts,
      y: indicatorColumns,
      data: dataWithIndicators,
    });
  }

  /**
   * Fit multi-output models (multiple independent targets)
   * For multinomial logit: fit K-1 models for K classes (reference category has all zeros)
   * @private
   */
  _fitMultiOutput(opts) {
    const { data, y: yColumns } = opts;

    if (!Array.isArray(yColumns) || yColumns.length < 1) {
      throw new Error('Multi-output requires array of target column names');
    }

    // Store original column names
    this._columnsX = opts.X;
    this._columnY = yColumns;
    this._targetNames = yColumns;

    // Determine if this is multinomial logit (all targets are binary 0/1)
    const isMultinomial = this.params.family === 'binomial' &&
      this._checkIfMultinomial(data, yColumns);

    if (isMultinomial) {
      this._addWarning(
        'multinomial',
        `Multinomial logit: fitting true multinomial model (K-1=${yColumns.length} for K=${
          yColumns.length + 1
        } classes, joint optimization).`,
      );

      // Use true multinomial logistic regression
      return this._fitTrueMultinomial(opts);
    } else {
      this._addWarning(
        'multioutput',
        `Multi-output: fitting ${yColumns.length} independent models. Targets are modeled separately without considering correlations.`,
      );
    }

    this._models = {};

    for (const targetCol of yColumns) {
      // Fit separate model for each target
      const targetModel = new GLM({
        ...this.params,
        multiclass: null, // Prevent recursion
      });

      targetModel.fit({
        ...opts,
        y: targetCol,
      });

      this._models[targetCol] = targetModel;
    }

    this._isMultiOutput = true;
    this._isMultinomial = false;
    this.fitted = true;
    return this;
  }

  /**
   * Fit true multinomial logistic regression (joint optimization)
   * @private
   */
  _fitTrueMultinomial(opts) {
    const { data, y: yColumns } = opts;

    // Store column names
    this._columnsX = opts.X;
    this._columnY = yColumns;

    // Only set _targetNames if not already set (e.g., by _fitMultinomial)
    if (!this._targetNames) {
      this._targetNames = yColumns;
    }

    // Prepare X from the rows with a complete response; prepareX then drops
    // the rows missing a predictor, and y is read from the same rows as X
    const complete = normalize(data).filter((row) =>
      yColumns.every((col) => !isMissingValue(row[col]))
    );
    const prepared = prepareX({
      columns: opts.X,
      data: complete,
      naOmit: opts.omit_missing !== undefined ? opts.omit_missing : true,
    });

    const X = prepared.X;

    // Create y vector with class indices
    // Reference class (all zeros) = 0, other classes = 1, 2, ..., K-1
    const y = prepared.rows.map((row) => {
      // Check which target is 1
      for (let k = 0; k < yColumns.length; k++) {
        if (row[yColumns[k]] === 1) {
          return k + 1; // Classes 1, 2, ..., K-1
        }
      }
      return 0; // Reference class
    });

    // Fit multinomial model
    this._model = fitMultinomial(X, y, {
      intercept: this.params.intercept,
      maxIter: this.params.maxIter,
      tol: this.params.tol,
    });

    this._isMultiOutput = true;
    this._isMultinomial = true;
    this.fitted = true;
    return this;
  }

  /**
   * Check if multi-output targets represent multinomial logit
   * (all binary 0/1 and mutually exclusive)
   * @private
   */
  _checkIfMultinomial(data, yColumns) {
    // Check if all targets are binary (0 or 1)
    for (const col of yColumns) {
      const values = [...new Set(data.map((row) => row[col]))].filter((v) => !isMissingValue(v));
      const allBinary = values.every((v) => v === 0 || v === 1);
      if (!allBinary) {
        return false;
      }
    }

    // Check if targets are mutually exclusive (at most one 1 per row)
    for (const row of data) {
      const sum = yColumns.reduce((s, col) => s + (isMissingValue(row[col]) ? 0 : row[col]), 0);
      if (sum > 1) {
        return false; // Not mutually exclusive
      }
    }

    return true;
  }

  /**
   * Fit single model (non-multiclass)
   * @private
   */
  _fitSingleFromOpts(opts) {
    // Prepare X and y from table
    const prepared = prepareXY({
      X: opts.X,
      y: opts.y,
      data: opts.data,
      omit_missing: opts.omit_missing !== undefined ? opts.omit_missing : true,
    });

    const X = prepared.X;
    const y = prepared.y;
    this._columnsX = prepared.columnsX;
    this._columnY = opts.y;

    // Check dataset size and warn if needed
    this._checkDatasetSize(X, y, {
      warnLargeDataset: this.params.warnLargeDataset,
      largeSampleThreshold: 10000,
      largeFeatureThreshold: this.params.family === 'binomial' ? 50 : 100
    });

    // Extract groups for random effects
    let randomEffectsData;
    if (opts.groups) {
      randomEffectsData = this._parseRandomEffects(opts, prepared.rows);
    } else if (this.params.randomEffects) {
      // Random effects passed directly in constructor (already in correct format)
      randomEffectsData = this.params.randomEffects;
    }

    // Extract weights and offset if present in data
    let weights, offset;
    if (opts.weights) {
      weights = this._extractColumn(opts.weights, opts.data, prepared.rows);
    }
    if (opts.offset) {
      offset = this._extractColumn(opts.offset, opts.data, prepared.rows);
    }

    // Determine if this is a mixed model
    this._isMixed = !!(randomEffectsData || this.params.randomEffects);

    // Fit the model
    const options = {
      family: this.params.family,
      link: this.params.link,
      weights,
      offset,
      intercept: this.params.intercept,
      maxIter: this.params.maxIter,
      tol: this.params.tol,
      regularization: this.params.regularization,
      dispersion: this.params.dispersion,
      theta: this.params.theta,
      REML: this.params.REML,
    };

    if (this._isMixed) {
      // Fit GLMM
      const randomEffects = randomEffectsData || this.params.randomEffects;
      this._model = fitGLMM(X, y, randomEffects, options);
    } else {
      // Fit GLM
      this._model = fitGLM(X, y, options);
    }

    this._postFitProcessing();
    this.fitted = true;
    return this;
  }

  /**
   * Post-fit processing: warnings and memory optimization
   * @private
   */
  _postFitProcessing() {
    if (!this._model) return;

    // Separation in a binomial fit: as R's glm.fit warns "fitted probabilities
    // numerically 0 or 1 occurred". The maximum-likelihood estimates do not
    // exist; the coefficients grow until the fit stops and mean nothing.
    // The threshold is looser than R's 10 * DBL_EPSILON because the IRLS
    // here stops on the absolute change in deviance, before the
    // probabilities reach the clamp.
    const fittedMu = this._model.fitted;
    if (this.params.family === 'binomial' && !this._isMixed && Array.isArray(fittedMu)) {
      const eps = 1e-8;
      const extreme = fittedMu.filter((m) => m < eps || m > 1 - eps).length;
      if (extreme > 0) {
        const complete = extreme === fittedMu.length;
        const message =
          `GLM: fitted probabilities numerically 0 or 1 occurred for ${extreme} of ${fittedMu.length} ` +
          `observations (${complete ? 'complete' : 'quasi-complete'} separation). ` +
          `The predictors separate the outcomes, so the coefficients, standard errors and ` +
          `p-values are unreliable; remove the separating predictor, or use regularization.`;
        console.warn(message);
        this._addWarning('separation', message, { extreme, n: fittedMu.length, complete });
      }
    }

    // Check convergence and add warning if needed
    if (!this._model.converged && this.params.warnOnNoConvergence) {
      const modelType = this._isMixed ? 'GLMM' : 'GLM';
      const message =
        `⚠️ ${modelType} did not converge after ${this._model.iterations} iterations.\n` +
        `Possible causes:\n` +
        `  • Ill-conditioned data (check for perfect separation or multicollinearity)\n` +
        `  • maxIter too low (current: ${this.params.maxIter})\n` +
        `  • Tolerance too strict (current: ${this.params.tol})\n` +
        `Recommendations:\n` +
        `  • Increase maxIter or adjust tol\n` +
        `  • Check model.summary() for coefficient estimates\n` +
        `  • Consider regularization`;

      console.warn(message);
      this._addWarning('convergence', message, {
        iterations: this._model.iterations,
        maxIter: this.params.maxIter,
        tol: this.params.tol
      });
    }

    // Apply memory optimizations if requested
    if (this.params.compress) {
      this._compressModel();
    }

    if (!this.params.keepFittedValues) {
      delete this._model.fitted;
      delete this._model.residuals;
      delete this._model.pearsonResiduals;
      delete this._model.devianceResiduals;
      delete this._model.hat;
    }
  }

  /**
   * Compress model to reduce memory footprint
   * @private
   */
  _compressModel() {
    if (!this._model) return;

    const roundTo = 1e10; // 10 decimal places

    // Round coefficients
    if (this._model.coefficients) {
      this._model.coefficients = this._model.coefficients.map(c =>
        Math.round(c * roundTo) / roundTo
      );
    }

    // Round fixed effects (for GLMM)
    if (this._model.fixedEffects) {
      this._model.fixedEffects = this._model.fixedEffects.map(c =>
        Math.round(c * roundTo) / roundTo
      );
    }

    // Round standard errors
    if (this._model.standardErrors) {
      this._model.standardErrors = this._model.standardErrors.map(se =>
        Math.round(se * roundTo) / roundTo
      );
    }

    // Round confidence intervals
    if (this._model.confidenceIntervals) {
      this._model.confidenceIntervals = this._model.confidenceIntervals.map(ci => ({
        lower: Math.round(ci.lower * roundTo) / roundTo,
        upper: Math.round(ci.upper * roundTo) / roundTo
      }));
    }
  }

  /**
   * Parse random effects specification from table-style input
   */
  _parseRandomEffects(opts, rows) {
    const randomEffects = {};

    // Handle intercept groups
    if (opts.groups) {
      const groupCol = opts.groups;
      // rows is array of row objects, not indices
      randomEffects.intercept = rows.map((row) => row[groupCol]);
    }

    // Handle slopes (if specified in params)
    if (this.params.randomEffects && this.params.randomEffects.slopes) {
      randomEffects.slopes = {};
      for (const [varName, groupCol] of Object.entries(this.params.randomEffects.slopes)) {
        // Extract group assignments and values for this slope
        const groups = rows.map((row) => row[groupCol]);
        const values = rows.map((row) => row[varName]);
        randomEffects.slopes[varName] = { groups, values };
      }
    }

    return randomEffects;
  }

  /**
   * Extract a column from table data
   */
  _extractColumn(columnName, _data, rows) {
    // rows is array of row objects, not indices
    return rows.map((row) => row[columnName]);
  }

  /**
   * Predict probabilities for multiclass (one-vs-rest)
   * @private
   */
  _predictProba(X, options = {}) {
    if (!this._isMulticlass) {
      throw new Error('_predictProba is only for multiclass models');
    }

    // Get predictions from each binary model
    const classPredictions = {};
    for (const [targetClass, model] of Object.entries(this._models)) {
      const preds = model.predict(X, { ...options, type: 'response' });
      classPredictions[targetClass] = preds;
    }

    // Determine number of samples
    const nSamples = classPredictions[this._classes[0]].length;

    // Build probability array for each sample
    const probabilities = Array(nSamples).fill(null).map(() => ({}));

    for (let i = 0; i < nSamples; i++) {
      // Collect raw predictions for this sample
      for (const cls of this._classes) {
        probabilities[i][cls] = classPredictions[cls][i];
      }

      // Normalize to sum to 1
      const total = Object.values(probabilities[i]).reduce((sum, p) => sum + p, 0);
      if (Number.isNaN(total)) {
        // A row missing a predictor: no probabilities, as predict() gives NaN
        for (const cls of this._classes) {
          probabilities[i][cls] = NaN;
        }
      } else if (total > 0) {
        for (const cls of this._classes) {
          probabilities[i][cls] /= total;
        }
      } else {
        // If all zero, assign equal probability
        const equalProb = 1.0 / this._classes.length;
        for (const cls of this._classes) {
          probabilities[i][cls] = equalProb;
        }
      }
    }

    return probabilities;
  }

  /**
   * Predict class labels for multiclass (one-vs-rest)
   * @private
   */
  _predictClass(X, options = {}) {
    const probas = this._predictProba(X, options);

    return probas.map((probs) => {
      // Find class with highest probability
      let maxClass = null;
      let maxProb = -Infinity;

      for (const [cls, prob] of Object.entries(probs)) {
        if (prob > maxProb) {
          maxProb = prob;
          maxClass = cls;
        }
      }

      return maxClass; // null for a row missing a predictor (NaN probabilities)
    });
  }

  /**
   * Predict probabilities for multi-output multinomial logit using softmax
   * @private
   */
  _predictMultiOutputProba(X, options = {}) {
    if (!this._isMultiOutput) {
      throw new Error('_predictMultiOutputProba is only for multi-output models');
    }

    // Get predictions from each model (logits on probability scale)
    const modelPredictions = {};
    for (const [targetName, model] of Object.entries(this._models)) {
      const preds = model.predict(X, { ...options, type: 'response' });
      modelPredictions[targetName] = preds;
    }

    const nSamples = modelPredictions[this._targetNames[0]].length;

    // For multinomial logit, use softmax
    if (this._isMultinomial) {
      const probabilities = Array(nSamples).fill(null).map(() => ({}));

      for (let i = 0; i < nSamples; i++) {
        // Get predicted probabilities for each K-1 class
        const logits = {};
        for (const targetName of this._targetNames) {
          const p = modelPredictions[targetName][i];
          // Convert probability back to log-odds
          // Clamp to avoid infinities
          const pClamped = Math.max(1e-15, Math.min(1 - 1e-15, p));
          logits[targetName] = Math.log(pClamped / (1 - pClamped));
        }

        // Reference category has logit = 0
        logits['__reference__'] = 0;

        // Softmax with numerical stability: subtract max before exp
        const maxLogit = Math.max(...Object.values(logits));
        const expLogits = {};
        let sumExp = 0;
        for (const [cls, logit] of Object.entries(logits)) {
          expLogits[cls] = Math.exp(logit - maxLogit);
          sumExp += expLogits[cls];
        }

        // Normalize
        for (const cls of Object.keys(logits)) {
          probabilities[i][cls] = expLogits[cls] / sumExp;
        }
      }

      return probabilities;
    } else {
      // Non-multinomial multi-output: just return raw predictions
      const predictions = Array(nSamples).fill(null).map(() => ({}));
      for (let i = 0; i < nSamples; i++) {
        for (const targetName of this._targetNames) {
          predictions[i][targetName] = modelPredictions[targetName][i];
        }
      }
      return predictions;
    }
  }

  /**
   * Predict for multi-output models
   * @private
   */
  _predictMultiOutput(X, options = {}) {
    const type = options.type || 'response';

    // Handle true multinomial (joint model)
    if (this._isMultinomial && this._model && !this._models) {
      // Parse input. A table's rows missing a predictor predict null (class)
      // or NaN probabilities, as the other fits' predict() gives NaN, unless
      // `naOmit: true` drops them.
      let Xmat;
      let keep = null;
      let nRows;
      if (typeof X === 'object' && !Array.isArray(X) && X.data && this._formula && !X.X) {
        const design = this._formulaDesign(X.data, { response: false });
        Xmat = design.X;
        keep = design.rowIndices;
        nRows = design.rows.length + design.omitted.length;
      } else if (typeof X === 'object' && !Array.isArray(X) && X.data) {
        const prepared = prepareX({
          columns: X.X || this._columnsX,
          data: X.data,
          naOmit: X.omit_missing !== undefined ? X.omit_missing : true,
        });
        Xmat = prepared.X;
        keep = prepared.validIndices;
        nRows = prepared.sourceLength;
      } else {
        Xmat = X;
      }
      if (keep && (X.naOmit ?? X.omit_missing) === true) keep = null;
      const expand = (values, missing) => {
        if (!keep || keep.length === nRows) return values;
        const out = Array.from({ length: nRows }, missing);
        keep.forEach((i, j) => {
          out[i] = values[j];
        });
        return out;
      };
      const names = this._classes?.length ? this._classes : ['__reference__', ...this._targetNames];
      const missingProbs = () => Object.fromEntries(names.map((name) => [name, NaN]));

      // Predict using true multinomial model
      if (type === 'proba' || type === 'probs') {
        const probs = predictMultinomial(this._model, Xmat, { type: 'probs' });

        // Convert to object format with class names
        // If we have _classes (from _fitMultinomial), use actual class names including reference
        if (this._classes && this._classes.length > 0) {
          return expand(probs.map((probArray) => {
            const probObj = {};
            probObj[this._classes[0]] = probArray[0]; // Reference class
            for (let k = 0; k < this._targetNames.length; k++) {
              probObj[this._targetNames[k]] = probArray[k + 1];
            }
            return probObj;
          }), missingProbs);
        } else {
          // Fallback to old behavior (when fit with manual indicators)
          return expand(probs.map((probArray) => {
            const probObj = { __reference__: probArray[0] };
            for (let k = 0; k < this._targetNames.length; k++) {
              probObj[this._targetNames[k]] = probArray[k + 1];
            }
            return probObj;
          }), missingProbs);
        }
      } else {
        // Return class indices or names
        const classIndices = predictMultinomial(this._model, Xmat, { type: 'class' });

        // Convert to class names
        // If we have _classes (from _fitMultinomial), use actual class names
        if (this._classes && this._classes.length > 0) {
          return expand(classIndices.map((idx) => this._classes[idx]), () => null);
        } else {
          // Fallback to old behavior (when fit with manual indicators)
          return expand(classIndices.map((idx) => {
            if (idx === 0) return '__reference__';
            return this._targetNames[idx - 1];
          }), () => null);
        }
      }
    }

    // Handle K-1 separate models (old approach)
    if (this._isMultinomial && type === 'proba') {
      return this._predictMultiOutputProba(X, options);
    }

    // For non-multinomial or type='response', return individual predictions
    const predictions = {};
    for (const [targetName, model] of Object.entries(this._models)) {
      predictions[targetName] = model.predict(X, options);
    }

    return predictions;
  }

  /**
   * Predict for new data: one value per input row, `NaN` where a predictor is
   * missing (`{ data, naOmit: true }` drops those rows instead).
   *
   * After a formula or column-name fit, pass the table as `{ data }`; after an
   * array fit, a numeric matrix. A mixed model uses the random effects when
   * the table has the grouping columns (unknown levels get zero), else
   * predicts at the population level.
   *
   * @param {number[][]|{data: Array<Object>|{objects: () => Array<Object>}, X?: string[], offset?: string|number[],
   *   naOmit?: boolean}} X
   * @param {Object} [options]
   * @param {'response'|'link'|'class'|'proba'} [options.type='response'] - Mean (probability for binomial), linear
   *   predictor, or for multiclass models the class label (their default) or `{ class: probability }` objects
   * @param {boolean|'confidence'|'prediction'} [options.interval=false] - Fixed-effects single-response GLM: return
   *   `{ fit, lower, upper }`. `true` or `'confidence'`: Wald intervals for the mean; gaussian identity with an
   *   estimated dispersion as R's `predict.lm(interval = 'confidence')` (t on the residual df), other fits with
   *   normal quantiles on the link scale from R's `predict.glm(se.fit = TRUE)` standard errors, mapped through the
   *   inverse link. `'prediction'`: gaussian identity only, as `predict.lm(interval = 'prediction')`, new rows at
   *   weight 1
   * @param {number} [options.level=0.95] - Confidence level of `interval`
   * @param {boolean} [options.allowNewGroups=true] - Mixed models: zero random effect for an unknown group, else throw
   * @param {boolean} [options.random=true] - Mixed models: `false` predicts at the population level
   * @returns {Array<any>} Numbers, `{ fit, lower, upper }`, class labels or probability objects
   */
  predict(X, options = {}) {
    this._ensureFitted('predict');

    // Handle multiclass predictions
    if (this._isMulticlass) {
      const type = options.type || 'class'; // Default to class labels for multiclass

      if (type === 'proba' || type === 'response') {
        return this._predictProba(X, options);
      } else if (type === 'class') {
        return this._predictClass(X, options);
      } else {
        throw new Error(
          `Invalid prediction type '${type}' for multiclass. Use 'class' or 'proba'.`,
        );
      }
    }

    // Handle multi-output predictions
    if (this._isMultiOutput) {
      return this._predictMultiOutput(X, options);
    }

    let Xmat, offset, randomEffectsData;
    // Rows of the input that are complete; the others predict NaN, as R's
    // predict() gives NA for a row with a missing predictor.
    let keep = null;
    let nRows;

    // Parse input
    if (typeof X === 'object' && !Array.isArray(X) && X.data) {
      // Table-style input. An explicit omit_missing/naOmit: true drops
      // incomplete rows from the output instead.
      const opts = X;
      const dropMissing = (opts.naOmit ?? opts.omit_missing) === true;
      let rows;

      if (this._formula && !opts.X) {
        // Formula-fitted: build the predictor side of the formula. A mixed
        // model also reads its grouping factors and random-effect terms when
        // the data have them (as lme4's predict); without them, or with
        // `random: false`, it predicts at the population level.
        const first = normalize(opts.data)[0] || {};
        const random = this._isMixed && options.random !== false &&
          randomVariables(this._formula).every((v) => v in first);
        const design = this._formulaDesign(opts.data, {
          response: false,
          random,
          naVariables: typeof opts.offset === 'string' ? [opts.offset] : [],
        });
        Xmat = design.X;
        if (random) randomEffectsData = design.randomEffects;
        rows = design.rows;
        keep = design.rowIndices;
        nRows = design.rows.length + design.omitted.length;
      } else {
        const prepared = prepareX({
          columns: opts.X || this._columnsX,
          data: opts.data,
          naOmit: true,
        });
        Xmat = prepared.X;
        rows = prepared.rows;
        keep = prepared.validIndices;
        nRows = prepared.sourceLength;
      }
      if (dropMissing) keep = null;

      // Extract offset if present
      if (opts.offset) {
        offset = typeof opts.offset === 'string'
          ? this._extractColumn(opts.offset, opts.data, rows)
          : (keep || rows.map((_, i) => i)).map((i) => opts.offset[i]);
      }

      // Extract random effects data for GLMM
      if (this._isMixed && opts.groups) {
        randomEffectsData = this._parseRandomEffects(opts, rows);
      }
    } else {
      // Array-style input: a row with a missing entry (null, undefined, NaN)
      // predicts NaN instead of treating null as zero.
      Xmat = X;
      const complete = (row) =>
        (Array.isArray(row) ? row : [row]).every((v) => v != null && !Number.isNaN(v));
      if (Array.isArray(X) && !X.every(complete)) {
        nRows = X.length;
        keep = [];
        X.forEach((row, i) => {
          if (complete(row)) keep.push(i);
        });
        Xmat = keep.map((i) => X[i]);
        if (options.offset) offset = keep.map((i) => options.offset[i]);
      }
    }

    // Make predictions
    const predOptions = {
      type: options.type || 'response',
      interval: options.interval || false,
      level: options.level ?? 0.95,
      offset: offset || options.offset,
    };

    let predictions;
    if (this._isMixed) {
      predOptions.allowNewGroups = options.allowNewGroups !== undefined
        ? options.allowNewGroups
        : true;
      predictions = predictGLMM(this._model, Xmat, randomEffectsData, predOptions);
    } else {
      predictions = predictGLM(this._model, Xmat, predOptions);
    }

    if (!keep || keep.length === nRows) return predictions;
    const missing = predOptions.interval
      ? () => ({ fit: NaN, lower: NaN, upper: NaN })
      : () => NaN;
    const out = Array.from({ length: nRows }, missing);
    keep.forEach((i, j) => {
      out[i] = predictions[j];
    });
    return out;
  }

  /**
   * The fit as text, laid out as R's `summary()`: coefficients with standard
   * errors, test statistics, p-values and confidence intervals, deviance,
   * AIC, BIC; mixed models as lme4's (random-effect variances, REML
   * criterion, logLik): `lmer` fits with t values and no p-values, `glmer`
   * fits with z values and Wald p-values (`Pr(>|z|)`).
   *
   * As R's `summary.glm`, the tests are t tests on the residual df where the
   * dispersion is estimated (gaussian, gamma, inverse gaussian, negative
   * binomial) and z tests where it is fixed (binomial, poisson, or the
   * `dispersion` option set). The interval column is Wald with the same
   * distribution, so it excludes zero exactly when p < alpha, and its header
   * names it: `95% CI (t, 57 df)` (for a gaussian identity fit, R's
   * `confint()` of the same model fitted by `lm()`) or `95% CI (z)` (R's
   * `confint.default()`). `confint()` always gives `confint.default()`, normal
   * quantiles. Mixed models: `confint()`, `95% CI (z)`, as lme4's
   * `confint(method = 'Wald')`.
   * @param {Object} [options]
   * @param {number} [options.alpha] - Significance level of the intervals; defaults to the `alpha` option
   * @returns {string}
   */
  summary(options = {}) {
    this._ensureFitted('summary');

    const alpha = options.alpha !== undefined ? options.alpha : this.params.alpha;

    if (this._isMulticlass) {
      return this._summaryMulticlass(alpha);
    } else if (this._isMultiOutput) {
      return this._summaryMultiOutput(alpha);
    } else if (this._isMixed) {
      return this._summaryGLMM(alpha);
    } else {
      return this._summaryGLM(alpha);
    }
  }

  /**
   * Wald confidence intervals of the coefficients with normal quantiles,
   * for every family: R's `confint.default()` (mixed models: lme4's
   * `confint(method = 'Wald')`). Not R's `confint()` of a glm, which profiles
   * the likelihood (MASS), nor of an lm, which uses t quantiles. Where the
   * dispersion is estimated, `summary()`'s interval column uses t quantiles
   * on the residual df instead, so the two differ there.
   * @param {number|null} [alpha] - Significance level; defaults to the `alpha` option (0.05)
   * @returns {Array<{lower: number, upper: number}>} One per coefficient
   */
  confint(alpha = null) {
    this._ensureFitted('confint');

    const a = alpha !== null ? alpha : this.params.alpha;
    const z = this._getZCritical(a);

    const coeffs = this._isMixed ? this._model.fixedEffects : this._model.coefficients;
    const ses = this._model.standardErrors;

    return coeffs.map((coef, i) => ({
      lower: coef - z * ses[i],
      upper: coef + z * ses[i],
    }));
  }

  /**
   * Two-sided p-values of the coefficients, as the last column of R's
   * `summary.glm`: t tests on the residual df where the dispersion is
   * estimated, z tests where it is fixed. Mixed models: Wald z tests, as
   * lme4's `summary()` of a `glmer` fit; for `lmer` fits lme4 gives none, and
   * these treat the t values as normal (interpret with caution).
   *
   * @returns {Array<number>} P-values for each coefficient
   */
  pvalues() {
    this._ensureFitted('pvalues');

    const coeffs = this._isMixed ? this._model.fixedEffects : this._model.coefficients;
    const ses = this._model.standardErrors;
    const df = this._tDegreesOfFreedom();

    return coeffs.map((coef, i) => {
      const lower = -Math.abs(coef / ses[i]);
      return 2 * (df ? studentT.cdf(lower, { nu: df, mu: 0, sigma: 1 }) : normal.cdf(lower));
    });
  }

  /**
   * Influence of each row of a fixed-effects single-response fit, as R's
   * `influence()` of a glm and the panel 5 of `plot.lm`: `hat`, the leverages
   * `W_i x_i' (X'WX)^-1 x_i` of the final IRLS weights (R's `hatvalues()`);
   * `rstandard`, deviance residuals over `sqrt(phi (1 - h))` (R's
   * `rstandard()`); `rstandardPearson`, the same from the Pearson residuals
   * (`rstandard(type = 'pearson')`); `cooksDistance`,
   * `(r_P / (1 - h))^2 h / (phi p)` (R's `cooks.distance()`), with `phi` the
   * dispersion and `p` the number of coefficients. A ridge penalty is left
   * out of `X'WX`. Needs `keepFittedValues` (the default).
   * @returns {{hat: number[], rstandard: number[], rstandardPearson: number[], cooksDistance: number[]}}
   *   One value per row of the fit
   */
  influence() {
    this._ensureFitted('influence');
    if (this._isMixed || this._isMulticlass || this._isMultiOutput) {
      throw new Error('influence() is for fixed-effects single-response GLMs');
    }
    const m = this._model;
    if (!m.hat || !m.pearsonResiduals || !m.devianceResiduals) {
      throw new Error('influence() needs the residuals and hat values: fit with keepFittedValues: true');
    }
    const phi = m.dispersion;
    const scale = (r, i) => r / Math.sqrt(phi * (1 - m.hat[i]));
    return {
      hat: [...m.hat],
      rstandard: m.devianceResiduals.map(scale),
      rstandardPearson: m.pearsonResiduals.map(scale),
      cooksDistance: m.pearsonResiduals.map((r, i) => (r / (1 - m.hat[i])) ** 2 * m.hat[i] / (phi * m.p)),
    };
  }

  /**
   * The residual df of the coefficient t tests when the dispersion was
   * estimated (R's summary.glm: not binomial or poisson, no `dispersion`
   * given); null for z tests
   * @private
   */
  _tDegreesOfFreedom() {
    const m = this._model;
    const { dispersion } = this.params;
    const estimated = typeof dispersion !== 'number' && dispersion !== 'fixed' &&
      m.family !== 'binomial' && m.family !== 'poisson';
    return !this._isMixed && estimated && m.dfResidual > 0 ? m.dfResidual : null;
  }

  /**
   * Rows of the summary's coefficient table: estimate, standard error, t or
   * z value, p-value and interval from the same distribution; `interval` is
   * the header of the interval column, which names that distribution
   * @private
   */
  _coefficientTable(alpha) {
    const m = this._model;
    const df = this._tDegreesOfFreedom();
    const q = df
      ? studentT.quantile(1 - alpha / 2, { nu: df, mu: 0, sigma: 1 })
      : this._getZCritical(alpha);
    const labels = this._getCoefLabels();
    const p = this.pvalues();
    const coefficients = this._isMixed ? m.fixedEffects : m.coefficients;
    return {
      statistic: df ? 't' : 'z',
      interval: intervalHeader(alpha, df),
      rows: coefficients.map((estimate, i) => {
        const se = m.standardErrors[i];
        return {
          label: labels[i], estimate, se, value: estimate / se, p: p[i],
          lower: estimate - q * se, upper: estimate + q * se,
        };
      }),
    };
  }

  /**
   * Get z-critical value for given alpha
   * @private
   */
  _getZCritical(alpha) {
    return normal.quantile(1 - alpha / 2);
  }

  /**
   * Jupyter notebook display support
   * Returns HTML representation for better notebook rendering
   */
  _repr_html_() {
    if (!this.fitted) {
      return '<p>Model not fitted yet. Call fit() first.</p>';
    }

    if (this._isMixed) {
      return this._summaryGLMMHTML();
    } else {
      return this._summaryGLMHTML();
    }
  }

  /**
   * Display method for Jupyter notebooks
   * Automatically called when object is displayed
   */
  [Symbol.for('nodejs.util.inspect.custom')]() {
    return this.summary();
  }

  /**
   * Format GLM summary
   */
  _summaryGLM(alpha = 0.05) {
    const m = this._model;
    const family = m.family;
    const link = m.link;

    let output = `\nGeneralized Linear Model\n`;
    output += `Family: ${family}, Link: ${link}\n\n`;

    output += `Coefficients:\n`;

    const { statistic, interval, rows } = this._coefficientTable(alpha);

    // Calculate dynamic column widths based on actual data
    const longestLabel = rows.length ? Math.max(...rows.map((row) => row.label.length)) : 0;
    const labelPadding = longestLabel + 2;

    // Format all values first to determine column widths
    const formattedRows = rows.map((row) => ({
      label: row.label,
      est: row.estimate.toFixed(6),
      se: row.se.toFixed(6),
      z: row.value.toFixed(3),
      p: formatP(row.p),
      ci: `[${row.lower.toFixed(3)}, ${row.upper.toFixed(3)}]`
    }));
    const zName = `${statistic} value`;
    const pName = `Pr(>|${statistic}|)`;

    // Calculate column widths
    const estWidth = Math.max(8, ...formattedRows.map(r => r.est.length));
    const seWidth = Math.max(9, ...formattedRows.map(r => r.se.length));
    const zWidth = Math.max(7, ...formattedRows.map(r => r.z.length));
    const pWidth = Math.max(8, ...formattedRows.map(r => r.p.length));

    // Header
    const headerPadding = ''.padEnd(labelPadding);
    output += `${headerPadding}${'Estimate'.padStart(estWidth)}  ${'Std.Error'.padStart(seWidth)}  ${zName.padStart(zWidth)}  ${pName.padStart(pWidth)}    ${interval}\n`;

    // Data rows
    for (const row of formattedRows) {
      const label = row.label.padEnd(labelPadding);
      const est = row.est.padStart(estWidth);
      const se = row.se.padStart(seWidth);
      const z = row.z.padStart(zWidth);
      const p = row.p.padStart(pWidth);

      output += `${label} ${est}  ${se}  ${z}  ${p}  ${row.ci}\n`;
    }

    output += `\n`;
    output += `Null Deviance: ${m.nullDeviance.toFixed(4)} on ${m.dfNull ?? m.n - 1} degrees of freedom\n`;
    output += `Residual Deviance: ${m.deviance.toFixed(4)} on ${m.dfResidual} degrees of freedom\n`;
    if (this._omitted?.length) {
      output += `  (${this._omitted.length} observations deleted due to missingness)\n`;
    }
    output += `AIC: ${m.aic.toFixed(2)}\n`;
    output += `BIC: ${m.bic.toFixed(2)}\n`;
    output += `Dispersion: ${m.dispersion.toFixed(4)}\n`;
    output += `Pseudo R²: ${m.pseudoR2.toFixed(4)}\n`;
    output += `Iterations: ${m.iterations}, Converged: ${m.converged}\n`;
    output += this._warningLines();

    return output;
  }

  /**
   * Format multiclass GLM summary
   */
  _summaryMulticlass(alpha = 0.05) {
    const _confidence = ((1 - alpha) * 100).toFixed(0);

    let output = `\nMulticlass GLM (One-vs-Rest)\n`;
    output += `Family: ${this.params.family}, Link: ${this.params.link}\n`;
    output += `Classes: ${this._classes.join(', ')}\n`;
    output += `Number of binary models: ${this._classes.length}\n\n`;

    // Show summary for each class model
    for (const [targetClass, model] of Object.entries(this._models)) {
      output += `${'='.repeat(70)}\n`;
      output += `Model for class: ${targetClass} (vs rest)\n`;
      output += `${'='.repeat(70)}\n`;
      output += model.summary({ alpha });
      output += '\n';
    }

    return output;
  }

  /**
   * Format multi-output GLM summary
   */
  _summaryMultiOutput(alpha = 0.05) {
    const _confidence = ((1 - alpha) * 100).toFixed(0);

    let output = `\nMulti-Output GLM\n`;
    output += `Family: ${this.params.family}, Link: ${this.params.link}\n`;

    if (this._isMultinomial) {
      // True multinomial (joint optimization)
      if (this._model && !this._models) {
        return this._summaryTrueMultinomial(alpha);
      }

      // Old K-1 separate models
      output += `Type: Multinomial Logit (K-1=${this._targetNames.length} models for K=${
        this._targetNames.length + 1
      } classes)\n`;
      output += `Targets: ${this._targetNames.join(', ')} (+ reference category)\n\n`;
      output += `Note: Coefficients represent log-odds relative to the reference category.\n`;
    } else {
      output += `Type: Independent targets (${this._targetNames.length} separate models)\n`;
      output += `Targets: ${this._targetNames.join(', ')}\n\n`;
      output +=
        `⚠️  Note: Targets are modeled independently. Correlations between targets are not considered.\n`;
    }
    output += '\n';

    // Show summary for each target model
    for (const [targetName, model] of Object.entries(this._models)) {
      output += `${'='.repeat(70)}\n`;
      output += `Model for target: ${targetName}\n`;
      output += `${'='.repeat(70)}\n`;
      output += model.summary({ alpha });
      output += '\n';
    }

    return output;
  }

  /**
   * Format true multinomial logistic regression summary
   */
  _summaryTrueMultinomial(alpha = 0.05) {
    const m = this._model;
    const K = m.K;
    const z = this._getZCritical(alpha);

    let output = `\nMultinomial Logistic Regression\n`;
    output += `Family: multinomial, Link: softmax\n`;
    output += `Classes: K=${K} (reference + ${K - 1} modeled)\n`;

    // Show reference class name if available (from _fitMultinomial)
    if (this._classes && this._classes.length > 0) {
      output += `Reference class: ${this._classes[0]}\n`;
      output += `Modeled classes: ${this._targetNames.join(', ')}\n\n`;
    } else {
      // Fallback to old behavior (when fit with manual indicators)
      output += `Targets: ${this._targetNames.join(', ')} (reference category: all zeros)\n\n`;
    }

    // Coefficients for each class
    const labels = this._getCoefLabels();
    const longestLabel = labels.length ? Math.max(...labels.map((label) => label.length)) : 0;
    const labelPadding = Math.max(15, longestLabel + 2);

    // Pre-compute all formatted values to determine column widths
    const allFormattedRows = [];
    for (let k = 0; k < K - 1; k++) {
      for (let j = 0; j < m.p; j++) {
        const lower = (m.coefficients[k][j] - z * m.standardErrors[k][j]).toFixed(3);
        const upper = (m.coefficients[k][j] + z * m.standardErrors[k][j]).toFixed(3);
        allFormattedRows.push({
          est: m.coefficients[k][j].toFixed(6),
          se: m.standardErrors[k][j].toFixed(6),
          z: (m.coefficients[k][j] / m.standardErrors[k][j]).toFixed(3),
          ci: `[${lower}, ${upper}]`
        });
      }
    }

    // Calculate column widths
    const estWidth = Math.max(8, ...allFormattedRows.map(r => r.est.length));
    const seWidth = Math.max(9, ...allFormattedRows.map(r => r.se.length));
    const zWidth = Math.max(7, ...allFormattedRows.map(r => r.z.length));

    for (let k = 0; k < K - 1; k++) {
      const className = this._targetNames[k];
      output += `${'='.repeat(70)}\n`;
      output += `Class: ${className} (vs reference)\n`;
      output += `${'='.repeat(70)}\n`;

      const headerPadding = ''.padEnd(labelPadding);
      output += `${headerPadding}${'Estimate'.padStart(estWidth)}  ${'Std.Error'.padStart(seWidth)}  ${'z value'.padStart(zWidth)}    ${intervalHeader(alpha)}\n`;

      for (let j = 0; j < m.p; j++) {
        const rowIdx = k * m.p + j;
        const label = labels[j].padEnd(labelPadding);
        const est = allFormattedRows[rowIdx].est.padStart(estWidth);
        const se = allFormattedRows[rowIdx].se.padStart(seWidth);
        const zval = allFormattedRows[rowIdx].z.padStart(zWidth);

        output += `${label} ${est}  ${se}  ${zval}  ${allFormattedRows[rowIdx].ci}\n`;
      }
      output += '\n';
    }

    output += `${'='.repeat(70)}\n`;
    output += `Model Fit\n`;
    output += `${'='.repeat(70)}\n`;
    output += `Null Deviance: ${m.nullDeviance.toFixed(4)}\n`;
    output += `Residual Deviance: ${m.deviance.toFixed(4)}\n`;
    output += `AIC: ${m.aic.toFixed(2)}\n`;
    output += `BIC: ${m.bic.toFixed(2)}\n`;
    output += `Pseudo R²: ${m.pseudoR2.toFixed(4)}\n`;
    output += `Log-Likelihood: ${m.logLikelihood.toFixed(4)}\n`;
    output += `Iterations: ${m.iterations}, Converged: ${m.converged}\n`;
    output += `Number of observations: ${m.n}\n`;
    output += `Number of parameters: ${m.nParams}\n`;
    output += this._warningLines();

    return output;
  }

  /**
   * The separation and convergence warnings of this fit and of its per-class
   * models, one "Warning:" line each, for the end of a text summary.
   * @returns {string}
   * @private
   */
  _warningLines() {
    const own = this._warnings.map((w) => ({ ...w, label: '' }));
    const nested = Object.entries(this._models ?? {}).flatMap(([name, model]) =>
      (model?._warnings ?? []).map((w) => ({ ...w, label: `${name}: ` })));
    return [...own, ...nested]
      .filter((w) => w.type === 'separation' || w.type === 'convergence')
      .map((w) => `Warning: ${w.label}${w.message.split('\n')[0].replace(/^⚠️\s*/, '')}\n`)
      .join('');
  }

  /**
   * Format GLM summary as HTML for Jupyter
   */
  _summaryGLMHTML() {
    const m = this._model;
    const family = m.family;
    const link = m.link;

    let html = '<div style="font-family: monospace; white-space: pre;">';

    // Show warnings if any
    if (this.hasWarnings()) {
      const warnings = this.getWarnings();
      html += '<div style="padding: 0.75em; margin-bottom: 1em; background: #fff3cd; border: 1px solid #ffc107; border-radius: 4px;">';
      html += `<strong style="color: #856404;">⚠️ ${warnings.length} Warning${warnings.length > 1 ? 's' : ''}</strong>`;
      html += '<ul style="margin: 0.5em 0; padding-left: 1.5em;">';
      warnings.forEach(w => {
        const firstLine = w.message.split('\n')[0];
        html += `<li><strong>${w.type}:</strong> ${firstLine}</li>`;
      });
      html += '</ul></div>';
    }

    html += '<h3>Generalized Linear Model</h3>';
    html += `<p><strong>Family:</strong> ${family}, <strong>Link:</strong> ${link}</p>`;

    html += '<h4>Coefficients:</h4>';
    html += '<table style="border-collapse: collapse; font-family: monospace;">';
    html += '<tr style="border-bottom: 1px solid #ccc;">';
    html += '<th style="text-align: left; padding: 5px;"></th>';
    html += '<th style="text-align: right; padding: 5px;">Estimate</th>';
    html += '<th style="text-align: right; padding: 5px;">Std.Error</th>';
    const { statistic, interval, rows } = this._coefficientTable(this.params.alpha);
    html += `<th style="text-align: right; padding: 5px;">${statistic} value</th>`;
    html += `<th style="text-align: right; padding: 5px;">Pr(&gt;|${statistic}|)</th>`;
    html += `<th style="text-align: left; padding: 5px;">${interval}</th>`;
    html += '</tr>';

    for (const row of rows) {
      html += '<tr>';
      html += `<td style="text-align: left; padding: 5px;">${row.label}</td>`;
      html += `<td style="text-align: right; padding: 5px;">${row.estimate.toFixed(6)}</td>`;
      html += `<td style="text-align: right; padding: 5px;">${row.se.toFixed(6)}</td>`;
      html += `<td style="text-align: right; padding: 5px;">${row.value.toFixed(3)}</td>`;
      html += `<td style="text-align: right; padding: 5px;">${formatP(row.p).replace('<', '&lt;')}</td>`;
      html += `<td style="text-align: left; padding: 5px;">[${row.lower.toFixed(3)}, ${row.upper.toFixed(3)}]</td>`;
      html += '</tr>';
    }
    html += '</table>';

    html += '<h4>Model Fit:</h4>';
    html += '<table style="font-family: monospace;">';
    html += `<tr><td>Null Deviance:</td><td>${m.nullDeviance.toFixed(4)} on ${
      m.dfNull ?? m.n - 1
    } degrees of freedom</td></tr>`;
    html += `<tr><td>Residual Deviance:</td><td>${
      m.deviance.toFixed(4)
    } on ${m.dfResidual} degrees of freedom</td></tr>`;
    html += `<tr><td>AIC:</td><td>${m.aic.toFixed(2)}</td></tr>`;
    html += `<tr><td>BIC:</td><td>${m.bic.toFixed(2)}</td></tr>`;
    html += `<tr><td>Dispersion:</td><td>${m.dispersion.toFixed(4)}</td></tr>`;
    html += `<tr><td>Pseudo R²:</td><td>${m.pseudoR2.toFixed(4)}</td></tr>`;
    html += `<tr><td>Iterations:</td><td>${m.iterations}, Converged: ${m.converged}</td></tr>`;
    html += '</table>';
    html += '</div>';

    return html;
  }

  /**
   * Format GLMM summary as lme4's: lmer with t values and no p-values, glmer
   * with z values and Wald p-values
   */
  _summaryGLMM(alpha = 0.05) {
    const m = this._model;
    const family = m.family;
    const link = m.link;
    // lme4 labels the Wald statistic of an lmer fit "t value" and gives no
    // p-value (no agreed df); glmer's is "z value" with Pr(>|z|)
    const lmer = family === 'gaussian';
    const statistic = lmer ? 't' : 'z';
    const p = lmer ? null : this.pvalues();

    let output = `\nGeneralized Linear Mixed Model\n`;
    output += family === 'gaussian'
      ? `Fit by ${m.REML ? 'REML' : 'maximum likelihood'}, as lme4's lmer\n`
      : `Fit by maximum likelihood (Laplace approximation), as lme4's glmer\n`;
    output += `Family: ${family}, Link: ${link}\n\n`;

    output += `Fixed Effects:\n`;

    const labels = this._getCoefLabels();
    const cis = this.confint(alpha);

    // Calculate dynamic column widths based on actual data
    const longestLabel = labels.length ? Math.max(...labels.map((label) => label.length)) : 0;
    const labelPadding = Math.max(15, longestLabel + 2);

    // Format all values first to determine column widths
    const formattedRows = [];
    for (let i = 0; i < m.fixedEffects.length; i++) {
      formattedRows.push({
        label: labels[i],
        est: m.fixedEffects[i].toFixed(6),
        se: m.standardErrors[i].toFixed(6),
        z: (m.fixedEffects[i] / m.standardErrors[i]).toFixed(3),
        p: p ? formatP(p[i]) : null,
        ci: `[${cis[i].lower.toFixed(3)}, ${cis[i].upper.toFixed(3)}]`
      });
    }
    const pName = `Pr(>|${statistic}|)`;

    // Calculate column widths
    const estWidth = Math.max(8, ...formattedRows.map(r => r.est.length));
    const seWidth = Math.max(9, ...formattedRows.map(r => r.se.length));
    const zWidth = Math.max(7, ...formattedRows.map(r => r.z.length));
    const pWidth = p ? Math.max(pName.length, ...formattedRows.map(r => r.p.length)) : 0;

    // Header; the interval is confint()'s, Wald with normal quantiles
    const headerPadding = ''.padEnd(labelPadding);
    output += `${headerPadding}${'Estimate'.padStart(estWidth)}  ${'Std.Error'.padStart(seWidth)}  ${
      `${statistic} value`.padStart(zWidth)
    }${p ? `  ${pName.padStart(pWidth)}` : ''}    ${intervalHeader(alpha)}\n`;

    // Data rows
    for (const row of formattedRows) {
      const label = row.label.padEnd(labelPadding);
      const est = row.est.padStart(estWidth);
      const se = row.se.padStart(seWidth);
      const z = row.z.padStart(zWidth);

      output += `${label} ${est}  ${se}  ${z}${p ? `  ${row.p.padStart(pWidth)}` : ''}  ${row.ci}\n`;
    }

    output += `\nRandom Effects:\n`;
    const rows = randomEffectRows(m);
    const gw = Math.max(8, ...rows.map((r) => r.group.length));
    const nw = Math.max(11, ...rows.map((r) => r.name.length));
    output += ` ${'Groups'.padEnd(gw)} ${'Name'.padEnd(nw)} ${'Variance'.padStart(10)} ${'Std.Dev.'.padStart(10)}  Corr\n`;
    for (const r of rows) {
      output += ` ${r.group.padEnd(gw)} ${r.name.padEnd(nw)} ${formatNumber(r.variance).padStart(10)} ${
        formatNumber(Math.sqrt(r.variance)).padStart(10)
      }  ${r.corr.map((c) => c.toFixed(2)).join(' ')}\n`;
    }

    const groups = [...new Map(m.groupInfo.map((g) => [g.group, g.nGroups])).entries()]
      .map(([g, k]) => `${g}, ${k}`).join('; ');
    output += `\nNumber of obs: ${m.n}, groups: ${groups}\n`;
    if (this._omitted?.length) {
      output += `  (${this._omitted.length} observations deleted due to missingness)\n`;
    }
    if (m.REML) output += `REML criterion: ${m.REMLcriterion.toFixed(2)}\n`;
    output += `AIC: ${m.aic.toFixed(2)}, BIC: ${m.bic.toFixed(2)}\n`;
    output += `Log-Likelihood: ${m.logLikelihood.toFixed(2)} (df = ${m.df})${m.REML ? ', REML' : ''}\n`;
    output += `Converged: ${m.converged}\n`;
    for (const message of m.messages || []) output += `Note: ${message}\n`;

    output += `\n⚠️  Note: p-values for fixed effects in mixed models are based on\n`;
    output += `    questionable assumptions, can be misleading, and there is no single\n`;
    output += `    universally agreed, correct method for computing them in the\n`;
    output += `    frequentist mixed-effects framework. Prefer effect estimates ± CIs\n`;
    output += `    and variance components.\n`;

    return output;
  }

  /**
   * Format GLMM summary as HTML for Jupyter
   */
  _summaryGLMMHTML() {
    const m = this._model;
    const family = m.family;
    const link = m.link;

    let html = '<div style="font-family: monospace; white-space: pre;">';

    // Show warnings if any
    if (this.hasWarnings()) {
      const warnings = this.getWarnings();
      html += '<div style="padding: 0.75em; margin-bottom: 1em; background: #fff3cd; border: 1px solid #ffc107; border-radius: 4px;">';
      html += `<strong style="color: #856404;">⚠️ ${warnings.length} Warning${warnings.length > 1 ? 's' : ''}</strong>`;
      html += '<ul style="margin: 0.5em 0; padding-left: 1.5em;">';
      warnings.forEach(w => {
        const firstLine = w.message.split('\n')[0];
        html += `<li><strong>${w.type}:</strong> ${firstLine}</li>`;
      });
      html += '</ul></div>';
    }

    html += '<h3>Generalized Linear Mixed Model</h3>';
    html += `<p><strong>Family:</strong> ${family}, <strong>Link:</strong> ${link}</p>`;

    html += '<h4>Fixed Effects:</h4>';
    html += '<table style="border-collapse: collapse; font-family: monospace;">';
    html += '<tr style="border-bottom: 1px solid #ccc;">';
    html += '<th style="text-align: left; padding: 5px;"></th>';
    html += '<th style="text-align: right; padding: 5px;">Estimate</th>';
    html += '<th style="text-align: right; padding: 5px;">Std.Error</th>';
    // As lme4: lmer "t value" without p-values, glmer "z value" and Pr(>|z|)
    const statistic = family === 'gaussian' ? 't' : 'z';
    const p = family === 'gaussian' ? null : this.pvalues();
    const cis = this.confint(this.params.alpha);
    html += `<th style="text-align: right; padding: 5px;">${statistic} value</th>`;
    if (p) html += `<th style="text-align: right; padding: 5px;">Pr(&gt;|${statistic}|)</th>`;
    html += `<th style="text-align: left; padding: 5px;">${intervalHeader(this.params.alpha)}</th>`;
    html += '</tr>';

    const labels = this._getCoefLabels();
    for (let i = 0; i < m.fixedEffects.length; i++) {
      const label = labels[i];
      const est = m.fixedEffects[i].toFixed(6);
      const se = m.standardErrors[i].toFixed(6);
      const z = (m.fixedEffects[i] / m.standardErrors[i]).toFixed(3);
      const ci = `[${cis[i].lower.toFixed(3)}, ${cis[i].upper.toFixed(3)}]`;

      html += '<tr>';
      html += `<td style="text-align: left; padding: 5px;">${label}</td>`;
      html += `<td style="text-align: right; padding: 5px;">${est}</td>`;
      html += `<td style="text-align: right; padding: 5px;">${se}</td>`;
      html += `<td style="text-align: right; padding: 5px;">${z}</td>`;
      if (p) html += `<td style="text-align: right; padding: 5px;">${formatP(p[i]).replace('<', '&lt;')}</td>`;
      html += `<td style="text-align: left; padding: 5px;">${ci}</td>`;
      html += '</tr>';
    }
    html += '</table>';

    html += '<h4>Random Effects:</h4>';
    html += '<table style="border-collapse: collapse; font-family: monospace;">';
    html += '<tr style="border-bottom: 1px solid #ccc;">';
    html += '<th style="text-align: left; padding: 5px;">Groups</th>';
    html += '<th style="text-align: left; padding: 5px;">Name</th>';
    html += '<th style="text-align: right; padding: 5px;">Variance</th>';
    html += '<th style="text-align: right; padding: 5px;">Std.Dev.</th>';
    html += '</tr>';

    for (const r of randomEffectRows(m)) {
      html += '<tr>';
      html += `<td style="text-align: left; padding: 5px;">${r.group}</td>`;
      html += `<td style="text-align: left; padding: 5px;">${r.name}</td>`;
      html += `<td style="text-align: right; padding: 5px;">${formatNumber(r.variance)}</td>`;
      html += `<td style="text-align: right; padding: 5px;">${formatNumber(Math.sqrt(r.variance))}</td>`;
      html += '</tr>';
    }
    html += '</table>';

    const groups = [...new Map(m.groupInfo.map((g) => [g.group, g.nGroups])).entries()]
      .map(([g, k]) => `${g}, ${k}`).join('; ');
    html += '<h4>Model Fit:</h4>';
    html += '<table style="font-family: monospace;">';
    html += `<tr><td>Number of obs:</td><td>${m.n}, groups: ${groups}</td></tr>`;
    html += `<tr><td>AIC:</td><td>${m.aic.toFixed(2)}</td></tr>`;
    html += `<tr><td>BIC:</td><td>${m.bic.toFixed(2)}</td></tr>`;
    html += `<tr><td>Log-Likelihood:</td><td>${m.logLikelihood.toFixed(2)}</td></tr>`;
    html += `<tr><td>Converged:</td><td>${m.converged}</td></tr>`;
    html += '</table>';

    html += '<p style="font-size: 0.9em; color: #666; margin-top: 10px;">';
    html +=
      '⚠️ Note: p-values for fixed effects in mixed models are based on questionable assumptions, ';
    html +=
      'can be misleading, and there is no single universally agreed, correct method for computing them ';
    html +=
      'in the frequentist mixed-effects framework. Prefer effect estimates ± CIs and variance components.';
    html += '</p>';
    html += '</div>';

    return html;
  }

  /**
   * Get coefficient labels
   */
  _getCoefLabels() {
    const labels = [];

    if (this._model.intercept) {
      labels.push('(Intercept)');
    }

    if (this._columnsX) {
      // Avoid double-adding (Intercept) when _columnsX already includes it
      // (happens with formula-fitted models where intercept is in the design matrix)
      const cols = this._columnsX.filter((c) => c !== '(Intercept)' || !this._model.intercept);
      labels.push(...cols);
    } else {
      const nCoef = this._isMixed
        ? this._model.fixedEffects.length
        : this._model.coefficients.length;
      const start = this._model.intercept ? 1 : 0;
      for (let i = start; i < nCoef; i++) {
        labels.push(`X${i}`);
      }
    }

    return labels;
  }

  /**
   * R² for the continuous families, accuracy (0.5 threshold) for binomial
   * and multiclass: `score({ data })` on a table, or `score(yTrue, yPred)`.
   * @param {any} yTrue - Table `{ data }`, or observed values
   * @param {any} [yPred] - Predictions, with observed values
   * @returns {number}
   */
  score(yTrue, yPred) {
    // If called with table-style input
    if (arguments.length === 1 && typeof yTrue === 'object' && yTrue.data) {
      const predictions = this.predict(yTrue);

      // For multiclass, extract target directly (don't encode to numbers)
      if (this._isMulticlass) {
        const yColumn = yTrue.y || this._columnY;
        yTrue = yTrue.data.map((row) => row[yColumn]);
        yPred = predictions;
      } else {
        // predict() gives one value per input row (NaN where a predictor is
        // missing); score the complete rows.
        let observed, kept, nSource;
        if (this._formula && !yTrue.X) {
          const design = this._formulaDesign(yTrue.data);
          observed = this._responseLevels
            ? design.y.map((v) => (typeof v === 'boolean' ? +v : levelLabel(v) === this._responseLevels[0] ? 0 : 1))
            : design.y;
          kept = design.rowIndices;
          nSource = design.rows.length + design.omitted.length;
        } else {
          const prepared = prepareXY({
            X: yTrue.X || this._columnsX,
            y: yTrue.y || this._columnY,
            data: yTrue.data,
            omit_missing: true,
          });
          observed = prepared.y;
          kept = prepared.validIndices;
          nSource = prepared.sourceLength;
        }
        yTrue = observed;
        yPred = predictions.length === nSource && kept.length !== nSource
          ? kept.map((i) => predictions[i])
          : predictions;
      }
    }

    const family = this.params.family.toLowerCase();

    if (this._isMulticlass || family === 'binomial') {
      // Classification accuracy (multiclass or binary)
      const correct = yTrue.reduce((sum, yi, i) => {
        let pred = yPred[i];

        // Handle binary case
        if (!this._isMulticlass && typeof pred === 'number') {
          pred = pred >= 0.5 ? 1 : 0;
        }

        return sum + (yi === pred ? 1 : 0);
      }, 0);
      return correct / yTrue.length;
    } else {
      // R² for continuous families
      const yMean = mean(yTrue);
      const ssTot = yTrue.reduce((sum, yi) => sum + Math.pow(yi - yMean, 2), 0);
      const ssRes = yTrue.reduce((sum, yi, i) => sum + Math.pow(yi - yPred[i], 2), 0);
      return 1 - ssRes / ssTot;
    }
  }

  /**
   * The fitted model as a plain object, for `JSON.stringify`; `GLM.fromJSON` restores it.
   * @returns {Object}
   */
  toJSON() {
    return {
      __class__: 'GLM',
      params: this.params,
      fitted: this.fitted,
      // NaN and ±Infinity (a perfect fit's logLik) survive JSON
      model: encodeState(this._model, 'model'),
      models: this._models
        ? Object.fromEntries(
          Object.entries(this._models).map(([cls, model]) => [cls, model.toJSON()]),
        )
        : null,
      classes: this._classes,
      targetNames: this._targetNames,
      isMulticlass: this._isMulticlass,
      isMultiOutput: this._isMultiOutput,
      isMultinomial: this._isMultinomial,
      isMixed: this._isMixed,
      columnsX: this._columnsX,
      columnY: this._columnY,
      formula: this._formula ?? null,
      omitted: this._omitted ?? null,
      xlevels: this._xlevels ?? null,
      formulaIntercept: this._formulaIntercept ?? null,
      responseLevels: this._responseLevels ?? null,
    };
  }

  /**
   * A GLM from `toJSON()`'s object.
   * @param {Object} obj
   * @returns {GLM}
   */
  static fromJSON(obj) {
    return withoutOptionCheck(() => {
      const instance = new GLM(obj.params);
      instance.fitted = obj.fitted;
      instance._model = decodeState(obj.model);
      instance._classes = obj.classes;
      instance._targetNames = obj.targetNames;
      instance._isMulticlass = obj.isMulticlass;
      instance._isMultiOutput = obj.isMultiOutput;
      instance._isMultinomial = obj.isMultinomial;
      instance._isMixed = obj.isMixed;
      instance._columnsX = obj.columnsX;
      instance._columnY = obj.columnY;
      if (obj.formula) instance._formula = obj.formula;
      if (obj.omitted) instance._omitted = obj.omitted;
      if (obj.xlevels) instance._xlevels = obj.xlevels;
      if (obj.formulaIntercept != null) instance._formulaIntercept = obj.formulaIntercept;
      if (obj.responseLevels) instance._responseLevels = obj.responseLevels;

      // Deserialize multiclass/multi-output models
      if (obj.models) {
        instance._models = {};
        for (const [cls, modelJSON] of Object.entries(obj.models)) {
          instance._models[cls] = GLM.fromJSON(modelJSON);
        }
      }

      return instance;
  
    });
  }
}

// Attach static methods for functional API compatibility
import * as glmFunctional from '../glm.js';
Object.assign(GLM, glmFunctional);
