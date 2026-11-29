/**
 * Model Comparison Utilities
 *
 * Functions for comparing multiple GLM/GLMM models
 * Returns Observable-friendly tables and specifications
 */

import { special } from '@tangent.to/proba';

/** Parameters counted in a fit's AIC: `df`, or a multinomial fit's `nParams` */
const modelDf = (m) => m.df ?? m.nParams;

/**
 * Compare fitted `stats.GLM` models by AIC and BIC (warns when they were fitted
 * to different numbers of rows).
 * @param {Array<Object>} models - Fitted GLMs, named by their formula
 * @param {Object} [options]
 * @param {'aic'|'bic'|'both'} [options.criterion='aic'] - Sort key and best model (`'both'` sorts and picks
 *   by AIC, and `best.criterion` is `'aic'`)
 * @param {boolean} [options.sort=true]
 * @returns {{comparison: Array<Object>, warning: string|null, best: {name: string, criterion: string, value: number},
 *   table: Array<Object>}} `comparison`: per model `name`, `formula`, `family`, `n`, `df`, `logLik`, `aic`, `bic`,
 *   `deviance`, `pseudoR2`, `deltaAIC`, `deltaBIC`, `aicWeight` (unnormalized); `table`: the same as display rows
 */
export function compareModels(models, options = {}) {
  const {
    criterion = 'aic', // 'aic', 'bic', or 'both'
    sort = true
  } = options;

  if (!Array.isArray(models) || models.length === 0) {
    throw new Error('compareModels requires an array of fitted models');
  }

  // Extract model statistics
  const comparison = models.map((model, i) => {
    if (!model.fitted) {
      throw new Error(`Model ${i} must be fitted before comparison`);
    }

    const m = model._model;
    const name = model._name || model._formula || `Model ${i + 1}`;

    return {
      name,
      formula: model._formula || 'N/A',
      family: model.params.family,
      n: m.n,
      df: modelDf(m),
      logLik: m.logLikelihood,
      aic: m.aic,
      bic: m.bic,
      deviance: m.deviance,
      nullDeviance: m.nullDeviance ?? null,
      pseudoR2: m.pseudoR2 ?? null, // none for mixed models
      model // Keep reference for downstream use
    };
  });

  // 'both' reports both criteria and ranks by AIC
  const sortKey = criterion === 'both' ? 'aic' : criterion;

  // Sort by criterion if requested
  if (sort) {
    comparison.sort((a, b) => a[sortKey] - b[sortKey]);
  }

  // Compute delta values (difference from best model)
  const bestAIC = Math.min(...comparison.map(m => m.aic));
  const bestBIC = Math.min(...comparison.map(m => m.bic));

  comparison.forEach(m => {
    m.deltaAIC = m.aic - bestAIC;
    m.deltaBIC = m.bic - bestBIC;
    m.aicWeight = computeAICWeight(m.deltaAIC);
  });

  // Identify best model
  const bestModel = sortKey === 'bic'
    ? comparison.find(m => m.bic === bestBIC)
    : comparison.find(m => m.aic === bestAIC);

  // Information criteria are only comparable on the same rows (R's AIC()
  // warns in this case)
  const sizes = [...new Set(comparison.map((m) => m.n).filter((n) => n !== undefined))];
  const warning = sizes.length > 1
    ? `Models are not all fitted to the same number of observations (n = ${sizes.join(', ')}); ` +
      'their AIC and BIC are not comparable'
    : null;
  if (warning) console.warn(warning);

  return {
    comparison,
    warning,
    best: {
      name: bestModel.name,
      criterion: sortKey,
      value: bestModel[sortKey]
    },
    table: formatComparisonTable(comparison, criterion)
  };
}

/**
 * Compute Akaike weight for model selection
 * Higher weights indicate better support for the model
 */
function computeAICWeight(deltaAIC) {
  return Math.exp(-0.5 * deltaAIC);
}

/**
 * Format comparison results as a table object for Observable
 */
function formatComparisonTable(comparison, _criterion) {
  return comparison.map(m => ({
    Model: m.name,
    Formula: m.formula,
    Family: m.family,
    'Log-Lik': m.logLik.toFixed(2),
    'AIC': m.aic.toFixed(2),
    'Δ AIC': m.deltaAIC.toFixed(2),
    'AIC Weight': m.aicWeight.toFixed(3),
    'BIC': m.bic.toFixed(2),
    'Δ BIC': m.deltaBIC.toFixed(2),
    'Pseudo-R²': m.pseudoR2 === null ? 'NA' : m.pseudoR2.toFixed(3),
    'df': m.df
  }));
}

/**
 * Likelihood ratio test of two nested fitted `stats.GLM` models: twice the
 * log-likelihood difference against chi-squared (refuses different numbers of rows).
 * @param {Object} model1 - The smaller (nested) model
 * @param {Object} model2 - The larger model
 * @param {Object} [_options]
 * @returns {{statistic: number, df: number, pValue: number, significant: boolean,
 *   model1: {name: string, logLik: number, df: number}, model2: {name: string, logLik: number, df: number},
 *   summary: string}} `significant` is `pValue < 0.05`; `summary` is printable text
 */
export function likelihoodRatioTest(model1, model2, _options = {}) {
  if (!model1.fitted || !model2.fitted) {
    throw new Error('Both models must be fitted before comparison');
  }

  const m1 = model1._model;
  const m2 = model2._model;

  // Like R's anova(), refuse models fitted to different numbers of rows
  // (a formula fit drops the rows that are incomplete on its own variables)
  if (m1.n !== undefined && m2.n !== undefined && m1.n !== m2.n) {
    throw new Error(
      `Models were not all fitted to the same size of dataset (n = ${m1.n} and ${m2.n}); ` +
        'drop the incomplete rows on every model\'s variables before fitting',
    );
  }

  const [df1, df2] = [modelDf(m1), modelDf(m2)];

  // Check if models are nested (based on df)
  if (!(df1 < df2)) {
    throw new Error('Model 1 should be nested in Model 2 (fewer parameters)');
  }

  // Compute likelihood ratio test statistic
  const lrStatistic = 2 * (m2.logLikelihood - m1.logLikelihood);
  const dfDiff = df2 - df1;

  // Compute p-value from chi-square distribution
  const pValue = chiSquareSF(lrStatistic, dfDiff);

  return {
    statistic: lrStatistic,
    df: dfDiff,
    pValue,
    significant: pValue < 0.05,
    model1: {
      name: model1._name || model1._formula || 'Model 1',
      logLik: m1.logLikelihood,
      df: df1
    },
    model2: {
      name: model2._name || model2._formula || 'Model 2',
      logLik: m2.logLikelihood,
      df: df2
    },
    summary: formatLRTSummary(lrStatistic, dfDiff, pValue)
  };
}

/**
 * Format LRT results as string
 */
function formatLRTSummary(statistic, df, pValue) {
  const sigCode = pValue < 0.001 ? '***' : pValue < 0.01 ? '**' : pValue < 0.05 ? '*' : pValue < 0.1 ? '.' : '';

  return `
Likelihood Ratio Test
─────────────────────
LR statistic: ${statistic.toFixed(4)}
df: ${df}
p-value: ${pValue.toExponential(4)} ${sigCode}

Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
`.trim();
}

/**
 * Likelihood ratio tests between every pair of fitted `stats.GLM` models,
 * skipping pairs that cannot be tested.
 * @param {Array<Object>} models - Fitted GLMs, at least two
 * @param {Object} [_options]
 * @returns {{results: Array<Object>, table: Array<Object>}} `results`: `likelihoodRatioTest`'s output with the
 *   indices `model1`, `model2`, `nested`, `full`
 */
export function pairwiseLRT(models, _options = {}) {
  if (!Array.isArray(models) || models.length < 2) {
    throw new Error('pairwiseLRT requires at least 2 models');
  }

  const n = models.length;
  const results = [];

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const m1 = models[i];
      const m2 = models[j];

      // Determine which model is nested (has fewer parameters)
      const df1 = modelDf(m1._model);
      const df2 = modelDf(m2._model);

      let nested, full;
      if (df1 < df2) {
        nested = m1;
        full = m2;
      } else {
        nested = m2;
        full = m1;
      }

      try {
        const test = likelihoodRatioTest(nested, full);
        results.push({
          model1: i,
          model2: j,
          nested: nested === m1 ? i : j,
          full: full === m1 ? i : j,
          ...test
        });
      } catch (_e) {
        // Models not nested, skip
        continue;
      }
    }
  }

  return {
    results,
    table: formatPairwiseTable(results, models)
  };
}

/**
 * Format pairwise LRT results as table
 */
function formatPairwiseTable(results, models) {
  return results.map(r => ({
    'Nested Model': models[r.nested]._name || models[r.nested]._formula || `Model ${r.nested + 1}`,
    'Full Model': models[r.full]._name || models[r.full]._formula || `Model ${r.full + 1}`,
    'LR Statistic': r.statistic.toFixed(4),
    'df': r.df,
    'p-value': r.pValue.toExponential(4),
    'Significant': r.significant ? 'Yes' : 'No'
  }));
}

/**
 * Bar-chart specifications of the models' AIC or BIC and of their difference from the best.
 * @param {Array<Object>} models - Fitted `stats.GLM` models
 * @param {Object} [options]
 * @param {'aic'|'bic'|'both'} [options.criterion='aic'] - `'both'` plots AIC, as `compareModels` ranks by it
 * @param {number} [options.width=640]
 * @param {number} [options.height=400]
 * @returns {{criterion: Object, delta: Object, data: Array<Object>, best: Object}} Two plot specifications
 *   (`{ marks: [{ mark: 'barY', ... }], ... }`), their data and `compareModels`'s best
 */
export function modelSelectionPlot(models, options = {}) {
  const {
    width = 640,
    height = 400
  } = options;
  const criterion = options.criterion === 'both' ? 'aic' : (options.criterion ?? 'aic');

  const comparison = compareModels(models, { criterion, sort: true });

  const data = comparison.comparison.map((m, i) => ({
    model: m.name,
    value: m[criterion],
    delta: criterion === 'aic' ? m.deltaAIC : m.deltaBIC,
    weight: m.aicWeight,
    rank: i + 1
  }));

  // Main criterion plot
  const criterionPlot = {
    marks: [
      {
        mark: "barY",
        data,
        x: "model",
        y: "value",
        fill: "steelblue",
        tip: true
      },
      {
        mark: "ruleY",
        y: [Math.min(...data.map(d => d.value))],
        stroke: "red",
        strokeDasharray: "4,4"
      }
    ],
    x: { label: "Model", tickRotate: -45 },
    y: { label: criterion.toUpperCase(), grid: true },
    marginBottom: 80,
    width,
    height: height / 2,
    title: `Model Comparison by ${criterion.toUpperCase()}`,
    subtitle: "Lower values indicate better fit"
  };

  // Delta plot (difference from best)
  const deltaPlot = {
    marks: [
      {
        mark: "barY",
        data,
        x: "model",
        y: "delta",
        fill: d => d.delta < 2 ? "green" : d.delta < 7 ? "orange" : "red",
        tip: true
      },
      {
        mark: "ruleY",
        y: [0, 2, 7],
        stroke: ["red", "orange", "gold"],
        strokeDasharray: "4,4"
      }
    ],
    x: { label: "Model", tickRotate: -45 },
    y: { label: `Δ ${criterion.toUpperCase()}`, grid: true },
    marginBottom: 80,
    width,
    height: height / 2,
    title: `Model Uncertainty`,
    subtitle: "Δ < 2: substantial support; 2-7: some support; > 7: little support"
  };

  return {
    criterion: criterionPlot,
    delta: deltaPlot,
    data,
    best: comparison.best
  };
}

/**
 * Bar-chart specification of the models' normalized Akaike weights.
 * @param {Array<Object>} models - Fitted `stats.GLM` models
 * @param {Object} [options]
 * @param {number} [options.width=640]
 * @param {number} [options.height=300]
 * @returns {Object} Plot specification (`{ marks: [{ mark: 'barY', ... }], ... }`)
 */
export function aicWeightPlot(models, options = {}) {
  const { width = 640, height = 300 } = options;

  const comparison = compareModels(models, { sort: true });
  const data = comparison.comparison.map(m => ({
    model: m.name,
    weight: m.aicWeight,
    normalizedWeight: m.aicWeight / comparison.comparison.reduce((sum, c) => sum + c.aicWeight, 0)
  }));

  return {
    marks: [
      {
        mark: "barY",
        data,
        x: "model",
        y: "normalizedWeight",
        fill: "steelblue",
        tip: true
      }
    ],
    x: { label: "Model", tickRotate: -45 },
    y: { label: "Normalized AIC Weight", grid: true, domain: [0, 1] },
    marginBottom: 80,
    width,
    height,
    title: "Model Evidence (AIC Weights)",
    subtitle: "Relative likelihood each model is the best model"
  };
}

/**
 * Dot-and-interval plot specification comparing coefficients across models:
 * each model's coefficients (mixed models: fixed effects), named as in its
 * summary, with `confint()`'s Wald intervals. Multiclass models, which have
 * no single coefficient vector, are left out.
 * @param {Array<Object>} models - Fitted `stats.GLM` models
 * @param {Object} [options]
 * @param {number} [options.width=640]
 * @param {number} [options.height=400]
 * @returns {Object} Plot specification (`{ marks, ... }`)
 */
export function coefficientComparisonPlot(models, options = {}) {
  const { width = 640, height = 400 } = options;

  // Collect all coefficients across models
  const allData = [];

  models.forEach((model, modelIdx) => {
    const m = model._model;
    const name = model._name || model._formula || `Model ${modelIdx + 1}`;
    const coefficients = model.coefficients;

    // One-vs-rest and multinomial fits have no single coefficient vector
    if (!m || !Array.isArray(coefficients) || !coefficients.every(Number.isFinite)) return;

    const names = model._getCoefLabels();
    const cis = model.confint();
    coefficients.forEach((estimate, i) => {
      allData.push({
        model: name,
        coefficient: names[i],
        estimate,
        lower: cis[i].lower,
        upper: cis[i].upper,
        se: m.standardErrors ? m.standardErrors[i] : null
      });
    });
  });

  return {
    marks: [
      {
        mark: "ruleY",
        y: [0],
        stroke: "red",
        strokeDasharray: "4,4"
      },
      {
        mark: "errorbarX",
        data: allData.filter(d => d.lower !== null),
        x1: "lower",
        x2: "upper",
        y: "coefficient",
        stroke: "model",
        strokeWidth: 2
      },
      {
        mark: "dot",
        data: allData,
        x: "estimate",
        y: "coefficient",
        fill: "model",
        r: 4,
        tip: true
      }
    ],
    x: { label: "Coefficient estimate", grid: true },
    y: { label: "Coefficient" },
    color: { legend: true },
    width,
    height,
    title: "Coefficient Comparison Across Models",
    subtitle: "Points show estimates, bars show 95% confidence intervals"
  };
}

function buildStatsFolds(n, k = 5, shuffle = true, seed = null) {
  if (!Number.isInteger(k) || k < 2 || k > n) {
    throw new Error(`k must be between 2 and ${n}`);
  }

  let indices = Array.from({ length: n }, (_, i) => i);
  if (shuffle) {
    indices = shuffleArray(indices, seed);
  }

  const baseSize = Math.floor(n / k);
  const remainder = n % k;
  const folds = [];

  let cursor = 0;
  for (let i = 0; i < k; i++) {
    const size = baseSize + (i < remainder ? 1 : 0);
    const end = cursor + size;
    const testIndices = indices.slice(cursor, end);
    const trainIndices = [...indices.slice(0, cursor), ...indices.slice(end)];
    cursor = end;
    folds.push({ trainIndices, testIndices });
  }

  return folds;
}

/**
 * K-fold prediction error (lower is better) of `modelFactory()`'s models,
 * fitted with `fit(X, y)`; `ml.validation.crossValidate` takes any score.
 * @param {() => {fit: Function, predict: Function}} modelFactory - Returns a new unfitted model, such as `() => new stats.GLM()`
 * @param {any[][]} X - Predictor matrix
 * @param {number[]} y - Response
 * @param {Object} [options]
 * @param {number} [options.k=5] - Folds
 * @param {boolean} [options.shuffle=true]
 * @param {number|null} [options.seed=null]
 * @param {'mse'|'mae'|'rmse'|'deviance'} [options.metric='mse'] - `'deviance'` is the sum of squared errors
 * @param {Array<number[]|{trainIndices: number[], testIndices: number[]}>} [options.folds] - Folds to use
 *   instead (an array of test indices, or index pairs)
 * @returns {{scores: number[], mean: number, std: number, metric: string, k: number}}
 */
export function crossValidate(modelFactory, X, y, options = {}) {
  const {
    k = 5,
    shuffle = true,
    metric = 'mse', // 'mse', 'mae', 'deviance'
    seed = null,
    folds: providedFolds = null
  } = options;

  const n = y.length;
  const folds = Array.isArray(providedFolds) && providedFolds.length > 0
    ? providedFolds.map(f => {
        if (Array.isArray(f)) {
          const testSet = new Set(f);
          const trainIndices = [];
          for (let i = 0; i < n; i++) {
            if (!testSet.has(i)) trainIndices.push(i);
          }
          return { trainIndices, testIndices: f };
        }
        return f;
      })
    : buildStatsFolds(n, k, shuffle, seed);

  // Perform cross-validation
  const scores = [];

  for (const fold of folds) {
    const { trainIndices, testIndices } = fold;

    // Split data
    const Xtrain = trainIndices.map(idx => X[idx]);
    const ytrain = trainIndices.map(idx => y[idx]);
    const Xtest = testIndices.map(idx => X[idx]);
    const ytest = testIndices.map(idx => y[idx]);

    // Fit model
    const model = modelFactory();
    model.fit(Xtrain, ytrain);

    // Predict
    const predictions = model.predict(Xtest);

    // Compute score
    const score = computeMetric(ytest, predictions, metric);
    scores.push(score);
  }

  const mean = scores.reduce((a, b) => a + b, 0) / scores.length;
  const std = Math.sqrt(scores.reduce((sum, s) => sum + Math.pow(s - mean, 2), 0) / scores.length);

  return {
    scores,
    mean,
    std,
    metric,
    k: folds.length
  };
}

/**
 * `crossValidate` for several models on the same folds, sorted by mean score (lowest first).
 * @param {Array<() => {fit: Function, predict: Function}>} modelFactories
 * @param {any[][]} X
 * @param {number[]} y
 * @param {Object} [options] - As `crossValidate`'s
 * @returns {{results: Array<Object>, best: Object, table: Array<Object>}} `results`: `crossValidate`'s output
 *   with `model` ('Model 1', ...)
 */
export function crossValidateModels(modelFactories, X, y, options = {}) {
  const {
    k = 5,
    shuffle = true,
    seed = null,
    folds: providedFolds = null
  } = options;

  // Share one fold split across all candidate models
  const sharedFolds = Array.isArray(providedFolds) && providedFolds.length > 0
    ? providedFolds
    : buildStatsFolds(y.length, k, shuffle, seed);

  const sharedOptions = { ...options, folds: sharedFolds };

  const results = modelFactories.map((factory, i) => {
    const cv = crossValidate(factory, X, y, sharedOptions);
    return {
      model: `Model ${i + 1}`,
      ...cv
    };
  });

  // Sort by mean score (lower is better for MSE/MAE)
  results.sort((a, b) => a.mean - b.mean);

  return {
    results,
    best: results[0],
    table: results.map(r => ({
      Model: r.model,
      'Mean Score': r.mean.toFixed(4),
      'Std Dev': r.std.toFixed(4),
      'Min': Math.min(...r.scores).toFixed(4),
      'Max': Math.max(...r.scores).toFixed(4)
    }))
  };
}

// ============================================================================
// Helper Functions
// ============================================================================

/**
 * Chi-square upper tail, as R's pchisq(x, df, lower.tail = FALSE): the
 * regularized upper incomplete gamma of @tangent.to/proba, exact where
 * 1 - cdf would round to 0
 */
function chiSquareSF(x, df) {
  if (x <= 0) return 1;
  return special.gammaincc(df / 2, x / 2);
}

/**
 * Shuffle array with optional seed
 */
function shuffleArray(array, seed = null) {
  const arr = [...array];
  const random = seed !== null ? seededRandom(seed) : Math.random;

  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }

  return arr;
}

/**
 * Seeded random number generator (simple LCG)
 */
function seededRandom(seed) {
  let state = seed;
  return function() {
    state = (state * 1664525 + 1013904223) % 4294967296;
    return state / 4294967296;
  };
}

/**
 * Compute prediction metric
 */
function computeMetric(y, yhat, metric) {
  const n = y.length;

  switch (metric) {
    case 'mse':
      return y.reduce((sum, yi, i) => sum + Math.pow(yi - yhat[i], 2), 0) / n;

    case 'mae':
      return y.reduce((sum, yi, i) => sum + Math.abs(yi - yhat[i]), 0) / n;

    case 'rmse':
      return Math.sqrt(y.reduce((sum, yi, i) => sum + Math.pow(yi - yhat[i], 2), 0) / n);

    case 'deviance':
      // For Gaussian, deviance = sum of squared residuals
      return y.reduce((sum, yi, i) => sum + Math.pow(yi - yhat[i], 2), 0);

    default:
      throw new Error(`Unknown metric: ${metric}`);
  }
}
