/**
 * Hyperparameter tuning utilities
 * GridSearchCV and RandomSearchCV for model selection
 */

import { crossValidate, foldStatistics, kFold } from './validation.js';
import { collectFits, runFits, wantsWorkers } from './deferredFits.js';
import { random as seededRandom, setSeed } from './utils.js';
import { prepareXY } from '../core/table.js';

function resolveSearchFolds(dataX, dataY, k, shuffle, providedFolds) {
  if (Array.isArray(providedFolds) && providedFolds.length > 0) {
    return providedFolds;
  }
  return kFold(dataX, dataY, k, shuffle);
}

/**
 * What `GridSearchCV` and `RandomSearchCV` return: the best parameters, their
 * mean score, the model refit on all the data with them, and each candidate's
 * fold scores (a failed one has `meanScore: -Infinity` and `error`).
 * @typedef {{bestParams: Object|null, bestScore: number, bestModel: any, results: Array<{params: Object,
 *   meanScore: number, stdScore: number, scores?: number[], error?: string}>}} SearchResult
 */

/**
 * Grid search: cross-validates every combination of `paramGrid` on the same
 * folds and refits the best (highest mean score) on all the data.
 *
 * With `workers` (an integer above 1, or 'auto') it returns a Promise of the
 * same result, and MLPRegressor fold fits (also in a Pipeline) run in parallel
 * through `nn.fitMany` (nn 0.2 or later), bit for bit the sequential fits;
 * other estimators fit in this thread.
 *
 * @param {(X: any[], y: any[], params: Object) => any} fitFn - Fits and returns a model
 * @param {(model: any, X: any[], y: any[]) => number} scoreFn - Higher is better
 * @param {any[][]|{data: Array<Object>, X: string[], y: string}} X - Feature matrix, or a table (then `y` is null;
 *   a label column reaches `fitFn` and `scoreFn` as the labels, not codes)
 * @param {any[]|null} y - Targets
 * @param {Object<string, any[]>} paramGrid - `{ name: [values] }`
 * @param {Object} [options]
 * @param {number} [options.k=5] - Folds
 * @param {boolean} [options.shuffle=true]
 * @param {number|null} [options.seed=null] - Seeds the fold shuffle (and the random draws)
 * @param {Array<{trainIndices: number[], testIndices: number[]}>} [options.folds] - Folds to use instead
 * @param {boolean} [options.verbose=true] - Log progress to the console
 * @param {number|'auto'} [options.workers=1] - Above 1 or 'auto': returns a Promise
 * @returns {SearchResult|Promise<SearchResult>}
 */
export function GridSearchCV(fitFn, scoreFn, X, y, paramGrid, options = {}) {
  const {
    k = 5,
    shuffle = true,
    seed = null,
    folds: providedFolds = null,
    verbose = true,
    workers,
  } = options;
  const parallel = wantsWorkers(workers, 'GridSearchCV');

  if (seed !== null) {
    setSeed(seed);
  }

  const { dataX, dataY } = normalizeTuningInput(X, y, 'GridSearchCV');

  // Generate all parameter combinations
  const paramCombinations = generateParamCombinations(paramGrid);

  if (verbose) {
    console.log(`GridSearchCV: ${paramCombinations.length} parameter combinations to try`);
  }

  // Build one shared fold split so every candidate is evaluated on identical folds
  const folds = resolveSearchFolds(dataX, dataY, k, shuffle, providedFolds);

  const search = { fitFn, scoreFn, dataX, dataY, folds, verbose, count: paramCombinations.length };
  const nextParams = (i) => paramCombinations[i];
  return parallel
    ? searchInWorkers(search, nextParams, workers)
    : searchSequentially(search, nextParams);
}

/**
 * Random search: cross-validates `nIter` parameter sets drawn from
 * `paramDistributions` on the same folds and refits the best (highest mean
 * score) on all the data; `workers` as for `GridSearchCV`.
 *
 * @param {(X: any[], y: any[], params: Object) => any} fitFn - Fits and returns a model
 * @param {(model: any, X: any[], y: any[]) => number} scoreFn - Higher is better
 * @param {any[][]|{data: Array<Object>, X: string[], y: string}} X - Feature matrix, or a table (then `y` is null;
 *   a label column reaches `fitFn` and `scoreFn` as the labels, not codes)
 * @param {any[]|null} y - Targets
 * @param {Object<string, any[]|{type: string}>} paramDistributions - `{ name: [values] }` (drawn uniformly) or
 *   `{ name: distributions.loguniform(1e-4, 1e-1) }`
 * @param {Object} [options]
 * @param {number} [options.nIter=20] - Parameter sets to try
 * @param {number} [options.k=5] - Folds
 * @param {boolean} [options.shuffle=true]
 * @param {number|null} [options.seed=null] - Seeds the fold shuffle (and the random draws)
 * @param {Array<{trainIndices: number[], testIndices: number[]}>} [options.folds] - Folds to use instead
 * @param {boolean} [options.verbose=true] - Log progress to the console
 * @param {number|'auto'} [options.workers=1] - Above 1 or 'auto': returns a Promise
 * @returns {SearchResult|Promise<SearchResult>}
 */
export function RandomSearchCV(fitFn, scoreFn, X, y, paramDistributions, options = {}) {
  const {
    nIter = 20,
    k = 5,
    shuffle = true,
    seed = null,
    folds: providedFolds = null,
    verbose = true,
    workers,
  } = options;
  const parallel = wantsWorkers(workers, 'RandomSearchCV');

  if (seed !== null) {
    setSeed(seed);
  }

  if (verbose) {
    console.log(`RandomSearchCV: ${nIter} random parameter combinations to try`);
  }

  const { dataX, dataY } = normalizeTuningInput(X, y, 'RandomSearchCV');

  // Build one shared fold split so every candidate is evaluated on identical folds
  const folds = resolveSearchFolds(dataX, dataY, k, shuffle, providedFolds);

  const search = { fitFn, scoreFn, dataX, dataY, folds, verbose, count: nIter };
  // Sample random parameters, one candidate at a time
  const nextParams = () => sampleParams(paramDistributions);
  return parallel
    ? searchInWorkers(search, nextParams, workers)
    : searchSequentially(search, nextParams);
}

/** One candidate's fold splits, built once per search. */
function foldSplits(dataX, dataY, folds) {
  return folds.map(({ trainIndices, testIndices }) => ({
    XTrain: trainIndices.map((i) => dataX[i]),
    yTrain: trainIndices.map((i) => dataY[i]),
    XTest: testIndices.map((i) => dataX[i]),
    yTest: testIndices.map((i) => dataY[i]),
  }));
}

function logCandidate(verbose, i, count, params) {
  if (verbose) {
    console.log(`\n[${i + 1}/${count}] Testing params:`, params);
  }
}

function logScore(verbose, meanScore, stdScore) {
  if (verbose) {
    console.log(`  Mean score: ${meanScore.toFixed(6)} ± ${stdScore.toFixed(6)}`);
  }
}

function logError(verbose, error) {
  if (verbose) {
    console.log(`  Error with params:`, error.message);
  }
}

function failedCandidate(params, error) {
  return { params: { ...params }, meanScore: -Infinity, stdScore: 0, error: error.message };
}

function logBest(verbose, bestParams, bestScore) {
  if (verbose) {
    console.log(`\nBest parameters found:`, bestParams);
    console.log(`Best cross-validation score: ${bestScore.toFixed(6)}`);
  }
}

/** Candidates one after another; the best so far is refit on all the data. */
function searchSequentially({ fitFn, scoreFn, dataX, dataY, folds, verbose, count }, nextParams) {
  let bestScore = -Infinity;
  let bestParams = null;
  let bestModel = null;
  const results = [];

  for (let i = 0; i < count; i++) {
    const params = nextParams(i);
    logCandidate(verbose, i, count, params);

    try {
      // Cross-validate with these parameters on the shared split
      const cvResult = crossValidate(
        (Xtrain, ytrain) => fitFn(Xtrain, ytrain, params),
        scoreFn,
        dataX,
        dataY,
        folds,
      );

      const { meanScore, stdScore } = cvResult;
      results.push({ params: { ...params }, meanScore, stdScore, scores: cvResult.scores });
      logScore(verbose, meanScore, stdScore);

      // Update best if better
      if (meanScore > bestScore) {
        bestScore = meanScore;
        bestParams = { ...params };
        // Fit model on full dataset with best params
        bestModel = fitFn(dataX, dataY, params);

        if (verbose) {
          console.log(`  *** New best score! ***`);
        }
      }
    } catch (error) {
      logError(verbose, error);
      results.push(failedCandidate(params, error));
    }
  }

  logBest(verbose, bestParams, bestScore);
  return { bestParams, bestScore, bestModel, results };
}

/**
 * Every candidate's folds built first, their nn fits collected and run
 * together with nn.fitMany, then scored in order; the best is refit once.
 */
async function searchInWorkers(search, nextParams, workers) {
  const { fitFn, scoreFn, dataX, dataY, folds, verbose, count } = search;
  const splits = foldSplits(dataX, dataY, folds);
  const candidates = [];

  for (let i = 0; i < count; i++) {
    const params = nextParams(i);
    logCandidate(verbose, i, count, params);
    const candidate = { params, folds: [], error: null };
    try {
      for (const f of splits) {
        const { value: model, jobs } = collectFits(() => fitFn(f.XTrain, f.yTrain, params));
        // A fold without an nn fit is scored at once, as on the sequential path
        candidate.folds.push(jobs.length ? { model, jobs } : { score: scoreFn(model, f.XTest, f.yTest) });
      }
    } catch (error) {
      candidate.error = error;
    }
    candidates.push(candidate);
  }

  try {
    await runFits(
      candidates.filter((c) => !c.error).flatMap((c) => c.folds.flatMap((f) => f.jobs ?? [])),
      workers,
    );
  } catch (_error) {
    // A fit failed in a worker: redo the search here, which records the
    // failure against its candidate as the sequential path does
    const sampled = candidates.map((c) => c.params);
    return searchSequentially(search, (i) => sampled[i]);
  }

  let bestScore = -Infinity;
  let bestParams = null;
  const results = [];
  for (const candidate of candidates) {
    const { params } = candidate;
    try {
      if (candidate.error) throw candidate.error;
      const scores = candidate.folds.map((f, j) =>
        f.jobs ? scoreFn(f.model, splits[j].XTest, splits[j].yTest) : f.score
      );
      const { meanScore, stdScore } = foldStatistics(scores);
      results.push({ params: { ...params }, meanScore, stdScore, scores });
      logScore(verbose, meanScore, stdScore);
      if (meanScore > bestScore) {
        bestScore = meanScore;
        bestParams = { ...params };
      }
    } catch (error) {
      logError(verbose, error);
      results.push(failedCandidate(params, error));
    }
  }

  // Fit model on full dataset with best params, here
  const bestModel = bestParams ? fitFn(dataX, dataY, bestParams) : null;
  logBest(verbose, bestParams, bestScore);
  return { bestParams, bestScore, bestModel, results };
}

/**
 * Generate all combinations from parameter grid
 * @param {Object} paramGrid
 * @returns {Array<Object>} Array of parameter combinations
 */
function generateParamCombinations(paramGrid) {
  const keys = Object.keys(paramGrid);
  if (keys.length === 0) return [{}];

  const combinations = [];

  function recurse(index, current) {
    if (index === keys.length) {
      combinations.push({ ...current });
      return;
    }

    const key = keys[index];
    const values = paramGrid[key];

    for (const value of values) {
      current[key] = value;
      recurse(index + 1, current);
    }
  }

  recurse(0, {});
  return combinations;
}

/**
 * Sample parameters from distributions
 * @param {Object} paramDistributions
 * @returns {Object} Sampled parameters
 */
function sampleParams(paramDistributions) {
  const params = {};

  for (const [key, distribution] of Object.entries(paramDistributions)) {
    if (Array.isArray(distribution)) {
      // Discrete uniform distribution
      const idx = Math.floor(seededRandom() * distribution.length);
      params[key] = distribution[idx];
    } else if (typeof distribution === 'object' && distribution.type) {
      // Distribution object
      params[key] = sampleFromDistribution(distribution);
    } else {
      throw new Error(`Invalid distribution for parameter ${key}`);
    }
  }

  return params;
}

/**
 * Sample from a distribution object
 * @param {Object} distribution - {type, ...params}
 * @returns {number} Sampled value
 */
function sampleFromDistribution(distribution) {
  const { type } = distribution;

  switch (type) {
    case 'uniform':
      return distribution.low + seededRandom() * (distribution.high - distribution.low);

    case 'loguniform': {
      const logLow = Math.log(distribution.low);
      const logHigh = Math.log(distribution.high);
      return Math.exp(logLow + seededRandom() * (logHigh - logLow));
    }

    case 'randint':
      return distribution.low + Math.floor(seededRandom() * (distribution.high - distribution.low));

    case 'choice': {
      const idx = Math.floor(seededRandom() * distribution.options.length);
      return distribution.options[idx];
    }

    default:
      throw new Error(`Unknown distribution type: ${type}`);
  }
}

/**
 * Parameter distributions for `RandomSearchCV`: `uniform(low, high)`,
 * `loguniform(low, high)`, `randint(low, high)` (an integer, `high` excluded)
 * and `choice(options)`.
 * @type {{uniform: (low: number, high: number) => Object, loguniform: (low: number, high: number) => Object,
 *   randint: (low: number, high: number) => Object, choice: (options: any[]) => Object}}
 */
export const distributions = {
  uniform: (low, high) => ({ type: 'uniform', low, high }),
  loguniform: (low, high) => ({ type: 'loguniform', low, high }),
  randint: (low, high) => ({ type: 'randint', low, high }),
  choice: (options) => ({ type: 'choice', options }),
};

function isTableDescriptor(input) {
  return (
    input &&
    typeof input === 'object' &&
    !Array.isArray(input) &&
    (input.data || input.rows)
  );
}

function normalizeTuningInput(X, y, context) {
  if (isTableDescriptor(X)) {
    if (Array.isArray(y)) {
      throw new Error(`${context}: when X is a table descriptor, omit the separate y array.`);
    }
    if (!X.y) {
      throw new Error(`${context}: table descriptors must include a y column name.`);
    }
    const prepared = prepareXY({
      X: X.X || X.columns,
      y: X.y,
      data: X.data || X.rows,
      naOmit: X.naOmit,
      omit_missing: X.omit_missing,
      encode: X.encode,
    });
    // A label column is coded by prepareXY; fitFn and scoreFn get the labels,
    // so the best model predicts labels
    const dataY = prepared.encoders.y ? prepared.encoders.y.inverseTransform(prepared.y) : prepared.y;
    return { dataX: prepared.X, dataY };
  }

  if (!Array.isArray(X) || !Array.isArray(y)) {
    throw new Error(`${context} expects array inputs for X and y`);
  }

  return { dataX: X, dataY: y };
}
