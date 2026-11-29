/**
 * Pipeline utilities for chaining preprocessing and models
 */

import { Estimator, registerSerializable } from '../core/estimators/estimator.js';
import { serializableClass, serializableName } from '../core/estimators/state.js';
import { prepareX, prepareXY } from '../core/table.js';
import { GLM } from '../stats/estimators/GLM.js';
// Loaded for their steps' registration, so a saved pipeline of them restores
import './estimators/MLPRegressor.js';
import './preprocessing.js';
import { kFold } from './validation.js';
import { collectFits, runFits, wantsWorkers } from './deferredFits.js';

// The GLM (defined in stats) as a step, a search's best estimator or a branch
registerSerializable({ GLM });

function isTableDescriptor(input) {
  return (
    input &&
    typeof input === 'object' &&
    !Array.isArray(input) &&
    (input.data || input.rows)
  );
}

/**
 * Chain of transformers ending in an estimator: `fit` fits and transforms
 * through each step in turn, `predict` transforms and predicts with the last.
 *
 * @example
 * const pipe = new ml.Pipeline([new ml.preprocessing.StandardScaler(), new stats.GLM()], { columns: ['x1', 'x2'] });
 * pipe.fit(rows, rows.map((r) => r.y));   // rows: [{ x1, x2, y }, ...]
 * pipe.predict(newRows);
 * const restored = ml.Pipeline.load(pipe.save());   // save(): a JSON string
 */
export class Pipeline extends Estimator {
  /**
   * @param {Array<Object>} steps - Objects with `fit`, then `transform` (all but the last) or `predict` (the last)
   * @param {Object} [options]
   * @param {string[]|null} [options.columns=null] - Feature order: `fit`, `transform` and `predict` then take row
   *   objects (any field order; a missing feature throws)
   */
  constructor(steps, { columns = null } = {}) {
    if (!Array.isArray(steps) || steps.length === 0) {
      throw new Error('Pipeline requires at least one step');
    }
    if (columns !== null && (!Array.isArray(columns) || columns.length === 0 ||
      Array.from(columns).some((column) => typeof column !== 'string' || column.length === 0) ||
      new Set(columns).size !== columns.length)) {
      throw new Error('Pipeline columns must be a non-empty array of unique feature names');
    }

    columns = columns?.slice() ?? null;
    super(columns === null ? { steps } : { steps, columns });
    this.steps = steps;
    this.columns = columns;
  }

  _prepareFeatures(X) {
    // Keep rows aligned with positional targets and predictions. A missing
    // numeric feature raises an error instead of silently dropping its row.
    return this.columns === null ? X : prepareX({ data: X, columns: this.columns, naOmit: false }).X;
  }

  /**
   * Fit every step, each on the output of the previous one.
   * @param {Array<any>} X - Feature matrix, or row objects with `columns`
   * @param {Array<any>|null} [y]
   * @returns {this}
   */
  fit(X, y = null) {
    let XTransformed = this._prepareFeatures(X);
    this.fitted = false;

    // Fit and transform through all but last step
    for (let i = 0; i < this.steps.length - 1; i++) {
      const step = this.steps[i];

      if (typeof step.fit !== 'function') {
        throw new Error(`Step ${i} must have a fit() method`);
      }

      step.fit(XTransformed, y);

      if (typeof step.transform === 'function') {
        XTransformed = step.transform(XTransformed);
      }
    }

    // Fit final step
    const finalStep = this.steps[this.steps.length - 1];
    if (typeof finalStep.fit === 'function') {
      finalStep.fit(XTransformed, y);
    }

    this.fitted = true;
    return this;
  }

  /**
   * Run `X` through every step's `transform`.
   * @param {Array<any>} X - Feature matrix, or row objects with `columns`
   * @returns {Array<any>}
   */
  transform(X) {
    this._ensureFitted('transform');

    let XTransformed = this._prepareFeatures(X);

    for (const step of this.steps) {
      if (typeof step.transform === 'function') {
        XTransformed = step.transform(XTransformed);
      }
    }

    return XTransformed;
  }

  /**
   * `fit`, then `transform`.
   * @param {Array<any>} X
   * @param {Array<any>|null} [y]
   * @returns {Array<any>}
   */
  fitTransform(X, y = null) {
    this.fit(X, y);
    return this.transform(X);
  }

  /**
   * Transform `X` through the steps and predict with the last.
   * @param {Array<any>} X - Feature matrix, or row objects with `columns`
   * @returns {Array<any>}
   */
  predict(X) {
    this._ensureFitted('predict');

    let XTransformed = this._prepareFeatures(X);

    // Transform through all but last step
    for (let i = 0; i < this.steps.length - 1; i++) {
      const step = this.steps[i];
      if (typeof step.transform === 'function') {
        XTransformed = step.transform(XTransformed);
      }
    }

    // Predict with final step
    const finalStep = this.steps[this.steps.length - 1];
    if (typeof finalStep.predict !== 'function') {
      throw new Error('Final step must have a predict() method');
    }

    return finalStep.predict(XTransformed);
  }

  /**
   * Get final estimator
   * @returns {Object} Final step
   */
  getFinalEstimator() {
    return this.steps[this.steps.length - 1];
  }

  /**
   * The fitted pipeline and its feature order as a plain object (`save()` gives
   * it as a JSON string). Steps may be any of ds's estimators and transformers
   * with `toJSON`, not objects of other classes.
   * @returns {Object}
   */
  toJSON() {
    this._ensureFitted('toJSON');
    return {
      format: 'ds/pipeline/1',
      columns: this.columns?.slice() ?? null,
      steps: this.steps.map((step, i) => {
        const name = serializableName(step?.constructor);
        if (!name || typeof step.toJSON !== 'function') {
          throw new Error(`Pipeline cannot serialize step ${i} (${step?.constructor?.name})`);
        }
        return { ...step.toJSON(), __class__: name };
      }),
    };
  }

  /**
   * A fitted pipeline from `toJSON()`'s object (`Pipeline.load(string)` reads `save()`'s string).
   * @param {Object} json
   * @returns {Pipeline}
   */
  static fromJSON(json) {
    if (json?.format !== 'ds/pipeline/1' || !Array.isArray(json.steps)) {
      throw new Error('Invalid pipeline format');
    }
    const steps = json.steps.map((state, i) => {
      const Step = serializableClass(state?.__class__);
      if (!Step || typeof Step.fromJSON !== 'function') {
        throw new Error(`Pipeline cannot restore step ${i} (${state?.__class__})`);
      }
      const step = Step.fromJSON(state);
      if (typeof step.isFitted === 'function' && !step.isFitted()) {
        throw new Error(`Pipeline cannot restore unfitted step ${i}`);
      }
      return step;
    });
    const pipeline = new Pipeline(steps, { columns: json.columns });
    pipeline.fitted = true;
    return pipeline;
  }
}

/**
 * Grid search as an estimator: cross-validates `estimatorFn(params)` for each
 * combination of `paramGrid` on the same unshuffled k folds, then refits the
 * best (highest mean score) on all the data. A table's label column is
 * decoded, so the candidates fit and are scored on the labels and `predict`
 * returns labels. After `fit`: `bestParams`,
 * `bestScore`, `bestEstimator`, `cvResults` (`[{ params, meanScore, scores }]`),
 * `getResults()` (sorted), `predict()`. See also `ml.tuning.GridSearchCV`.
 *
 * @example
 * const search = new ml.GridSearchCV((p) => new ml.KNNRegressor(p), { k: [1, 3, 5] }, ml.metrics.r2, 5);
 * search.fit(X, y);
 * search.bestParams;   // e.g. { k: 3 }
 */
export class GridSearchCV extends Estimator {
  /**
   * @param {(params: Object) => any} estimatorFn - Builds an unfitted estimator from one combination
   * @param {Object<string, any[]>} paramGrid - `{ name: [values] }`
   * @param {(yTrue: any[], yPred: any[]) => number} scoreFn - Higher is better (e.g. `ml.metrics.r2`)
   * @param {number|Array<{trainIndices: number[], testIndices: number[]}>} [cv=5] - Number of folds, or the folds
   * @param {Object} [options]
   * @param {number|'auto'} [options.workers=1] - Above 1 or 'auto': `fit` returns a Promise of `this`, and
   *   MLPRegressor fold fits (also in a Pipeline) run in workers through `nn.fitMany`, as the sequential fits
   */
  constructor(estimatorFn, paramGrid, scoreFn, cv = 5, { workers } = {}) {
    super({ cv });
    this.estimatorFn = estimatorFn;
    this.paramGrid = paramGrid;
    this.scoreFn = scoreFn;
    this.cv = cv;
    this.workers = workers;
    this.bestParams = null;
    this.bestScore = -Infinity;
    this.bestEstimator = null;
    this.cvResults = [];
  }

  /**
   * For `fromJSON`: the search's functions are not saved, so a restored
   * search predicts with its best estimator but cannot be fit again.
   * @protected
   */
  static _fromParams(params) {
    const restored = 'restored from JSON: give a new GridSearchCV the estimator and score functions';
    const missing = () => {
      throw new Error(`GridSearchCV ${restored}`);
    };
    return new this(missing, {}, missing, params.cv);
  }

  /**
   * Generate all parameter combinations
   * @private
   */
  _generateParamCombinations() {
    const keys = Object.keys(this.paramGrid);
    const values = keys.map((k) => this.paramGrid[k]);

    const combinations = [];

    const generate = (current, depth) => {
      if (depth === keys.length) {
        combinations.push({ ...current });
        return;
      }

      for (const value of values[depth]) {
        current[keys[depth]] = value;
        generate(current, depth + 1);
      }
    };

    generate({}, 0);
    return combinations;
  }

  /**
   * Run the search.
   * @param {any[][]|{data: Array<Object>, X: string[], y: string}} X - Feature matrix, or a table
   * @param {any[]} [y]
   * @returns {this|Promise<this>} A Promise with `workers`
   */
  fit(X, y) {
    let dataX = X;
    let dataY = y;

    if (isTableDescriptor(X)) {
      if (!X.y) {
        throw new Error('GridSearchCV.fit requires a y column when using table descriptors');
      }
      const prepared = prepareXY({
        X: X.X || X.columns,
        y: X.y,
        data: X.data || X.rows,
        naOmit: X.naOmit,
        omit_missing: X.omit_missing,
        encode: X.encode,
      });
      dataX = prepared.X;
      // A label column is coded by prepareXY; the candidates fit and are
      // scored on the labels, so the best estimator predicts labels
      dataY = prepared.encoders.y ? prepared.encoders.y.inverseTransform(prepared.y) : prepared.y;
      this._columns = prepared.columnsX;
      this._encodersX = Object.fromEntries(Object.entries(prepared.encoders).filter(([key]) => key !== 'y'));
    } else {
      this._columns = null;
      this._encodersX = null;
    }

    if (!Array.isArray(dataX) || !Array.isArray(dataY)) {
      throw new Error('GridSearchCV.fit expects array inputs for X and y');
    }

    this.bestParams = null;
    this.bestScore = -Infinity;
    this.bestEstimator = null;
    this.cvResults = [];

    const combinations = this._generateParamCombinations();
    const folds = Array.isArray(this.cv)
      ? this.cv
      : kFold(dataX, dataY, this.cv, false);
    const splits = folds.map((fold) => ({
      XTrain: fold.trainIndices.map((i) => dataX[i]),
      yTrain: fold.trainIndices.map((i) => dataY[i]),
      XTest: fold.testIndices.map((i) => dataX[i]),
      yTest: fold.testIndices.map((i) => dataY[i]),
    }));
    const score = (estimator, f) => this.scoreFn(f.yTest, estimator.predict(f.XTest));
    const record = (params, scores) => {
      const meanScore = scores.reduce((a, b) => a + b, 0) / scores.length;
      this.cvResults.push({ params, meanScore, scores });
      if (meanScore > this.bestScore) {
        this.bestScore = meanScore;
        this.bestParams = params;
      }
    };
    const finish = () => {
      // Fit best estimator on full data
      this.bestEstimator = this.estimatorFn(this.bestParams);
      this.bestEstimator.fit(dataX, dataY);
      this.fitted = true;
      return this;
    };

    if (!wantsWorkers(this.workers, 'GridSearchCV')) {
      // Cross-validation on the shared balanced folds
      for (const params of combinations) {
        record(params, splits.map((f) => {
          const estimator = this.estimatorFn(params);
          estimator.fit(f.XTrain, f.yTrain);
          return score(estimator, f);
        }));
      }
      return finish();
    }

    return (async () => {
      // Build every fold's estimator, collecting the nn fits, then fit those together
      const built = combinations.map((params) => splits.map((f) => {
        const { value: estimator, jobs } = collectFits(() => {
          const e = this.estimatorFn(params);
          e.fit(f.XTrain, f.yTrain);
          return e;
        });
        // A fold without an nn fit is scored at once, as on the sequential path
        return jobs.length ? { estimator, jobs } : { score: score(estimator, f) };
      }));
      await runFits(built.flat().flatMap((b) => b.jobs ?? []), this.workers);
      combinations.forEach((params, c) => {
        record(params, built[c].map((b, j) => (b.jobs ? score(b.estimator, splits[j]) : b.score)));
      });
      return finish();
    })();
  }

  /**
   * Predict with the refit best estimator: labels, also when `fit` read them
   * from a table column. After a table fit, a table `{ data }` is read with
   * the fit's columns.
   * @param {any} X
   * @returns {Array<any>}
   */
  predict(X) {
    this._ensureFitted('predict');
    if (this._columns && isTableDescriptor(X)) {
      X = prepareX({
        columns: X.X || X.columns || this._columns,
        data: X.data || X.rows,
        naOmit: X.naOmit,
        omit_missing: X.omit_missing,
        encoders: this._encodersX,
      }).X;
    }
    return this.bestEstimator.predict(X);
  }

  /**
   * Every combination's `{ params, meanScore, scores }`, best first.
   * @returns {Array<{params: Object, meanScore: number, scores: number[]}>}
   */
  getResults() {
    return [...this.cvResults].sort((a, b) => b.meanScore - a.meanScore);
  }
}

registerSerializable({ Pipeline, GridSearchCV });
