/**
 * KMeans estimator - class wrapper around functional kmeans utilities
 *
 * Usage:
 *   const km = new KMeans({ k: 3 });
 *   km.fit({ data: penguins, columns: ['flipper_length_mm','body_mass_g'] });
 *   const labels = km.predict({ data: someTable, columns: ['flipper_length_mm','body_mass_g'] });
 *
 * The class accepts both numeric-array inputs and the declarative table-style objects
 * supported by the core table utilities.
 */

import { OPTIONS, TABLE_FIT_KEYS, checkOptions, withoutOptionCheck } from '../../core/estimators/options.js';
import { Estimator, registerSerializable } from '../../core/estimators/estimator.js';
import * as kmeansFn from '../kmeans.js';
import { prepareX } from '../../core/table.js';

/**
 * K-means clustering (Lloyd's algorithm, k-means++ start, Euclidean distance).
 *
 * Fit on numeric rows, `fit(X)`, or on a table (an array of row objects, or an
 * Arquero table), `fit({ data, columns })`. After `fit`: `labels` (cluster per
 * row, 0 to k - 1), `centroids`, `inertia` (within-cluster sum of squares),
 * `iterations`, `converged` (all also in `model`).
 *
 * @example
 * const rows = [{ x: 1, y: 1.1 }, { x: 1.2, y: 0.9 }, { x: 1, y: 1.1 },
 *   { x: 5, y: 5.1 }, { x: 5.1, y: 4.9 }, { x: 5, y: 5.1 }];
 * const km = new ml.KMeans({ k: 2, seed: 1 });
 * km.fit({ data: rows, columns: ['x', 'y'] });
 * km.labels;                    // [0, 0, 0, 1, 1, 1]
 * km.centroids;                 // [[1.07, 1.03], [5.03, 5.03]]
 * km.predict([[1, 1], [5, 5]]); // [0, 1]
 */
export class KMeans extends Estimator {
  /**
   * @param {Object} [params]
   * @param {number} [params.k=3] - Number of clusters
   * @param {number} [params.maxIter=300] - Maximum iterations
   * @param {number} [params.tol=1e-4] - Stop when the inertia changes by less than this
   * @param {number|null} [params.seed=null] - Seed of the k-means++ start; `null` uses `Math.random`
   */
  constructor(options = {}) {
    checkOptions('KMeans', options);
    const { k = 3, maxIter = 300, tol = 1e-4, seed = null } = options;
    super({ k, maxIter, tol, seed });
    this.k = k;
    this.maxIter = maxIter;
    this.tol = tol;
    this.seed = seed;

    // fitted model placeholder (result of kmeansFn.fit)
    this.model = null;
    this.fitted = false;
  }

  /**
   * Fit the model: `fit(X)` on numeric rows, or `fit({ data, columns })` on a table
   * (rows missing a value in `columns` are dropped). One run from one k-means++ start.
   * @param {Array<Array<number>>|Object} X - Numeric rows, or `{ data, columns }` (may also override `k`, ...)
   * @param {{k?: number, maxIter?: number, tol?: number, seed?: number|null}} [opts] - Overrides, with numeric rows
   * @returns {this}
   */
  fit(X, opts = {}) {
    // If invoked with a single options-object that contains `data` or `columns`,
    // forward as declarative call to the underlying function.
    let fitResult;
    if (
      X &&
      typeof X === 'object' &&
      !Array.isArray(X) &&
      (X.data || X.columns)
    ) {
      checkOptions('KMeans.fit', X, [...OPTIONS.KMeans, ...TABLE_FIT_KEYS]);
      const callOpts = {
        // pass through provided options, falling back to instance defaults
        k: X.k !== undefined ? X.k : this.k,
        maxIter: X.maxIter !== undefined ? X.maxIter : this.maxIter,
        tol: X.tol !== undefined ? X.tol : this.tol,
        seed: X.seed !== undefined ? X.seed : this.seed,
        columns: X.columns !== undefined ? X.columns : X.columns,
        data: X.data,
        omit_missing: X.omit_missing !== undefined ? X.omit_missing : true
      };
      // underlying kmeans.fit supports declarative object form
      fitResult = kmeansFn.fit(callOpts);
    } else {
      // Positional numeric-style call
      const callOpts = {
        k: opts.k !== undefined ? opts.k : this.k,
        maxIter: opts.maxIter !== undefined ? opts.maxIter : this.maxIter,
        tol: opts.tol !== undefined ? opts.tol : this.tol,
        seed: opts.seed !== undefined ? opts.seed : this.seed
      };
      fitResult = kmeansFn.fit(X, callOpts);
    }

    // store model details
    this.model = fitResult;
    this.labels = fitResult.labels;
    this.centroids = fitResult.centroids;
    this.inertia = fitResult.inertia;
    this.iterations = fitResult.iterations;
    this.converged = fitResult.converged;
    this.fitted = true;

    return this;
  }

  /**
   * Nearest centroid of each new row.
   * @param {Array<Array<number>>|Object} X - Numeric rows, or `{ data, columns }`
   * @returns {Array<number>} Cluster labels
   */
  predict(X) {
    this._ensureFitted('predict');

    // If declarative object with data/columns provided, prepare numeric matrix
    if (X && typeof X === 'object' && !Array.isArray(X) && (X.data || X.columns)) {
      const prepared = prepareX({
        columns: X.columns || X.X,
        data: X.data,
        omit_missing: X.omit_missing !== undefined ? X.omit_missing : true
      });
      return kmeansFn.predict(this.model, prepared.X);
    }

    // Otherwise assume numeric arrays and delegate to functional predict
    return kmeansFn.predict(this.model, X);
  }

  /**
   * Mean silhouette width of a clustering of `X`, by default the fitted labels.
   * @param {Array<Array<number>>|Object} X - Numeric rows, or `{ data, columns }`
   * @param {Array<number>|null} [labels] - Cluster labels; defaults to `labels`
   * @returns {number} Between -1 and 1; higher is better separated
   */
  silhouetteScore(X, labels = null) {
    let dataArr = X;
    if (X && typeof X === 'object' && !Array.isArray(X) && (X.data || X.columns)) {
      const prepared = prepareX({
        columns: X.columns || X.X,
        data: X.data,
        omit_missing: X.omit_missing !== undefined ? X.omit_missing : true
      });
      dataArr = prepared.X;
    }

    // If labels not provided, try to use fitted labels
    const useLabels = labels || this.labels;
    if (!useLabels) {
      throw new Error('silhouetteScore requires labels (or call after fit to use fitted labels)');
    }
    return kmeansFn.silhouetteScore(dataArr, useLabels);
  }

  /**
   * The fit in one object.
   * @returns {{k: number, iterations: number, inertia: number, converged: boolean, centroids: number[][]}}
   */
  summary() {
    this._ensureFitted('summary');
    return {
      k: this.centroids.length, // the fit's k, which fit(X, { k }) may set
      iterations: this.iterations,
      inertia: this.inertia,
      converged: this.converged,
      centroids: this.centroids
    };
  }

  /**
   * The fitted model as a plain object; `KMeans.fromJSON` restores it.
   * @returns {Object}
   */
  toJSON() {
    return {
      __class__: 'KMeans',
      params: this.getParams(),
      fitted: !!this.fitted,
      model: this.model
    };
  }

  static fromJSON(obj = {}) {
    return withoutOptionCheck(() => {
      const inst = new KMeans(obj.params || {});
      if (obj.model) {
        inst.model = obj.model;
        inst.labels = obj.model.labels;
        inst.centroids = obj.model.centroids;
        inst.inertia = obj.model.inertia;
        inst.iterations = obj.model.iterations;
        inst.converged = obj.model.converged;
        inst.fitted = true;
      }
      return inst;
  
    });
  }
}


registerSerializable({ KMeans });

export default KMeans;
