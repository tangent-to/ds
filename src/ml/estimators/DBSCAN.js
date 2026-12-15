/**
 * DBSCAN estimator - class wrapper around functional dbscan utilities
 *
 * Usage:
 *   const dbscan = new DBSCAN({ eps: 0.3, minSamples: 5 });
 *   dbscan.fit({ data: myData, columns: ['x', 'y'] });
 *   const labels = dbscan.labels;  // -1 for noise, 0+ for cluster IDs
 *
 * The class accepts both numeric-array inputs and the declarative table-style objects
 * supported by the core table utilities.
 */

import { OPTIONS, TABLE_FIT_KEYS, checkOptions, withoutOptionCheck } from '../../core/estimators/options.js';
import { Estimator, registerSerializable } from '../../core/estimators/estimator.js';
import * as dbscanFn from '../dbscan.js';
import { prepareX } from '../../core/table.js';

/**
 * Density-based clustering (DBSCAN, Euclidean distance): noise is labelled -1.
 *
 * Fit on numeric rows, `fit(X)`, or on a table (an array of row objects, or an
 * Arquero table), `fit({ data, columns })`. After `fit`: `labels`,
 * `nClusters`, `nNoise`, `coreSampleIndices`, `coreSampleMask`, `components`
 * (the core points).
 */
export class DBSCAN extends Estimator {
  /**
   * @param {Object} [params]
   * @param {number} [params.eps=0.5] - Neighbourhood radius
   * @param {number} [params.minSamples=5] - Points within `eps` (the point included) that make a core point
   */
  constructor(options = {}) {
    checkOptions('DBSCAN', options);
    const { eps = 0.5, minSamples = 5 } = options;
    super({ eps, minSamples });
    this.eps = eps;
    this.minSamples = minSamples;

    // fitted model placeholder (result of dbscanFn.fit)
    this.model = null;
    this.fitted = false;
    this.X_train = null;  // Store training data for prediction
  }

  /**
   * Fit the model: `fit(X)` on numeric rows, or `fit({ data, columns })` on a table
   * (rows missing a value in `columns` are dropped).
   * @param {Array<Array<number>>|Object} X - Numeric rows, or `{ data, columns }` (may also override `eps`, `minSamples`)
   * @param {{eps?: number, minSamples?: number}} [opts] - Overrides, with numeric rows
   * @returns {this}
   */
  fit(X, opts = {}) {
    // If invoked with a single options-object that contains `data` or `columns`,
    // forward as declarative call to the underlying function.
    let fitResult;
    let trainData;
    let callOpts;

    if (
      X &&
      typeof X === 'object' &&
      !Array.isArray(X) &&
      (X.data || X.columns)
    ) {
      checkOptions('DBSCAN.fit', X, [...OPTIONS.DBSCAN, ...TABLE_FIT_KEYS]);
      callOpts = {
        eps: X.eps !== undefined ? X.eps : this.eps,
        minSamples: X.minSamples !== undefined ? X.minSamples : this.minSamples,
        columns: X.columns !== undefined ? X.columns : X.columns,
        data: X.data,
        omit_missing: X.omit_missing !== undefined ? X.omit_missing : true
      };

      // Prepare data to store for prediction
      const prepared = prepareX({
        columns: callOpts.columns,
        data: callOpts.data,
        omit_missing: callOpts.omit_missing
      });
      trainData = prepared.X;

      // underlying dbscan.fit supports declarative object form
      fitResult = dbscanFn.fit(callOpts);
    } else {
      // Positional numeric-style call
      callOpts = {
        eps: opts.eps !== undefined ? opts.eps : this.eps,
        minSamples: opts.minSamples !== undefined ? opts.minSamples : this.minSamples
      };
      fitResult = dbscanFn.fit(X, callOpts);
      trainData = Array.isArray(X[0]) ? X : X.map((x) => [x]);
    }

    // store model details, with the eps and minSamples of this fit (they may override the constructor's)
    this.model = { ...fitResult, eps: callOpts.eps, minSamples: callOpts.minSamples };
    this.labels = fitResult.labels;
    this.nClusters = fitResult.nClusters;
    this.nNoise = fitResult.nNoise;
    this.coreSampleIndices = fitResult.coreSampleIndices;
    this.X_train = trainData;
    this.fitted = true;

    return this;
  }

  /**
   * Assign new points to the cluster of their nearest core point within `eps`,
   * else noise (-1).
   * @param {Array<Array<number>>|Object} X - Numeric rows, or `{ data, columns }`
   * @returns {Array<number>} Cluster labels, -1 for noise
   */
  predict(X) {
    if (!this.fitted || !this.model) {
      throw new Error('DBSCAN: estimator is not fitted. Call fit() first.');
    }

    // If declarative object with data/columns provided, prepare numeric matrix
    if (X && typeof X === 'object' && !Array.isArray(X) && (X.data || X.columns)) {
      const prepared = prepareX({
        columns: X.columns || X.X,
        data: X.data,
        omit_missing: X.omit_missing !== undefined ? X.omit_missing : true
      });
      return dbscanFn.predict(this.model, prepared.X, this.X_train, this._fitParam('eps'));
    }

    // Otherwise assume numeric arrays and delegate to functional predict
    return dbscanFn.predict(this.model, X, this.X_train, this._fitParam('eps'));
  }

  /** The value of `eps` or `minSamples` the model was fit with (a model saved without them: the constructor's). */
  _fitParam(name) {
    return this.model[name] !== undefined ? this.model[name] : this[name];
  }

  /**
   * Per training row, whether it is a core point.
   * @type {boolean[]}
   */
  get coreSampleMask() {
    this._ensureFitted('coreSampleMask');
    const mask = new Array(this.labels.length).fill(false);
    for (const idx of this.coreSampleIndices) {
      mask[idx] = true;
    }
    return mask;
  }

  /**
   * The core points' rows.
   * @type {number[][]}
   */
  get components() {
    this._ensureFitted('components');
    return this.coreSampleIndices.map(idx => this.X_train[idx]);
  }

  /**
   * Counts of the fit.
   * @returns {{eps: number, minSamples: number, nClusters: number, nNoise: number, nSamples: number, nCore: number,
   *   noiseRatio: number, coreRatio: number}}
   */
  summary() {
    if (!this.fitted || !this.model) {
      throw new Error('DBSCAN: estimator is not fitted.');
    }

    const nSamples = this.labels.length;
    const nCore = this.coreSampleIndices.length;

    return {
      eps: this._fitParam('eps'),
      minSamples: this._fitParam('minSamples'),
      nClusters: this.nClusters,
      nNoise: this.nNoise,
      nSamples,
      nCore,
      noiseRatio: this.nNoise / nSamples,
      coreRatio: nCore / nSamples
    };
  }

  /**
   * The fitted model, training rows included, as a plain object; `DBSCAN.fromJSON` restores it.
   * @returns {Object}
   */
  toJSON() {
    return {
      __class__: 'DBSCAN',
      params: this.getParams(),
      fitted: !!this.fitted,
      model: this.model,
      X_train: this.X_train
    };
  }

  static fromJSON(obj = {}) {
    return withoutOptionCheck(() => {
      const inst = new DBSCAN(obj.params || {});
      if (obj.model) {
        inst.model = obj.model;
        inst.labels = obj.model.labels;
        inst.nClusters = obj.model.nClusters;
        inst.nNoise = obj.model.nNoise;
        inst.coreSampleIndices = obj.model.coreSampleIndices;
        inst.X_train = obj.X_train;
        inst.fitted = true;
      }
      return inst;
  
    });
  }
}


registerSerializable({ DBSCAN });

export default DBSCAN;
