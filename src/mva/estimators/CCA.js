/**
 * Canonical Correlation Analysis (CCA) estimator
 *
 * Provides a scikit-learn style interface around the functional CCA utilities.
 */

import { Transformer, registerSerializable } from '../../core/estimators/estimator.js';
import * as ccaFn from '../cca.js';

/**
 * Canonical correlation analysis (not vegan's correspondence analysis): pairs
 * of variates of two variable sets X and Y with maximal correlation.
 *
 * Fit a table with `fit({ data, X: ['a', 'b'], Y: ['c', 'd'] })` (rows with a
 * missing value dropped) or matrices with `fit(X, Y)`. After `fit`,
 * `cca.model` holds `correlations` (one per pair), `xWeights`, `yWeights`,
 * `xScores` and `yScores` (`{ cca1, cca2, ... }` per row).
 */
export class CCA extends Transformer {
  /**
   * @param {Object} [params]
   * @param {boolean} [params.center=true] - Center the columns
   * @param {boolean} [params.scale=false] - Scale the columns to unit variance
   */
  constructor(params = {}) {
    super(params);
    this.model = null;
  }

  /**
   * Fit CCA: `fit({ data, X: columns, Y: columns })` on a table, or `fit(X, Y, opts)` on matrices.
   * @param {number[][]|{data: Array<Object>|Object, X: string[], Y: string[], omit_missing?: boolean, center?: boolean,
   *   scale?: boolean}} X - First data matrix (n samples × p features), or `{ data, X, Y }`
   * @param {number[][]|null} [Y] - Second data matrix (n samples × q features), with a first matrix
   * @param {{center?: boolean, scale?: boolean, columnsX?: string[], columnsY?: string[]}} [opts] - With matrices
   * @returns {this} The fitted estimator (for chaining)
   */
  fit(X, Y = null, opts = {}) {
    let result;

    if (
      X &&
      typeof X === 'object' &&
      !Array.isArray(X) &&
      (X.data || X.X || X.Y || X.columnsX || X.columnsY)
    ) {
      const callOpts = { ...this.params, ...X };
      result = ccaFn.fit(callOpts);
    } else {
      const options = { ...this.params, ...opts };
      result = ccaFn.fit(X, Y, options);
    }

    this.model = result;
    this.fitted = true;
    return this;
  }

  /**
   * Project new X data onto the fitted X canonical variates.
   * @param {number[][]|Object} X - X data matrix, or `{ data, columns }` (columns default to the fitted X ones)
   * @param {Object} [opts] - Transform options
   * @returns {Array<Object>} Canonical score objects, one per row (keyed `cca1`, `cca2`, ...)
   */
  transformX(X, opts = {}) {
    if (!this.fitted || !this.model) {
      throw new Error('CCA: estimator not fitted. Call fit() before transformX().');
    }
    return ccaFn.transformX(this.model, X, opts);
  }

  /**
   * Project new Y data onto the fitted Y canonical variates.
   * @param {number[][]|Object} Y - Y data matrix, or `{ data, columns }` (columns default to the fitted Y ones)
   * @param {Object} [opts] - Transform options
   * @returns {Array<Object>} Canonical score objects, one per row (keyed `cca1`, `cca2`, ...)
   */
  transformY(Y, opts = {}) {
    if (!this.fitted || !this.model) {
      throw new Error('CCA: estimator not fitted. Call fit() before transformY().');
    }
    return ccaFn.transformY(this.model, Y, opts);
  }

  /**
   * Project new X and Y data onto their fitted canonical variates.
   * @param {number[][]|Object} X - X data matrix, or `{ data, columns }`; or `{ data, X, Y }` for both, as `fit`
   *   takes (then no `Y`)
   * @param {number[][]|Object} [Y] - Y data matrix, or `{ data, columns }`
   * @param {Object} [opts] - Transform options
   * @returns {{xScores: Array<Object>, yScores: Array<Object>}}
   */
  transform(X, Y, opts = {}) {
    if (!this.fitted || !this.model) {
      throw new Error('CCA: estimator not fitted. Call fit() before transform().');
    }
    return ccaFn.transform(this.model, X, Y, opts);
  }

  /**
   * The fit in brief.
   * @returns {Object} `{ nSamples, nComponents, correlations }`
   */
  summary() {
    if (!this.fitted || !this.model) {
      throw new Error('CCA: estimator not fitted. Call fit() before summary().');
    }
    return {
      nSamples: this.model.nSamples,
      nComponents: this.model.nComponents,
      correlations: this.model.correlations.slice()
    };
  }

  /**
   * The fitted estimator as a plain object; `CCA.fromJSON` restores it.
   * @returns {Object}
   */
  toJSON() {
    return {
      __class__: 'CCA',
      params: this.getParams(),
      fitted: !!this.fitted,
      model: this.model
    };
  }

  /**
   * Restore an instance from JSON produced by toJSON().
   * @param {Object} [obj]
   * @returns {CCA}
   */
  static fromJSON(obj = {}) {
    const inst = new CCA(obj.params || {});
    if (obj.model) {
      inst.model = obj.model;
      inst.fitted = !!obj.fitted;
    }
    return inst;
  }
}


registerSerializable({ CCA });

export default CCA;
