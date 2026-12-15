/**
 * PCoA - principal coordinates analysis estimator (class wrapper around
 * src/mva/pcoa.js).
 */

import { checkOptions, withoutOptionCheck } from '../../core/estimators/options.js';
import { Transformer, registerSerializable } from '../../core/estimators/estimator.js';
import * as pcoaFn from '../pcoa.js';
import { toScoreObjects, toLoadingObjects } from '../scaling.js';

const DEFAULT_PARAMS = {
  metric: 'euclidean',
  k: null,
  omit_missing: true,
};

/**
 * Principal coordinates analysis (PCoA, classical metric scaling), as R's
 * `cmdscale` and vegan's `wcmdscale`: an ordination from any dissimilarity,
 * such as Bray-Curtis between communities.
 *
 * Fit rows with a `metric`, a table `fit({ data, columns })`, or a
 * precomputed matrix `fit({ dissimilarity })`. After `fit`, `pcoa.model`
 * holds `scores` (`{ pcoa1, pcoa2, ... }` per row), `eigenvalues` (the kept,
 * positive ones), `varianceExplained` (over the positive eigenvalues),
 * `allEigenvalues`, `negativeEigenvalues` and `negativeShare`: a
 * non-Euclidean dissimilarity such as Bray-Curtis gives negative eigenvalues,
 * whose axes can't be drawn. With rows, `loadings` correlate each column with
 * each axis (`{ variable, pcoa1, ... }`), for the arrows of `plot.ordiplot`.
 *
 * @example
 * const pcoa = new mva.PCoA({ metric: 'braycurtis' }).fit({ data: sites, columns: species });
 * pcoa.model.varianceExplained;  // share of the positive eigenvalues, per axis
 * pcoa.model.negativeShare;      // |sum of negative eigenvalues| / sum of positive ones
 * plot.ordiplot(pcoa.model).show(Plot);
 */
export class PCoA extends Transformer {
  /**
   * @param {Object} [params]
   * @param {string|Function} [params.metric='euclidean'] - Dissimilarity between rows: 'braycurtis',
   *   'jaccard', 'gower', 'manhattan'... (`ml.distances.getDistanceFunction`) or a function (a, b) => number
   * @param {number|null} [params.k=null] - Axes to keep; null keeps every axis with a positive eigenvalue
   * @param {boolean} [params.omit_missing=true] - Table fits: drop rows with a missing value
   */
  constructor(params = {}) {
    checkOptions('PCoA', params);
    const merged = { ...DEFAULT_PARAMS, ...params };
    super(merged);
    this.params = merged;
    this.model = null;
  }

  /**
   * Fit the ordination.
   * @param {number[][]|{data: Array<Object>|Object, columns: string[], omit_missing?: boolean}|{dissimilarity: number[][]}} X -
   *   Rows, a table, or `{ dissimilarity }` (a symmetric matrix)
   * @returns {this}
   */
  fit(X) {
    const { metric, k } = this.params;
    const input = X && !Array.isArray(X) && typeof X === 'object' && (X.data || X.columns || X.X)
      ? { ...X, omit_missing: X.omit_missing ?? this.params.omit_missing }
      : X;
    const result = pcoaFn.fit(input, { metric, k });
    this.model = {
      scores: toScoreObjects(result.points, 'pcoa'),
      loadings: result.correlations
        ? toLoadingObjects(result.correlations, result.featureNames, 'pcoa')
        : null,
      eigenvalues: result.positiveEigenvalues,
      varianceExplained: result.varianceExplained,
      allEigenvalues: result.eigenvalues,
      negativeEigenvalues: result.negativeEigenvalues,
      negativeShare: result.negativeShare,
      points: result.points,
      featureNames: result.featureNames,
      metric: result.metric,
      n: result.n,
    };
    this.fitted = true;
    return this;
  }

  /**
   * The fit in brief.
   * @returns {{ nAxes: number, eigenvalues: number[], varianceExplained: number[],
   *   negativeEigenvalues: number, negativeShare: number, metric: string }}
   */
  summary() {
    this._ensureFitted('summary');
    const m = this.model;
    return {
      nAxes: m.eigenvalues.length,
      eigenvalues: m.eigenvalues,
      varianceExplained: m.varianceExplained,
      negativeEigenvalues: m.negativeEigenvalues.length,
      negativeShare: m.negativeShare,
      metric: m.metric,
    };
  }

  toJSON() {
    if (typeof this.params.metric === 'function') {
      throw new Error('PCoA.toJSON: a custom metric function cannot be saved; use a metric name');
    }
    return { __class__: 'PCoA', params: this.params, model: this.model, fitted: this.fitted };
  }

  /**
   * Restore a fitted PCoA from `toJSON()`'s object.
   * @param {Object} obj
   * @returns {PCoA}
   */
  static fromJSON(obj = {}) {
    return withoutOptionCheck(() => {
      const inst = new PCoA(obj.params || {});
      if (obj.model) {
        inst.model = obj.model;
        inst.fitted = true;
      }
      return inst;
    });
  }
}

registerSerializable({ PCoA });

export default PCoA;
