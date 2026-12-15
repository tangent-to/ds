/**
 * PCA - Principal Component Analysis estimator (class wrapper)
 *
 * Provides a scikit-learn style interface around the functional PCA utilities
 * in src/mva/pca.js. Supports both numeric array usage and declarative
 * table-style inputs that reference columns within a dataset.
 *
 * Example:
 *   const pca = new PCA({ scale: true });
 *   pca.fit({ data: table, columns: ['bill_length_mm', 'bill_depth_mm'] });
 *   const scores = pca.transform({ data: table, columns: ['bill_length_mm', 'bill_depth_mm'] });
 *
 * Fitting a bare matrix works too, but carries no column names, so loadings
 * come back as `var1`..`varN`. Pass `columns` to name them:
 *
 *   new PCA({ scale: true, columns: measurements }).fit(matrix);
 *
 * The fitted PCA model is stored on `this.model` and exposes helper methods
 * such as summary(), toJSON(), and fromJSON().
 */

import { checkOptions, withoutOptionCheck } from '../../core/estimators/options.js';
import { Transformer, registerSerializable } from '../../core/estimators/estimator.js';
import { prepareX } from '../../core/table.js';
import * as pcaFn from '../pca.js';
import { normalizeScaling, toScoreObjects, toLoadingObjects } from '../scaling.js';

const DEFAULT_PARAMS = {
  center: true,
  scale: false,
  columns: null,
  omit_missing: true,
  scaling: 2
};

/**
 * Principal component analysis by SVD (eigenvalues on n - 1; `scale`
 * divides by the population SD).
 *
 * Fit a table with `fit({ data, columns })` (an array of row objects or an
 * Arquero table; rows with a missing value are dropped) or a numeric matrix.
 * After `fit`, `pca.model` holds `eigenvalues`, `varianceExplained`
 * (proportions), `scores` (`{ pc1, pc2, ... }` per row), `loadings`
 * (`{ variable, pc1, ... }` per variable), `means`, `sds`, `components`
 * (unit eigenvectors) and `featureNames`; pass it to `plot.ordiplot`.
 *
 * @example
 * const pca = new mva.PCA({ scale: true }).fit({ data: rows, columns: ['a', 'b', 'c'] });
 * pca.model.varianceExplained;  // [0.839, 0.161, 0.0002]
 * pca.model.scores[0];          // { pc1: -0.447, pc2: 0.641, pc3: 0.026 }
 * pca.transform({ data: newRows, columns: ['a', 'b', 'c'] }); // [{ pc1, pc2, pc3 }, ...]
 */
export class PCA extends Transformer {
  /**
   * @param {Object} [params]
   * @param {boolean} [params.center=true] - Center the columns
   * @param {boolean} [params.scale=false] - Scale the columns to unit variance (PCA on correlations)
   * @param {string[]|null} [params.columns=null] - Columns to use, or names for a numeric matrix's columns
   * @param {boolean} [params.omit_missing=true] - Drop rows with a missing value
   * @param {1|2} [params.scaling=2] - Biplot scaling as vegan's: 2 scales the loadings by sqrt(eigenvalue)
   *   (correlation biplot), 1 the scores (distance biplot)
   */
  constructor(params = {}) {
    checkOptions('PCA', params);
    const merged = { ...DEFAULT_PARAMS, ...params };
    super(merged);
    this.params = merged;
    this.model = null;
  }

  /**
   * Fit PCA: `fit({ data, columns })` on a table, or `fit(X, opts)` on a numeric
   * matrix. The constructor's options can also be given here.
   * @param {number[][]|{data: Array<Object>|Object, columns?: string[], center?: boolean, scale?: boolean,
   *   omit_missing?: boolean, scaling?: 1|2}} X - Data matrix (n samples × p features), or `{ data, columns }`
   * @param {{center?: boolean, scale?: boolean, columns?: string[], omit_missing?: boolean, scaling?: 1|2}} [opts] -
   *   With a matrix; `columns` names its columns (else `var1`..`varN` in the loadings)
   * @returns {this} The fitted estimator (for chaining)
   */
  fit(X, opts = {}) {
    let model;
    let effectiveParams;

    // Declarative call: fit({ data, columns, ... })
    if (
      X &&
      typeof X === 'object' &&
      !Array.isArray(X) &&
      (X.data || X.columns || X.X)
    ) {
      effectiveParams = {
        ...DEFAULT_PARAMS,
        ...this.params,
        ...X
      };
      model = pcaFn.fit(effectiveParams);
    } else {
      // Numeric matrix call
      effectiveParams = {
        ...DEFAULT_PARAMS,
        ...this.params,
        ...opts
      };
      model = pcaFn.fit(X, effectiveParams);
    }

    this.model = model;
    this.fitted = true;
    this.params = {
      center: effectiveParams.center,
      scale: effectiveParams.scale,
      columns: effectiveParams.columns ?? (Array.isArray(effectiveParams.X) ? effectiveParams.X : null),
      omit_missing: effectiveParams.omit_missing,
      scaling: normalizeScaling(effectiveParams.scaling ?? this.model.scaling),
    };

    return this;
  }

  /**
   * Scores of new data on the fitted components.
   * @param {number[][]|Object} X - Data matrix, or `{ data, columns }` (columns default to the fitted ones)
   * @returns {Array<Object>} Score objects, one per row, keyed by component (e.g. `pc1`, `pc2`, ...)
   */
  transform(X) {
    this._ensureFitted('transform');

    let matrix = X;
    if (
      X &&
      typeof X === 'object' &&
      !Array.isArray(X) &&
      (X.data || X.columns || X.X)
    ) {
      const prepared = prepareX({
        columns: X.columns || X.X || this.params.columns,
        data: X.data,
        omit_missing: X.omit_missing !== undefined
          ? X.omit_missing
          : this.params.omit_missing
      });
      matrix = prepared.X;
    }

    return pcaFn.transform(this.model, matrix);
  }

  /**
   * Cumulative proportion of variance explained, per component.
   * @returns {number[]}
   */
  cumulativeVariance() {
    this._ensureFitted('cumulativeVariance');
    return pcaFn.cumulativeVariance(this.model);
  }

  /**
   * The fit in brief.
   * @returns {Object} `{ nComponents, eigenvalues, varianceExplained, cumulativeVariance, centered, scaled,
   *   scaling, means, sds }`
   */
  summary() {
    this._ensureFitted('summary');

    const { eigenvalues, varianceExplained, means, sds } = this.model;
    return {
      nComponents: eigenvalues?.length || 0,
      eigenvalues,
      varianceExplained,
      cumulativeVariance: this.cumulativeVariance(),
      centered: !!this.params.center,
      scaled: !!this.params.scale,
      scaling: this.params.scaling ?? 2,
      means,
      sds
    };
  }

  /**
   * Retrieve site or variable scores with optional scaling.
   *
   * @param {'sites'|'samples'|'variables'|'loadings'} [type='sites']
   * @param {boolean} [scaled=true] - return scaled or raw coordinates
   * @returns {Array<Object>} `{ pc1, ... }` per row, or `{ variable, pc1, ... }` per variable
   */
  getScores(type = 'sites', scaled = true) {
    this._ensureFitted('getScores');

    const modelType = type.toLowerCase();
    if (modelType === 'sites' || modelType === 'samples') {
      if (scaled) return this.model.scores;
      return toScoreObjects(this.model.rawScores, 'pc');
    }

    if (modelType === 'variables' || modelType === 'loadings') {
      if (scaled) return this.model.loadings;
      return toLoadingObjects(this.model.rawLoadings, this.model.featureNames, 'pc');
    }

    throw new Error(`Unknown score type "${type}". Expected "sites" or "variables".`);
  }

  /**
   * The fitted estimator as a plain object; `PCA.fromJSON` restores it.
   * @returns {Object}
   */
  toJSON() {
    return {
      __class__: 'PCA',
      params: this.getParams(),
      fitted: !!this.fitted,
      model: this.model
    };
  }

  /**
   * Restore PCA instance from JSON produced by toJSON().
   * @param {Object} [obj]
   * @returns {PCA}
   */
  static fromJSON(obj = {}) {
    return withoutOptionCheck(() => {
      const inst = new PCA(obj.params || {});
      if (obj.model) {
        inst.model = obj.model;
        inst.fitted = !!obj.fitted;
      }
      return inst;
  
    });
  }
}


registerSerializable({ PCA });

export default PCA;
