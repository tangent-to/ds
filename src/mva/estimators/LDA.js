/**
 * LDA - Linear Discriminant Analysis estimator (class wrapper)
 *
 * Provides a scikit-learn style estimator around the functional LDA implementation
 * in src/mva/lda.js. Accepts both numeric arrays and declarative table-style inputs:
 *
 *  - Numeric style:
 *      const lda = new LDA();
 *      lda.fit(X, y);
 *      const preds = lda.predict(Xnew);
 *
 *  - Declarative style (uses core table helpers via underlying functions):
 *      lda.fit({ X: ['col1','col2'], y: 'label', data: tableLike, omit_missing: true });
 *      lda.predict({ X: ['col1','col2'], data: otherTable });
 *
 * The wrapper stores the fitted internal model returned by the functional API and
 * exposes .predict(), .transform(), .summary(), .toJSON()/fromJSON().
 */

import { checkOptions, withoutOptionCheck } from '../../core/estimators/options.js';
import { Classifier, registerSerializable } from '../../core/estimators/estimator.js';
import { LabelEncoder } from '../../core/table.js';
import * as ldaFn from '../lda.js';
import { normalizeScaling, toLoadingObjects, toScoreObjects } from '../scaling.js';

const DEFAULT_PARAMS = {
  scale: false,
  scaling: 2,
};

/**
 * Linear discriminant analysis, as scikit-learn's SVD solver: discriminant
 * axes for ordination and nearest-class-mean classification.
 *
 * Fit a table with `fit({ X: ['a', 'b'], y: 'species', data })` (rows with a
 * missing value dropped; string labels are encoded and decoded by `predict`)
 * or arrays with `fit(X, y)`. After `fit`, `lda.model` holds `scores`
 * (`{ class, ld1, ld2, ... }` per row), `loadings` (`{ variable, ld1, ... }`),
 * `eigenvalues`, `classMeans` and `featureNames`; pass it to `plot.ordiplot`.
 */
export class LDA extends Classifier {
  /**
   * @param {Object} [params]
   * @param {boolean} [params.scale=false] - Scale the features to unit variance
   * @param {1|2} [params.scaling=2] - Biplot scaling, as `PCA`'s
   */
  constructor(params = {}) {
    checkOptions('LDA', params);
    const merged = { ...DEFAULT_PARAMS, ...params };
    super(merged);
    this.params = merged;
    this.model = null;
    this.fitted = false;
  }

  /**
   * Fit LDA: `fit({ X: ['a', 'b'], y: 'label', data })` on a table, or `fit(X, y)` on arrays.
   * @param {number[][]|{X: string[], y: string, data: Array<Object>|Object, omit_missing?: boolean, scale?: boolean,
   *   scaling?: 1|2}} X - Data matrix (n samples × p features), or `{ X, y, data }`
   * @param {Array<number>|Array<string>} [y] - Class labels, one per sample (positional call form)
   * @param {{scale?: boolean, scaling?: 1|2}} [opts] - The constructor's options, with arrays
   * @returns {this} The fitted estimator (for chaining)
   */
  fit(X, y = null, opts = {}) {
    let result;

    // If first argument is a declarative options object (contains data/X/y), forward directly
    if (X && typeof X === 'object' && !Array.isArray(X) && ('data' in X || 'X' in X || 'x' in X)) {
      const baseOpts = {
        scale: this.params.scale,
        scaling: this.params.scaling,
      };
      const callOpts = { ...baseOpts, ...X };
      // If intercept-like or other params existed, they'd be merged here.
      // Underlying ldaFn.fit supports receiving a single object { X, y, data, encoders, ... }
      result = ldaFn.fit(callOpts);
    } else {
      // Positional numeric call: fit(Xarray, yarray, opts)
      // pass opts through if provided
      const mergedOpts = {
        scale: this.params.scale,
        scaling: this.params.scaling,
        ...opts,
      };
      result = ldaFn.fit(X, y, mergedOpts);
    }

    // Save model and metadata
    this.model = result;
    this.fitted = true;
    this.params.scaling = normalizeScaling(result.scaling ?? this.params.scaling);

    // Extract label encoder if present
    if (result.labelEncoder) {
      this.labelEncoder_ = result.labelEncoder;
      if (this.labelEncoder_.classes_) {
        this.classes_ = this.labelEncoder_.classes_.slice();
      }
    }

    return this;
  }

  /**
   * Project new data on the discriminant axes.
   *
   * @param {number[][]|Object} X - Data matrix (n samples × p features), columns in the fitted order, or a table
   *   `{ X: columns, data }` (columns default to the fitted ones)
   * @returns {Array<Object>} Discriminant score objects, one per row, keyed by axis (e.g. `ld1`, `ld2`, ...)
   */
  transform(X) {
    if (!this.fitted || !this.model) {
      throw new Error('LDA: estimator not fitted. Call fit() first.');
    }

    return ldaFn.transform(this.model, X);
  }

  /**
   * Predict class labels for X.
   *
   * Accepts a numeric array or a declarative object `{ X: cols, data: tableLike }` (columns default to the
   * fitted ones).
   * Returns decoded labels if a label encoder is present, otherwise numeric predictions.
   * @param {number[][]|Object} X - Data matrix (n samples × p features), or `{ X: columns, data }`
   * @returns {Array<number>|Array<string>} Predicted class label for each row
   */
  predict(X) {
    if (!this.fitted || !this.model) {
      throw new Error('LDA: estimator not fitted. Call fit() first.');
    }

    const predictions = ldaFn.predict(this.model, X);

    // Decode labels using centralized method if encoder exists
    return this._decodeLabels(predictions);
  }

  /**
   * The fit in brief; `classes` are the encoded labels.
   * @returns {Object} `{ classes, nComponents, eigenvalues, scaling }`
   */
  summary() {
    if (!this.fitted || !this.model) {
      throw new Error('LDA: estimator not fitted. Call fit() first.');
    }

    const { classes, discriminantAxes, eigenvalues } = this.model;
    return {
      classes,
      nComponents: discriminantAxes ? discriminantAxes.length : 0,
      eigenvalues,
      scaling: this.params.scaling,
    };
  }

  /**
   * Retrieve site or variable scores (scaled or raw).
   * @param {'sites'|'samples'|'variables'|'loadings'} [type='sites']
   * @param {boolean} [scaled=true]
   * @returns {Array<Object>} `{ class, ld1, ... }` per row, or `{ variable, ld1, ... }` per variable
   */
  getScores(type = 'sites', scaled = true) {
    if (!this.fitted || !this.model) {
      throw new Error('LDA: estimator not fitted. Call fit() first.');
    }

    const modelType = type.toLowerCase();
    if (modelType === 'sites' || modelType === 'samples') {
      if (scaled) return this.model.scores;
      return toScoreObjects(
        this.model.rawScores,
        'ld',
        (idx) => ({ class: this.model.sampleClasses?.[idx] })
      );
    }

    if (modelType === 'variables' || modelType === 'loadings') {
      if (scaled) return this.model.loadings;
      return toLoadingObjects(this.model.rawLoadings, this.model.featureNames, 'ld');
    }

    throw new Error(`Unknown score type "${type}". Expected "sites" or "variables".`);
  }

  /**
   * The fitted estimator as a plain object; `LDA.fromJSON` restores it.
   * @returns {Object}
   */
  toJSON() {
    return {
      __class__: 'LDA',
      params: this.getParams(),
      fitted: !!this.fitted,
      model: this.model,
    };
  }

  /**
   * Restore an instance from JSON produced by toJSON().
   * @param {Object} [obj]
   * @returns {LDA}
   */
  static fromJSON(obj = {}) {
    return withoutOptionCheck(() => {
      const inst = new LDA(obj.params || {});
      if (obj.model) {
        inst.model = obj.model;
        inst.fitted = true;
        // The label encoder comes back as its JSON: rebuild it, so predict decodes the labels
        const encoder = obj.model.labelEncoder;
        if (encoder && !(encoder instanceof LabelEncoder) && Array.isArray(encoder.classes)) {
          inst.model = { ...obj.model, labelEncoder: LabelEncoder.fromJSON(encoder) };
        }
        if (inst.model.labelEncoder instanceof LabelEncoder) {
          inst.labelEncoder_ = inst.model.labelEncoder;
          inst.classes_ = inst.labelEncoder_.classes_.slice();
        }
      }
      return inst;
  
    });
  }
}


registerSerializable({ LDA });

export default LDA;
