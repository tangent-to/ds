import { Estimator, registerSerializable } from '../../core/estimators/estimator.js';
import { OPTIONS, TABLE_FIT_KEYS, checkOptions, withoutOptionCheck } from '../../core/estimators/options.js';
import { prepareX } from '../../core/table.js';
import * as hca from '../hca.js';

const DEFAULT_PARAMS = {
  linkage: 'average',
  omit_missing: true,
  k: null  // Optional: number of clusters to cut dendrogram
};

/**
 * Agglomerative hierarchical clustering on Euclidean distances.
 *
 * Fit on numeric rows, `fit(X)`, or on a table (an array of row objects, or an
 * Arquero table), `fit({ data, columns })`. After `fit`: `model` (`{ dendrogram,
 * linkage, n }`, each merge `{ cluster1, cluster2, distance, size }`; pass it to
 * `plot.plotHCA`), and `labels` when `k` is set. Time grows as n³.
 */
export class HCA extends Estimator {
  /**
   * @param {Object} [params]
   * @param {'average'|'single'|'complete'|'ward'} [params.linkage='average']
   * @param {number|null} [params.k=null] - Cut into `k` clusters after fitting, setting `labels`
   * @param {boolean} [params.omit_missing=true] - Table fits: drop rows missing a value in `columns`
   */
  constructor(params = {}) {
    checkOptions('HCA', params);
    const merged = { ...DEFAULT_PARAMS, ...params };
    super(merged);
    this.params = merged;
    this.model = null;
    this.labels = null;
  }

  /**
   * Fit the hierarchical clustering model.
   * @param {Array<Array<number>>|Object} X - Feature matrix (n observations × p features), or a declarative options object ({ data, columns/X, ... }).
   * @param {Object} [opts] - Optional fitting overrides.
   * @param {'average'|'single'|'complete'|'ward'} [opts.linkage] - Linkage method.
   * @param {boolean} [opts.omit_missing] - Whether to drop rows with missing values.
   * @param {number} [opts.k] - Optional number of clusters to cut the dendrogram into after fitting.
   * @returns {this} The fitted estimator (for chaining).
   */
  fit(X, opts = {}) {
    let data = X;
    let linkage = opts.linkage !== undefined ? opts.linkage : this.params.linkage;
    let omitMissing = opts.omit_missing !== undefined
      ? opts.omit_missing
      : this.params.omit_missing;
    let k = opts.k !== undefined ? opts.k : this.params.k;

    if (
      X &&
      typeof X === 'object' &&
      !Array.isArray(X) &&
      (X.data || X.columns)
    ) {
      checkOptions('HCA.fit', X, [...OPTIONS.HCA, ...TABLE_FIT_KEYS]);
      const callOpts = { ...DEFAULT_PARAMS, ...this.params, ...X };
      const prepared = prepareX({
        columns: callOpts.columns || callOpts.X,
        data: callOpts.data,
        omit_missing: callOpts.omit_missing
      });
      data = prepared.X;
      linkage = callOpts.linkage;
      omitMissing = callOpts.omit_missing;
      k = callOpts.k !== undefined ? callOpts.k : k;
    }

    if (!Array.isArray(data)) {
      throw new Error('HCA.fit expects an array of observations or an options object.');
    }

    const result = hca.fit(data, { linkage });
    this.model = { ...result, omit_missing: omitMissing };
    this.params.linkage = linkage;
    this.params.omit_missing = omitMissing;
    this.params.k = k;
    this.fitted = true;

    // Auto-cut if k is specified
    if (k !== null && k !== undefined) {
      this.labels = this.cut(k);
    } else {
      this.labels = null;
    }

    return this;
  }

  /**
   * Flat clusters: the dendrogram cut into `k` clusters.
   * @param {number} k - Number of clusters, 1 to n
   * @returns {number[]} Cluster label per row
   */
  cut(k) {
    this._ensureFitted('cut');
    return hca.cut(this.model, k);
  }

  /**
   * Flat clusters: the merges up to distance `height`.
   * @param {number} height - Merge distance threshold
   * @returns {number[]} Cluster label per row
   */
  cutHeight(height) {
    this._ensureFitted('cutHeight');
    return hca.cutHeight(this.model, height);
  }

  /**
   * The fit in one object: `{ linkage, n, merges, maxDistance }`, and `k`, `nClusters` when `k` is set.
   * @returns {Object}
   */
  summary() {
    this._ensureFitted('summary');
    const { linkage, n, dendrogram } = this.model;
    const summary = {
      linkage,
      n,
      merges: dendrogram.length,
      maxDistance: dendrogram.reduce(
        (max, merge) => Math.max(max, merge.distance),
        0
      )
    };

    // Add cluster info if k was specified
    if (this.params.k !== null && this.params.k !== undefined && this.labels) {
      const uniqueLabels = [...new Set(this.labels)];
      summary.k = this.params.k;
      summary.nClusters = uniqueLabels.length;
    }

    return summary;
  }

  /**
   * The fitted model as a plain object; `HCA.fromJSON` restores it.
   * @returns {Object}
   */
  toJSON() {
    return {
      __class__: 'HCA',
      params: this.getParams(),
      fitted: !!this.fitted,
      model: this.model,
      labels: this.labels
    };
  }

  static fromJSON(obj = {}) {
    return withoutOptionCheck(() => {
      const inst = new HCA(obj.params || {});
      if (obj.model) {
        inst.model = obj.model;
        inst.fitted = !!obj.fitted;
        inst.labels = obj.labels || null;
      }
      return inst;
  
    });
  }
}


registerSerializable({ HCA });

export default HCA;
