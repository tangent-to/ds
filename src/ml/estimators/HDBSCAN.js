/**
 * HDBSCAN estimator - class wrapper around the functional hdbscan module.
 */

import { checkOptions, withoutOptionCheck } from '../../core/estimators/options.js';
import { Estimator, registerSerializable } from '../../core/estimators/estimator.js';
import * as hdbscanFn from '../hdbscan.js';

/**
 * Hierarchical density-based clustering, matching scikit-learn's
 * `sklearn.cluster.HDBSCAN` (1.3): same labels, same membership
 * probabilities, same single-linkage and condensed trees.
 *
 * Points are linked by mutual reachability distance (the larger of the two
 * core distances and the distance itself); clusters are the most stable
 * branches of the resulting hierarchy. Noise is labelled -1. Memory and time
 * grow as n².
 *
 * ```js
 * const model = new HDBSCAN({ minClusterSize: 10 });
 * model.fit({ data: penguins, columns: ['bill_length_mm', 'flipper_length_mm'] });
 * model.labels;        // cluster per row, -1 for noise
 * model.probabilities; // strength of each row's membership, in [0, 1]
 * ```
 *
 * After `fit`: `labels`, `probabilities`, `nClusters`, `nNoise`,
 * `coreDistances`, `singleLinkageTree` (rows `{ left, right, distance, size }`,
 * scipy linkage order), `condensedTree` (rows `{ parent, child, lambdaVal,
 * childSize }`), `stabilities` (`{ clusterId, node, stability }` per cluster).
 * The `plot.plotHDBSCAN*` helpers take the fitted estimator.
 */
export class HDBSCAN extends Estimator {
  /**
   * @param {Object} [params]
   * @param {number} [params.minClusterSize=5] - Smallest group counted as a cluster.
   * @param {number|null} [params.minSamples=null] - Neighbours defining a point's core distance,
   *   the point itself included; null means `minClusterSize`.
   * @param {'euclidean'|'manhattan'|'chebyshev'} [params.metric='euclidean']
   * @param {number} [params.alpha=1] - Distances are divided by alpha in the mutual reachability.
   * @param {'eom'|'leaf'} [params.clusterSelectionMethod='eom'] - Excess of mass, or the leaves.
   * @param {number} [params.clusterSelectionEpsilon=0] - Clusters split below this distance are merged.
   * @param {boolean} [params.allowSingleCluster=false] - Whether all points may form one cluster.
   * @param {number|null} [params.maxClusterSize=null] - Largest cluster 'eom' may select (null: no limit).
   */
  constructor(params = {}) {
    checkOptions('HDBSCAN', params);
    const resolved = hdbscanFn.resolveOptions(params);
    super(resolved);
    Object.assign(this, resolved);
    this.model = null;
    this.fitted = false;
  }

  /**
   * Change options; they are checked as in the constructor and apply to the next `fit`.
   * @param {Object} params - Options to change.
   * @returns {this} The estimator.
   */
  setParams(params = {}) {
    const resolved = hdbscanFn.resolveOptions({ ...this.params, ...params });
    this.params = resolved;
    Object.assign(this, resolved);
    return this;
  }

  /**
   * Fit the model.
   * @param {Array<Array<number>>|Object} X - Numeric rows (n samples × p features), an array of
   *   records, or a declarative `{ data, columns, omit_missing }` object (rows with missing
   *   values in `columns` are dropped by default).
   * @returns {this} The fitted estimator.
   */
  fit(X) {
    this._setModel(hdbscanFn.fit(X, this.getParams()));
    return this;
  }

  /**
   * Fit the model and return its labels.
   * @param {Array<Array<number>>|Object} X - Data, as for `fit`.
   * @returns {Array<number>} Cluster labels, -1 for noise.
   */
  fitPredict(X) {
    return this.fit(X).labels;
  }

  _setModel(model) {
    this.model = model;
    this.labels = model.labels;
    this.probabilities = model.probabilities;
    this.nClusters = model.nClusters;
    this.nNoise = model.nNoise;
    this.coreDistances = model.coreDistances;
    this.singleLinkageTree = model.singleLinkageTree;
    this.condensedTree = model.condensedTree;
    this.stabilities = model.stabilities;
    this.fitted = true;
  }

  /**
   * Summary of the fitted model.
   * @returns {Object} Options, cluster and noise counts, and cluster sizes.
   */
  summary() {
    this._ensureFitted('summary');
    const nSamples = this.labels.length;
    const clusterSizes = new Array(this.nClusters).fill(0);
    for (const label of this.labels) if (label >= 0) clusterSizes[label] += 1;
    return {
      ...this.getParams(),
      nSamples,
      nClusters: this.nClusters,
      nNoise: this.nNoise,
      noiseRatio: this.nNoise / nSamples,
      clusterSizes,
    };
  }

  /**
   * Serialize the estimator (options and fitted results) to plain JSON.
   * @returns {Object} JSON-safe object; restore it with `HDBSCAN.fromJSON`.
   */
  toJSON() {
    const model = this.model && {
      ...this.model,
      // JSON has no Infinity; duplicate points give lambda = Infinity.
      condensedTree: this.model.condensedTree.map((row) => ({
        ...row,
        lambdaVal: Number.isFinite(row.lambdaVal) ? row.lambdaVal : 'Infinity',
      })),
      stabilities: this.model.stabilities.map((s) => ({
        ...s,
        stability: Number.isFinite(s.stability) ? s.stability : String(s.stability),
      })),
    };
    return { __class__: 'HDBSCAN', params: this.getParams(), fitted: !!this.fitted, model };
  }

  /**
   * Restore an estimator saved with `toJSON`.
   * @param {Object} obj - Output of `toJSON` (or its JSON text, parsed).
   * @returns {HDBSCAN} The restored estimator.
   */
  static fromJSON(obj = {}) {
    return withoutOptionCheck(() => {
      const inst = new HDBSCAN(obj.params || {});
      if (obj.model) {
        inst._setModel({
          ...obj.model,
          condensedTree: obj.model.condensedTree.map((row) => ({ ...row, lambdaVal: Number(row.lambdaVal) })),
          stabilities: obj.model.stabilities.map((s) => ({ ...s, stability: Number(s.stability) })),
        });
      }
      return inst;
  
    });
  }
}


registerSerializable({ HDBSCAN });

export default HDBSCAN;
