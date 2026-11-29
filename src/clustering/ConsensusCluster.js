/**
 * ConsensusCluster - Proper ensemble clustering via co-association matrix
 *
 * Solves the label alignment problem by measuring pairwise agreement
 * across multiple clustering algorithms instead of naively voting on labels.
 *
 * Based on:
 * Fred, A. L., & Jain, A. K. (2005). Combining multiple clusterings using
 * evidence accumulation. IEEE Transactions on Pattern Analysis and Machine
 * Intelligence, 27(6), 835-850.
 *
 * Usage:
 *   const consensus = new ConsensusCluster({
 *     estimators: [
 *       new KMeans({ k: 3, seed: 42 }),
 *       new DBSCAN({ eps: 0.5, minSamples: 5 }),
 *       new HCA({ k: 3, linkage: 'average' })
 *     ],
 *     threshold: 0.5
 *   });
 *   // Supports both table format and raw arrays
 *   consensus.fit({ data: myData, columns: ['x', 'y', 'z'] });
 *   // or: consensus.fit(numericMatrix), consensus.fit(rows), consensus.fit(arqueroTable);
 *   console.log(consensus.labels);
 */

import { Estimator } from '../core/estimators/estimator.js';
import { prepareX } from '../core/table.js';

// Lets fromJSON build an instance without estimators
const RESTORE = Symbol('ConsensusCluster.restore');

/**
 * The numeric rows to cluster: a matrix as is; a table (`{ data, columns }`,
 * row objects, an Arquero table) as its numeric matrix, rows with a missing
 * value dropped as the clustering estimators do.
 */
function toNumericRows(X) {
  if (Array.isArray(X) && (X.length === 0 || Array.isArray(X[0]))) return X;
  if (Array.isArray(X) || (X && typeof X.objects === 'function')) {
    return prepareX({ data: X }).X;
  }
  if (X && typeof X === 'object' && X.data) {
    return prepareX({
      data: X.data,
      columns: X.columns || X.X,
      omit_missing: X.omit_missing,
      naOmit: X.naOmit,
    }).X;
  }
  return [];
}

/**
 * Consensus of several clusterings by evidence accumulation (Fred & Jain 2005).
 *
 * Each estimator is fitted to the same numeric rows: `fit(X)` on a matrix, or
 * on a table, `fit({ data, columns })` (rows or an Arquero table; without
 * `columns`, its numeric columns), rows with a missing value dropped. Pairs of
 * rows clustered together by at least a `threshold` share of them are linked,
 * and the connected groups are the consensus clusters. After `fit`: `labels`,
 * `coAssocMatrix`, `nClusters`, `agreementScore`, and `getConsensusStrength()`,
 * `getClusterStrength()`, `getEstimatorAgreement()`, `summary()`. Example
 * estimators: `[new ml.KMeans({ k: 3, seed: 1 }), new ml.HCA({ k: 3 })]`.
 */
export class ConsensusCluster extends Estimator {
  /**
   * @param {Object} options
   * @param {Array<Object>} options.estimators - Clustering estimators (each with `labels` after `fit`, or `predict`)
   * @param {number} [options.threshold=0.5] - Share of estimators (0-1) that must cluster two rows together to link them
   * @param {string} [options.linkage='single'] - Stored only; the final step is always connected components (single linkage)
   */
  constructor(options = {}) {
    const {
      estimators = [],
      threshold = 0.5,
      linkage = 'single'
    } = options;
    super({ threshold, linkage });
    if (estimators.length === 0 && !options[RESTORE]) {
      throw new Error('ConsensusCluster requires at least one estimator');
    }

    this.estimators = estimators;
    this.threshold = threshold;
    this.linkage = linkage;
    this.coAssocMatrix = null;
    this.labels = null;
    this.X_train = null;
    // Each estimator's name and labels, kept by fit (and by toJSON)
    this.estimatorNames = null;
    this.estimatorLabels = null;
  }

  /**
   * Fit consensus clustering
   * @param {Array|Object} X - Data to cluster: numeric rows, `{ data, columns }`, row objects or an Arquero table
   * @returns {this}
   */
  fit(X) {
    if (this.estimators.length === 0) {
      throw new Error('ConsensusCluster has no estimator to fit (fromJSON restores the results, not the estimators)');
    }

    // Every estimator gets the same numeric rows, so the labels line up
    X = toNumericRows(X);
    const n = X.length;

    if (!n) {
      throw new Error('Empty data provided');
    }

    this.X_train = X;
    this.estimatorNames = [];
    this.estimatorLabels = [];

    // Initialize co-association matrix (counts co-occurrences)
    const coAssoc = Array(n).fill(0).map(() => Array(n).fill(0));

    // Fit each estimator and accumulate co-associations
    for (const estimator of this.estimators) {
      // Fit the estimator (pass through original format)
      estimator.fit(X);

      // Get labels (handle both .labels property and .predict())
      let labels;
      if (estimator.labels) {
        labels = estimator.labels;
      } else if (typeof estimator.predict === 'function') {
        labels = estimator.predict(X);
      } else {
        throw new Error('Estimator must have .labels or .predict()');
      }

      // Handle array vs object result from predict
      if (!Array.isArray(labels)) {
        labels = labels.labels || [labels];
      }

      this.estimatorNames.push(estimator.constructor.name);
      this.estimatorLabels.push(Array.from(labels));

      // Update co-association matrix
      this._updateCoAssociation(coAssoc, labels);
    }

    // Normalize by number of estimators
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        coAssoc[i][j] /= this.estimators.length;
      }
    }

    this.coAssocMatrix = coAssoc;

    // Extract final consensus clustering
    this.labels = this._extractClusters(coAssoc, this.threshold);
    this.fitted = true;

    return this;
  }

  /**
   * Update co-association matrix with new clustering
   * @private
   */
  _updateCoAssociation(coAssoc, labels) {
    const n = labels.length;

    for (let i = 0; i < n; i++) {
      // Skip noise points
      if (labels[i] === -1) continue;

      for (let j = i; j < n; j++) {
        // Skip noise points
        if (labels[j] === -1) continue;

        // If same cluster, increment co-association
        if (labels[i] === labels[j]) {
          coAssoc[i][j]++;
          if (i !== j) coAssoc[j][i]++;
        }
      }
    }
  }

  /**
   * Extract clusters from co-association matrix
   * @private
   */
  _extractClusters(coAssoc, threshold) {
    const n = coAssoc.length;
    const labels = new Array(n).fill(-1);
    let clusterId = 0;

    // Simple connected components approach
    for (let i = 0; i < n; i++) {
      if (labels[i] !== -1) continue;

      // BFS to find connected component
      const queue = [i];
      labels[i] = clusterId;

      while (queue.length > 0) {
        const curr = queue.shift();

        for (let j = 0; j < n; j++) {
          if (labels[j] === -1 && coAssoc[curr][j] >= threshold) {
            labels[j] = clusterId;
            queue.push(j);
          }
        }
      }

      clusterId++;
    }

    return labels;
  }

  /**
   * Get consensus strength for each sample
   * Higher values = stronger agreement across models
   * @returns {Array<number>} Strength scores between 0 and 1
   */
  getConsensusStrength() {
    this._ensureFitted('getConsensusStrength');

    const n = this.labels.length;
    const strength = new Array(n);

    for (let i = 0; i < n; i++) {
      const myCluster = this.labels[i];

      if (myCluster === -1) {
        strength[i] = 0;
        continue;
      }

      // Average co-association with other members of same cluster
      let sum = 0;
      let count = 0;

      for (let j = 0; j < n; j++) {
        if (this.labels[j] === myCluster && i !== j) {
          sum += this.coAssocMatrix[i][j];
          count++;
        }
      }

      strength[i] = count > 0 ? sum / count : 1;
    }

    return strength;
  }

  /**
   * Get average consensus strength per cluster
   * @returns {Object} {cluster: avgStrength}
   */
  getClusterStrength() {
    this._ensureFitted('getClusterStrength');

    const strength = this.getConsensusStrength();
    const clusterStrengths = {};
    const clusterCounts = {};

    for (let i = 0; i < this.labels.length; i++) {
      const cluster = this.labels[i];
      if (cluster === -1) continue;

      clusterStrengths[cluster] = (clusterStrengths[cluster] || 0) + strength[i];
      clusterCounts[cluster] = (clusterCounts[cluster] || 0) + 1;
    }

    const result = {};
    for (const cluster in clusterStrengths) {
      result[cluster] = clusterStrengths[cluster] / clusterCounts[cluster];
    }

    return result;
  }

  /**
   * Get number of clusters (excluding noise)
   */
  get nClusters() {
    if (!this.fitted) return 0;
    return new Set(this.labels.filter(l => l !== -1)).size;
  }

  /**
   * Get number of noise points
   */
  get nNoise() {
    if (!this.fitted) return 0;
    return this.labels.filter(l => l === -1).length;
  }

  /**
   * Get overall agreement score
   * Measures how consistent the input clusterings are
   * @returns {number} Score between 0 (no agreement) and 1 (perfect agreement)
   */
  get agreementScore() {
    if (!this.fitted) return 0;

    const n = this.labels.length;
    let totalAgreement = 0;
    let count = 0;

    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        totalAgreement += this.coAssocMatrix[i][j];
        count++;
      }
    }

    return count > 0 ? totalAgreement / count : 0;
  }

  /**
   * Each estimator's agreement with the consensus: `ari` is the adjusted Rand
   * index (Hubert & Arabie 1985, as scikit-learn's `adjusted_rand_score`),
   * noise (-1) counted as one more cluster; 1 is the same partition, 0 the
   * agreement expected by chance.
   * @returns {Array<{estimator: string, ari: number, nClusters: number, nNoise: number}>}
   */
  getEstimatorAgreement() {
    this._ensureFitted('getEstimatorAgreement');

    return (this.estimatorLabels || []).map((labels, i) => ({
      estimator: this.estimatorNames[i],
      ari: this._adjustedRandIndex(labels, this.labels),
      nClusters: new Set(labels.filter(l => l !== -1)).size,
      nNoise: labels.filter(l => l === -1).length
    }));
  }

  /**
   * Adjusted Rand index of two labelings, from the pair confusion matrix as
   * scikit-learn's `adjusted_rand_score` (1 when neither has a pair the other
   * splits, e.g. both one cluster).
   * @private
   */
  _adjustedRandIndex(labels1, labels2) {
    const n = labels1.length;
    const contingency = new Map();
    const sizes1 = new Map();
    const sizes2 = new Map();
    const count = (map, key) => map.set(key, (map.get(key) || 0) + 1);

    for (let i = 0; i < n; i++) {
      count(contingency, JSON.stringify([labels1[i], labels2[i]]));
      count(sizes1, labels1[i]);
      count(sizes2, labels2[i]);
    }

    const sumSquares = (map) => {
      let s = 0;
      for (const v of map.values()) s += v * v;
      return s;
    };
    // Ordered pairs of distinct rows: together in both (tp), in 1 only (fn),
    // in 2 only (fp), in neither (tn)
    const both = sumSquares(contingency);
    const tp = both - n;
    const fn = sumSquares(sizes1) - both;
    const fp = sumSquares(sizes2) - both;
    const tn = n * n - fp - fn - both;

    if (fn === 0 && fp === 0) return 1;
    return (2 * (tp * tn - fn * fp)) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn));
  }

  /**
   * Counts and agreement of the fit.
   * @returns {Object}
   */
  summary() {
    if (!this.fitted) {
      return {
        fitted: false,
        nEstimators: this.estimators.length,
        threshold: this.threshold
      };
    }

    const strength = this.getConsensusStrength();
    const clusterStrength = this.getClusterStrength();

    return {
      fitted: true,
      nEstimators: this.estimatorLabels ? this.estimatorLabels.length : this.estimators.length,
      threshold: this.threshold,
      nClusters: this.nClusters,
      nNoise: this.nNoise,
      nSamples: this.labels.length,
      noiseRatio: this.nNoise / this.labels.length,
      overallAgreement: this.agreementScore,
      avgConsensusStrength: strength.reduce((a, b) => a + b, 0) / strength.length,
      clusterStrengths: clusterStrength
    };
  }

  /**
   * Labels, co-association matrix and each estimator's labels as a plain
   * object (the estimators themselves are not saved).
   * @returns {Object}
   */
  toJSON() {
    return {
      __class__: 'ConsensusCluster',
      threshold: this.threshold,
      linkage: this.linkage,
      fitted: this.fitted,
      labels: this.labels,
      coAssocMatrix: this.coAssocMatrix,
      nEstimators: this.estimatorLabels ? this.estimatorLabels.length : this.estimators.length,
      estimatorNames: this.estimatorNames,
      estimatorLabels: this.estimatorLabels
    };
  }

  /**
   * Restore the results of `toJSON()`: labels, strengths, agreement and
   * summary work; `fit` does not, the estimators not being saved.
   * @param {Object} obj
   * @returns {ConsensusCluster}
   */
  static fromJSON(obj) {
    const instance = new ConsensusCluster({
      estimators: [],
      threshold: obj.threshold,
      linkage: obj.linkage,
      [RESTORE]: true
    });

    instance.fitted = obj.fitted;
    instance.labels = obj.labels;
    instance.coAssocMatrix = obj.coAssocMatrix;
    instance.estimatorNames = obj.estimatorNames ?? null;
    instance.estimatorLabels = obj.estimatorLabels ?? null;

    return instance;
  }
}

export default ConsensusCluster;
