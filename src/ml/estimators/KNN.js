/**
 * K-Nearest Neighbors estimators (classifier & regressor).
 *
 * Provides scikit-learn style interfaces with support for:
 * - Multiple distance metrics (euclidean, manhattan, minkowski, etc.)
 * - Multiple algorithms (brute, kd_tree, ball_tree, auto)
 * - Radius-based neighbors
 * - Weighted predictions
 */

import { checkOptions } from '../../core/estimators/options.js';
import { Classifier, Regressor, Estimator, registerSerializable } from '../../core/estimators/estimator.js';
import { LabelEncoder as _LabelEncoder, prepareX, prepareXY } from '../../core/table.js';
import { mean } from '../../core/math.js';
import { euclidean, manhattan as _manhattan, minkowski, chebyshev as _chebyshev, cosine as _cosine, getDistanceFunction } from '../distances.js';

// ============= KD-Tree for fast nearest neighbor search =============

class KDNode {
  constructor(point, idx, axis, left = null, right = null) {
    this.point = point;
    this.idx = idx;
    this.axis = axis;
    this.left = left;
    this.right = right;
  }
}

class KDTree {
  constructor(data, indices = null) {
    this.root = this._buildTree(data, indices || data.map((_, i) => i), 0);
  }

  _buildTree(data, indices, depth) {
    if (indices.length === 0) return null;
    if (indices.length === 1) {
      return new KDNode(data[indices[0]], indices[0], null);
    }

    const k = data[0].length;
    const axis = depth % k;

    // Sort by axis
    const sorted = indices.slice().sort((a, b) => data[a][axis] - data[b][axis]);
    const median = Math.floor(sorted.length / 2);

    return new KDNode(
      data[sorted[median]],
      sorted[median],
      axis,
      this._buildTree(data, sorted.slice(0, median), depth + 1),
      this._buildTree(data, sorted.slice(median + 1), depth + 1)
    );
  }

  kNearest(point, k, distFn = euclidean) {
    const best = [];

    const search = (node, depth = 0) => {
      if (!node) return;

      const dist = distFn(point, node.point);

      if (best.length < k || dist < best[best.length - 1].dist) {
        best.push({ dist, idx: node.idx });
        best.sort((a, b) => a.dist - b.dist);
        if (best.length > k) {
          best.pop();
        }
      }

      if (!node.left && !node.right) return;

      const axis = node.axis;
      const diff = point[axis] - node.point[axis];

      const nearSide = diff < 0 ? node.left : node.right;
      const farSide = diff < 0 ? node.right : node.left;

      search(nearSide, depth + 1);

      // Check if we need to search the other side
      if (best.length < k || Math.abs(diff) < best[best.length - 1].dist) {
        search(farSide, depth + 1);
      }
    };

    search(this.root);
    return best;
  }

  radiusNeighbors(point, radius, distFn = euclidean) {
    const neighbors = [];

    const search = (node) => {
      if (!node) return;

      const dist = distFn(point, node.point);
      if (dist <= radius) {
        neighbors.push({ dist, idx: node.idx });
      }

      if (!node.left && !node.right) return;

      const axis = node.axis;
      const diff = point[axis] - node.point[axis];

      if (diff < 0) {
        search(node.left);
        if (Math.abs(diff) <= radius) {
          search(node.right);
        }
      } else {
        search(node.right);
        if (Math.abs(diff) <= radius) {
          search(node.left);
        }
      }
    };

    search(this.root);
    return neighbors.sort((a, b) => a.dist - b.dist);
  }
}

// ============= Helper Functions =============

function buildDataset(X, y, _opts = {}) {
  if (
    X &&
    typeof X === 'object' &&
    !Array.isArray(X) &&
    (X.data || X.X || X.columns)
  ) {
    const prepared = prepareXY({
      X: X.X || X.columns,
      y: X.y,
      data: X.data,
      omit_missing: X.omit_missing !== undefined ? X.omit_missing : true,
      encoders: X.encoders,
    });
    return {
      X: prepared.X,
      y: prepared.y,
      columns: prepared.columnsX,
      encoders: prepared.encoders,
    };
  }

  if (!Array.isArray(X) || !Array.isArray(y)) {
    throw new Error('KNN fit expects arrays for X and y (or a table object).');
  }

  return { X, y, columns: null, encoders: null };
}

function preparePredictInput(X, storedColumns, _opts = {}) {
  if (
    X &&
    typeof X === 'object' &&
    !Array.isArray(X) &&
    (X.data || X.X || X.columns)
  ) {
    const prepared = prepareX({
      columns: X.X || X.columns || storedColumns,
      data: X.data,
      omit_missing: X.omit_missing !== undefined ? X.omit_missing : true,
    });
    return prepared.X;
  }

  return Array.isArray(X[0]) ? X : X.map((row) => [row]);
}

function bruteForceNeighbors(trainX, point, k, distFn) {
  const distances = [];
  for (let i = 0; i < trainX.length; i++) {
    const dist = distFn(trainX[i], point);
    distances.push({ dist, idx: i });
  }

  distances.sort((a, b) => a.dist - b.dist);
  return distances.slice(0, k);
}

function bruteForceRadiusNeighbors(trainX, point, radius, distFn) {
  const neighbors = [];
  for (let i = 0; i < trainX.length; i++) {
    const dist = distFn(trainX[i], point);
    if (dist <= radius) {
      neighbors.push({ dist, idx: i });
    }
  }
  return neighbors.sort((a, b) => a.dist - b.dist);
}

// ============= KNN Base Class =============

class KNNBase extends Estimator {
  constructor({
    k = 5,
    weights = 'uniform',
    algorithm = 'auto',
    metric = 'euclidean',
    p = 2
  } = {}) {
    super({ k, weights, algorithm, metric, p });
    if (k <= 0) throw new Error('k must be positive');
    this.k = k;
    this.weights = weights;
    this.algorithm = algorithm;
    this.metric = metric;
    this.p = p;

    // Get distance function
    if (metric === 'minkowski') {
      this.distFn = (a, b) => minkowski(a, b, p);
    } else {
      this.distFn = getDistanceFunction(metric);
    }

    this.X = null;
    this.y = null;
    this.columns = null;
    this.kdtree = null;
  }

  _fitBase(X, y) {
    const prepared = buildDataset(X, y);
    this.X = prepared.X.map((row) => Array.isArray(row) ? row.map(Number) : [Number(row)]);
    this.y = prepared.y;
    this.columns = prepared.columns;
    this.fitted = true;
    this.encoders = prepared.encoders || null;

    // Build KD-tree if appropriate
    const useKDTree = this.algorithm === 'kd_tree' ||
      (this.algorithm === 'auto' && this.X.length > 30 && this.metric === 'euclidean');

    if (useKDTree) {
      try {
        this.kdtree = new KDTree(this.X);
      } catch (_e) {
        // Fall back to brute force
        this.kdtree = null;
      }
    }

    return prepared;
  }

  _preparePredict(X) {
    this._ensureFitted('predict');
    return preparePredictInput(X, this.columns);
  }

  _getNeighbors(point, k) {
    if (this.kdtree && this.metric === 'euclidean') {
      return this.kdtree.kNearest(point, k, this.distFn);
    }
    return bruteForceNeighbors(this.X, point, k, this.distFn);
  }

  _getRadiusNeighbors(point, radius) {
    if (this.kdtree && this.metric === 'euclidean') {
      return this.kdtree.radiusNeighbors(point, radius, this.distFn);
    }
    return bruteForceRadiusNeighbors(this.X, point, radius, this.distFn);
  }

  _neighborWeights(neighbors) {
    if (this.weights === 'distance') {
      // As scikit-learn: when some neighbours are at distance zero, they
      // alone count (weight 1 each, the others 0)
      if (neighbors.some(({ dist }) => dist === 0)) {
        return neighbors.map(({ dist, idx }) => ({ idx, weight: dist === 0 ? 1 : 0 }));
      }
      return neighbors.map(({ dist, idx }) => ({ idx, weight: 1 / dist }));
    }
    return neighbors.map(({ idx }) => ({ idx, weight: 1 }));
  }
}

// ============= KNN Classifier =============

/**
 * k-nearest-neighbours classifier: (weighted) vote of the k closest training rows.
 *
 * Fit on arrays, `fit(X, y)`, or on a table (an array of row objects, or an
 * Arquero table), `fit({ X: ['x1', 'x2'], y: 'label', data })`;
 * `predict({ data })` then reads the same columns. String labels come back as
 * strings; `classes_` lists the classes in sorted order, as scikit-learn's,
 * and a tied vote goes to the first of them.
 */
export class KNNClassifier extends Classifier {
  /**
   * @param {Object} [opts]
   * @param {number} [opts.k=5] - Number of neighbours
   * @param {'uniform'|'distance'} [opts.weights='uniform'] - Neighbour weights; `'distance'` weighs by 1 / distance,
   *   and where some neighbours are at distance zero, only they count (weight 1 each), as scikit-learn
   * @param {'auto'|'kd_tree'|'brute'} [opts.algorithm='auto'] - `'auto'` uses a KD-tree for Euclidean
   *   distance and over 30 rows
   * @param {'euclidean'|'manhattan'|'minkowski'|'chebyshev'|'cosine'|'hamming'|'canberra'|'gower'|Function}
   *   [opts.metric='euclidean'] - Distance, or `(a, b) => number`
   * @param {number} [opts.p=2] - Minkowski power
   */
  constructor(opts = {}) {
    checkOptions('KNNClassifier', opts);
    super(opts);
    this.knn = new KNNBase(opts);
  }

  /**
   * Fit the classifier by storing the training data.
   * @param {Array<Array<number>>|Object} X - Feature matrix (n samples × p features), or `{ X, y, data }`
   * @param {Array<number>|Array<string>} [y] - Class labels
   * @returns {this} The fitted estimator (for chaining)
   */
  fit(X, y = null) {
    const prepared = this.knn._fitBase(X, y);
    // Use centralized label encoder extraction
    this._extractLabelEncoder(prepared);
    // Classes in sorted order (classes_), as scikit-learn's; labels other
    // than numbers are kept as their index in that order
    const { numericY, classes } = this._getClasses(prepared.y, false);
    this.classes_ = classes;
    this.knn.y = numericY;
    this.fitted = true;
    return this;
  }

  /**
   * Each row's (weighted) votes, one per class of `classes_`, as
   * scikit-learn's KNeighborsClassifier sums them.
   * @private
   */
  _votes(X) {
    const prepared = this.knn._preparePredict(X);
    const data = prepared.X || prepared;
    const { y: trainY } = this.knn;
    const index = new Map(this._classCodes().map((code, k) => [code, k]));
    return data.map((point) => {
      const neighbors = this.knn._getNeighbors(point, this.knn.k);
      const votes = new Array(index.size).fill(0);
      for (const { idx, weight } of this.knn._neighborWeights(neighbors)) {
        votes[index.get(trainY[idx])] += weight;
      }
      return votes;
    });
  }

  /**
   * Predict class labels for samples in X by majority (weighted) vote; a tie
   * goes to the first class of `classes_` (sorted order), as scikit-learn.
   * @param {Array<Array<number>>|Object} X - Feature matrix, or `{ data }`
   * @param {Object} [options] - Prediction options
   * @param {boolean} [options.decode] - Decode numeric predictions back to
   *   original labels (defaults to true when a label encoder is present)
   * @returns {Array<number>|Array<string>} Predicted class labels
   */
  predict(X, { decode = !!this.labelEncoder_ } = {}) {
    const codes = this._classCodes();
    const predictions = this._votes(X).map((votes) => {
      let best = 0;
      for (let k = 1; k < votes.length; k++) {
        if (votes[k] > votes[best]) best = k;
      }
      return codes[best];
    });

    // Use centralized label decoder
    if (decode || !this.labelEncoder_) {
      return this._decodeLabels(predictions);
    }

    return predictions;
  }

  /**
   * Class probabilities: the neighbours' (weighted) vote shares.
   * @param {Array<Array<number>>|Object} X - Feature matrix, or `{ data }`
   * @param {Object} [options]
   * @param {boolean} [options.decode] - Key by original label (default when labels were encoded)
   * @returns {Array<Object<string, number>>} One object per row, keyed by class in `classes_` order
   */
  predictProba(X, { decode = !!this.labelEncoder_ } = {}) {
    const keys = decode || !this.labelEncoder_ ? this.classes_ : this._classCodes();
    return this._votes(X).map((votes) => {
      // Normalized by the sum over classes, as scikit-learn
      const total = votes.reduce((a, b) => a + b, 0);
      const proba = {};
      keys.forEach((key, k) => {
        proba[key] = total === 0 ? 0 : votes[k] / total;
      });
      return proba;
    });
  }

  /**
   * Find neighbors within a given radius
   * @param {Array} X - Query points
   * @param {number} radius - Radius within which to find neighbors
   * @returns {Array<Array>} Indices of neighbors for each query point
   */
  radiusNeighbors(X, radius) {
    const data = this.knn._preparePredict(X);
    const prepared = data.X || data;
    const result = [];

    for (const point of prepared) {
      const neighbors = this.knn._getRadiusNeighbors(point, radius);
      result.push(neighbors.map(n => n.idx));
    }

    return result;
  }

  /**
   * Find K nearest neighbors
   * @param {Array} X - Query points
   * @param {number} nNeighbors - Number of neighbors (default: this.k)
   * @returns {Object} {distances, indices}
   */
  kneighbors(X, nNeighbors = null) {
    const k = nNeighbors || this.knn.k;
    const data = this.knn._preparePredict(X);
    const prepared = data.X || data;
    const distances = [];
    const indices = [];

    for (const point of prepared) {
      const neighbors = this.knn._getNeighbors(point, k);
      distances.push(neighbors.map(n => n.dist));
      indices.push(neighbors.map(n => n.idx));
    }

    return { distances, indices };
  }
}

// ============= KNN Regressor =============

/**
 * k-nearest-neighbours regressor: (weighted) mean of the k closest training rows.
 *
 * Fit on arrays, `fit(X, y)`, or on a table, `fit({ X: ['x1', 'x2'], y: 'y', data })`;
 * `predict({ data })` then reads the same columns.
 */
export class KNNRegressor extends Regressor {
  /**
   * @param {Object} [opts]
   * @param {number} [opts.k=5] - Number of neighbours
   * @param {'uniform'|'distance'} [opts.weights='uniform'] - Neighbour weights; `'distance'` weighs by 1 / distance,
   *   and where some neighbours are at distance zero, only they count (weight 1 each), as scikit-learn
   * @param {'auto'|'kd_tree'|'brute'} [opts.algorithm='auto'] - `'auto'` uses a KD-tree for Euclidean
   *   distance and over 30 rows
   * @param {'euclidean'|'manhattan'|'minkowski'|'chebyshev'|'cosine'|'hamming'|'canberra'|'gower'|Function}
   *   [opts.metric='euclidean'] - Distance, or `(a, b) => number`
   * @param {number} [opts.p=2] - Minkowski power
   */
  constructor(opts = {}) {
    checkOptions('KNNRegressor', opts);
    super(opts);
    this.knn = new KNNBase(opts);
  }

  /**
   * Fit the regressor by storing the training data.
   * @param {Array<Array<number>>|Object} X - Feature matrix (n samples × p features), or `{ X, y, data }`
   * @param {Array<number>} [y] - Target values
   * @returns {this} The fitted estimator (for chaining)
   */
  fit(X, y = null) {
    this.knn._fitBase(X, y);
    this.fitted = true;
    return this;
  }

  /**
   * Predict target values for samples in X by (weighted) neighbor averaging.
   * @param {Array<Array<number>>|Object} X - Feature matrix, or `{ data }`
   * @returns {Array<number>} Predicted target values
   */
  predict(X) {
    const data = this.knn._preparePredict(X);
    const predictions = [];
    const { y: trainY } = this.knn;

    for (const point of data) {
      const neighbors = this.knn._getNeighbors(point, this.knn.k);
      const weighted = this.knn._neighborWeights(neighbors);
      const totalWeight = weighted.reduce((acc, w) => acc + w.weight, 0);

      if (totalWeight === 0) {
        const neighborValues = neighbors.map((n) => Number(trainY[n.idx]));
        predictions.push(mean(neighborValues));
        continue;
      }

      let sum = 0;
      for (const { idx, weight } of weighted) {
        sum += Number(trainY[idx]) * weight;
      }
      predictions.push(sum / totalWeight);
    }

    return predictions;
  }

  /**
   * Find neighbors within a given radius
   * @param {Array} X - Query points
   * @param {number} radius - Radius within which to find neighbors
   * @returns {Array<Array>} Indices of neighbors for each query point
   */
  radiusNeighbors(X, radius) {
    const data = this.knn._preparePredict(X);
    const prepared = data.X || data;
    const result = [];

    for (const point of prepared) {
      const neighbors = this.knn._getRadiusNeighbors(point, radius);
      result.push(neighbors.map(n => n.idx));
    }

    return result;
  }

  /**
   * Find K nearest neighbors
   * @param {Array} X - Query points
   * @param {number} nNeighbors - Number of neighbors (default: this.k)
   * @returns {Object} {distances, indices}
   */
  kneighbors(X, nNeighbors = null) {
    const k = nNeighbors || this.knn.k;
    const data = this.knn._preparePredict(X);
    const prepared = data.X || data;
    const distances = [];
    const indices = [];

    for (const point of prepared) {
      const neighbors = this.knn._getNeighbors(point, k);
      distances.push(neighbors.map(n => n.dist));
      indices.push(neighbors.map(n => n.idx));
    }

    return { distances, indices };
  }
}


registerSerializable({ KDNode, KDTree, KNNBase, KNNClassifier, KNNRegressor });

export default {
  KNNClassifier,
  KNNRegressor,
};
