/**
 * Random Forest estimators built on top of Decision Trees.
 */

import { checkOptions } from '../../core/estimators/options.js';
import { createRng } from '@tangent.to/proba';
import { Classifier, Regressor, Estimator, registerSerializable } from "../../core/estimators/estimator.js";
import { prepareXY, prepareX } from "../../core/table.js";
import {
  DecisionTreeClassifier,
  DecisionTreeRegressor,
} from "./DecisionTree.js";

function toNumericMatrix(X) {
  return X.map((row) => (Array.isArray(row) ? row.map(Number) : [Number(row)]));
}

function bootstrapSample(X, y, random, maxSamples = null) {
  const n = X.length;
  const sampleSize = maxSamples !== null ? Math.min(maxSamples, n) : n;
  const XSample = [];
  const ySample = [];
  const indices = [];
  const oobIndices = new Set(Array.from({ length: n }, (_, i) => i));

  for (let i = 0; i < sampleSize; i++) {
    const idx = Math.floor(random() * n);
    XSample.push(X[idx]);
    ySample.push(y[idx]);
    indices.push(idx);
    oobIndices.delete(idx);
  }

  return { XSample, ySample, indices, oobIndices: Array.from(oobIndices) };
}

/** Seeded draws from proba's generator, the one the suite seeds with; Math.random when unseeded. */
function createRandomGenerator(seed) {
  if (seed === null || seed === undefined) return Math.random;
  return createRng(seed).float;
}

function prepareDataset(X, y) {
  if (
    X &&
    typeof X === "object" &&
    !Array.isArray(X) &&
    (X.data || X.X || X.columns)
  ) {
    const prepared = prepareXY({
      X: X.X || X.columns,
      y: X.y,
      data: X.data,
      omit_missing: X.omit_missing !== undefined ? X.omit_missing : true,
      encoders: X.encoders, // Pass encoders for label encoding
    });
    return {
      X: toNumericMatrix(prepared.X),
      y: prepared.y,
      columns: prepared.columnsX,
      encoders: prepared.encoders, // Return encoders
    };
  }
  return {
    X: toNumericMatrix(X),
    y: Array.isArray(y) ? y.slice() : Array.from(y),
    columns: null,
    encoders: null,
  };
}

function preparePredict(X, columns) {
  if (
    X &&
    typeof X === "object" &&
    !Array.isArray(X) &&
    (X.data || X.X || X.columns)
  ) {
    const prepared = prepareX({
      columns: X.X || X.columns || columns,
      data: X.data,
      omit_missing: X.omit_missing !== undefined ? X.omit_missing : true,
    });
    return toNumericMatrix(prepared.X);
  }
  return toNumericMatrix(X);
}

function applyClassWeights(y, classWeight) {
  if (!classWeight) return null;

  const weights = new Array(y.length).fill(1);
  if (classWeight === "balanced") {
    const counts = new Map();
    y.forEach((label) => counts.set(label, (counts.get(label) || 0) + 1));
    const nSamples = y.length;
    const nClasses = counts.size;
    const weightMap = new Map();
    counts.forEach((count, label) => {
      weightMap.set(label, nSamples / (nClasses * count));
    });
    y.forEach((label, i) => {
      weights[i] = weightMap.get(label);
    });
  } else if (typeof classWeight === "object") {
    y.forEach((label, i) => {
      weights[i] = classWeight[label] ?? 1;
    });
  }
  return weights;
}

function applySampleWeights(y, sampleWeight, classWeights) {
  if (!sampleWeight && !classWeights) return null;

  const n = y.length;
  const weights = new Array(n).fill(1);

  if (classWeights) {
    for (let i = 0; i < n; i++) {
      weights[i] *= classWeights[i];
    }
  }

  if (sampleWeight) {
    for (let i = 0; i < n; i++) {
      weights[i] *= sampleWeight[i];
    }
  }

  return weights;
}

function weightedBootstrapSample(X, y, weights, random, maxSamples = null) {
  const n = X.length;
  const sampleSize = maxSamples !== null ? Math.min(maxSamples, n) : n;

  if (!weights) {
    return bootstrapSample(X, y, random, maxSamples);
  }

  // Compute cumulative weights for weighted sampling
  const totalWeight = weights.reduce((a, b) => a + b, 0);
  const cumWeights = new Array(n);
  cumWeights[0] = weights[0] / totalWeight;
  for (let i = 1; i < n; i++) {
    cumWeights[i] = cumWeights[i - 1] + weights[i] / totalWeight;
  }

  const XSample = [];
  const ySample = [];
  const indices = [];
  const oobIndices = new Set(Array.from({ length: n }, (_, i) => i));

  for (let i = 0; i < sampleSize; i++) {
    const r = random();
    let idx = 0;
    for (let j = 0; j < n; j++) {
      if (r <= cumWeights[j]) {
        idx = j;
        break;
      }
    }
    XSample.push(X[idx]);
    ySample.push(y[idx]);
    indices.push(idx);
    oobIndices.delete(idx);
  }

  return { XSample, ySample, indices, oobIndices: Array.from(oobIndices) };
}

class RandomForestBase extends Estimator {
  constructor({
    nEstimators = 50,
    maxDepth = 10,
    minSamplesSplit = 2,
    maxFeatures = null,
    minImpurityDecrease = 0.0,
    maxSamples = null,
    classWeight = null,
    warmStart = false,
    oobScore = false,
    task = "classification",
    seed = null,
  } = {}) {
    super({ nEstimators, maxDepth, minSamplesSplit, maxFeatures, minImpurityDecrease, maxSamples, classWeight, warmStart, oobScore, task, seed });
    this.nEstimators = nEstimators;
    this.maxDepth = maxDepth;
    this.minSamplesSplit = minSamplesSplit;
    this.maxFeatures = maxFeatures;
    this.minImpurityDecrease = minImpurityDecrease;
    this.maxSamples = maxSamples;
    this.classWeight = classWeight;
    this.warmStart = warmStart;
    this.oobScore = oobScore;
    this.task = task;
    this.seed = seed;
    this.trees = [];
    this.columns = null;
    this.random = createRandomGenerator(seed);
    this._featureImportances = null;
    this._oobScore = null;
    this._oobDecisionFunction = null;
  }

  /**
   * Fit the random forest on training data.
   * @param {Array<Array<number>>} X - Feature matrix (n samples × p features)
   * @param {Array<number>} y - Target values (class labels or regression targets)
   * @param {Array<number>|null} [sampleWeight] - Optional per-sample weights
   * @returns {this} The fitted estimator (for chaining)
   */
  fit(X, y, sampleWeight = null) {
    const prepared = prepareDataset(X, y);
    return this._fitPrepared(
      prepared.X,
      prepared.y,
      prepared.columns,
      sampleWeight,
    );
  }

  _fitPrepared(X, y, columns, sampleWeight = null) {
    this.columns = columns;

    const featureCount = X[0].length;
    const nSamples = X.length;
    const defaultMaxFeatures =
      this.task === "classification"
        ? Math.max(1, Math.floor(Math.sqrt(featureCount)))
        : Math.max(1, Math.floor(featureCount / 3));
    const featureBagSize = this.maxFeatures || defaultMaxFeatures;
    this.classes =
      this.task === "classification" ? Array.from(new Set(y)) : null;

    // Apply class weights if specified
    const classWeights =
      this.task === "classification"
        ? applyClassWeights(y, this.classWeight)
        : null;

    // Combine class weights and sample weights
    const combinedWeights = applySampleWeights(y, sampleWeight, classWeights);

    // Warm start: keep existing trees if enabled
    const startIdx = this.warmStart ? this.trees.length : 0;
    if (!this.warmStart) {
      this.trees = [];
    }

    // Initialize feature importances
    const featureImportances = new Array(featureCount).fill(0);

    // Initialize OOB tracking
    const oobPredictions = this.oobScore
      ? new Array(nSamples).fill(null).map(() => [])
      : null;

    for (let i = startIdx; i < this.nEstimators; i++) {
      const { XSample, ySample, oobIndices } = weightedBootstrapSample(
        X,
        y,
        combinedWeights,
        this.random,
        this.maxSamples,
      );

      const treeOpts = {
        maxDepth: this.maxDepth,
        minSamplesSplit: this.minSamplesSplit,
        minGain: this.minImpurityDecrease,
        maxFeatures: featureBagSize,
        random: this.random,
      };

      const tree =
        this.task === "classification"
          ? new DecisionTreeClassifier(treeOpts)
          : new DecisionTreeRegressor(treeOpts);

      tree.fit(XSample, ySample);
      this.trees.push(tree);

      // Accumulate the tree's impurity-decrease feature importances
      // (computed and normalized during tree building)
      const treeImportances = tree.tree.featureImportances;
      for (let f = 0; f < featureCount; f++) {
        featureImportances[f] += treeImportances[f];
      }

      // Compute OOB predictions if enabled: a classification tree's leaf
      // class shares (averaged as scikit-learn's oob_decision_function_), a
      // regression tree's prediction
      if (this.oobScore && oobIndices.length > 0) {
        const oobX = oobIndices.map((idx) => X[idx]);
        const oobPreds = this.task === "classification" ? tree.predictProba(oobX) : tree.predict(oobX);
        oobIndices.forEach((idx, j) => {
          oobPredictions[idx].push(oobPreds[j]);
        });
      }
    }

    // Normalize feature importances
    const totalImportance = featureImportances.reduce((a, b) => a + b, 0);
    if (totalImportance > 0) {
      this._featureImportances = featureImportances.map(
        (x) => x / totalImportance,
      );
    } else {
      this._featureImportances = featureImportances;
    }

    // Compute OOB score if enabled
    if (this.oobScore) {
      this._computeOOBScore(oobPredictions, y);
    }

    this.fitted = true;
    return this;
  }

  _computeOOBScore(oobPredictions, yTrue) {
    const n = yTrue.length;
    let validCount = 0;
    let correct = 0;
    let mse = 0;

    if (this.task === "classification") {
      // Classes in sorted order, so a tie goes to the first, as scikit-learn's argmax
      const classes = [...this.classes].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      const decision = oobPredictions.map((probas) => {
        if (probas.length === 0) return null;
        return classes.map((c) => probas.reduce((t, p) => t + (p[c] || 0), 0) / probas.length);
      });
      for (let i = 0; i < n; i++) {
        if (!decision[i]) continue;
        validCount++;
        let best = 0;
        for (let k = 1; k < classes.length; k++) if (decision[i][k] > decision[i][best]) best = k;
        if (classes[best] === yTrue[i]) correct++;
      }
      this._oobScore = validCount > 0 ? correct / validCount : null;
      this._oobDecisionFunction = decision;
      return;
    } else {
      // Regression: R² of the mean OOB prediction, over the rows that have one
      const rows = [];
      for (let i = 0; i < n; i++) if (oobPredictions[i].length > 0) rows.push(i);
      validCount = rows.length;
      const meanPred = (i) => oobPredictions[i].reduce((a, b) => a + b, 0) / oobPredictions[i].length;
      for (const i of rows) mse += (meanPred(i) - yTrue[i]) ** 2;
      if (validCount > 0) {
        const yMean = rows.reduce((t, i) => t + yTrue[i], 0) / validCount;
        const totalSS = rows.reduce((t, i) => t + (yTrue[i] - yMean) ** 2, 0);
        this._oobScore = totalSS > 0 ? 1 - mse / totalSS : null;
      } else {
        this._oobScore = null;
      }
      this._oobDecisionFunction = oobPredictions.map((p, i) => (p.length ? meanPred(i) : null));
    }
  }

  _predictRaw(X) {
    const data = preparePredict(X, this.columns);
    const predictions = [];

    for (const row of data) {
      if (this.task === "classification") {
        const votes = new Map();
        this.trees.forEach((tree) => {
          const pred = tree.predict([row])[0];
          votes.set(pred, (votes.get(pred) || 0) + 1);
        });
        let bestLabel = null;
        let bestCount = -Infinity;
        for (const [label, count] of votes.entries()) {
          if (count > bestCount) {
            bestCount = count;
            bestLabel = label;
          }
        }
        predictions.push(bestLabel);
      } else {
        let sum = 0;
        this.trees.forEach((tree) => {
          sum += tree.predict([row])[0];
        });
        predictions.push(sum / this.trees.length);
      }
    }

    return predictions;
  }

  /**
   * Apply trees in the forest to X, return leaf indices.
   * Returns array of shape [n_samples, n_estimators].
   */
  apply(X) {
    this._ensureFitted('apply');

    const data = preparePredict(X, this.columns);
    const result = [];

    for (const row of data) {
      const leafIndices = [];
      for (const tree of this.trees) {
        const leafIdx = this._getLeafIndex(row, tree.tree.root, 0);
        leafIndices.push(leafIdx);
      }
      result.push(leafIndices);
    }

    return result;
  }

  _getLeafIndex(row, node, idx) {
    if (node.type === "leaf") {
      return idx;
    }
    if (row[node.feature] <= node.threshold) {
      return this._getLeafIndex(row, node.left, idx * 2 + 1);
    }
    return this._getLeafIndex(row, node.right, idx * 2 + 2);
  }

  /**
   * Return the decision path in the forest.
   * Returns indicator matrix of shape [n_samples, n_nodes].
   */
  decisionPath(X) {
    this._ensureFitted('decisionPath');

    const data = preparePredict(X, this.columns);
    const paths = [];

    for (const row of data) {
      const treePaths = [];
      for (const tree of this.trees) {
        const path = [];
        this._recordPath(row, tree.tree.root, path);
        treePaths.push(path);
      }
      paths.push(treePaths);
    }

    return paths;
  }

  _recordPath(row, node, path) {
    if (!node) return;
    path.push(node);
    if (node.type === "leaf") return;

    if (row[node.feature] <= node.threshold) {
      this._recordPath(row, node.left, path);
    } else {
      this._recordPath(row, node.right, path);
    }
  }

  get featureImportances() {
    this._ensureFitted('featureImportances');
    return this._featureImportances;
  }

  get oobScoreValue() {
    this._ensureFitted('oobScoreValue');
    if (!this.oobScore) {
      throw new Error(
        "RandomForest: oobScore=true must be set to compute OOB score.",
      );
    }
    return this._oobScore;
  }
}

/**
 * Random forest classifier: bootstrapped CART trees (Gini); `predictProba`
 * averages the trees' leaf class shares and `predict` takes its most
 * probable class (the first of `classes_` on a tie), as scikit-learn's.
 *
 * Fit on arrays, `fit(X, y, sampleWeight)`, or on a table (an array of row
 * objects, or an Arquero table), `fit({ X: ['x1', 'x2'], y: 'label', data })`;
 * `predict({ data })` then reads the same columns. String labels come back as
 * strings. After `fit`: `featureImportances`, `classes_`, `oobScore`.
 *
 * @example
 * const rows = [
 *   { bill: 39.1, flipper: 181, species: 'Adelie' }, { bill: 39.5, flipper: 186, species: 'Adelie' },
 *   { bill: 40.3, flipper: 195, species: 'Adelie' }, { bill: 46.1, flipper: 211, species: 'Gentoo' },
 *   { bill: 50.0, flipper: 230, species: 'Gentoo' }, { bill: 48.7, flipper: 210, species: 'Gentoo' },
 * ];
 * const rf = new ml.RandomForestClassifier({ nEstimators: 100, seed: 1 });
 * rf.fit({ X: ['bill', 'flipper'], y: 'species', data: rows });
 * rf.predict({ data: [{ bill: 38, flipper: 185 }, { bill: 49, flipper: 220 }] }); // ['Adelie', 'Gentoo']
 * rf.featureImportances; // [0.61, 0.39]
 */
export class RandomForestClassifier extends Classifier {
  /**
   * @param {Object} [opts]
   * @param {number} [opts.nEstimators=50] - Number of trees
   * @param {number} [opts.maxDepth=10]
   * @param {number} [opts.minSamplesSplit=2] - Smallest node that is split
   * @param {number|null} [opts.maxFeatures=null] - Features drawn per split; null: floor(sqrt(p))
   * @param {number} [opts.minImpurityDecrease=0] - Smallest impurity decrease for a split
   * @param {number|null} [opts.maxSamples=null] - Bootstrap sample size (null: n)
   * @param {'balanced'|Object<string, number>|null} [opts.classWeight=null] - Class weights in the bootstrap draws,
   *   keyed by class label
   * @param {boolean} [opts.warmStart=false] - Keep the trees of the previous fit and add up to `nEstimators`
   * @param {boolean} [opts.oobScore=false] - Compute the out-of-bag score (`oobScore` getter)
   * @param {number|null} [opts.seed=null] - Seed; `null` uses `Math.random`
   */
  constructor(opts = {}) {
    checkOptions('RandomForestClassifier', opts);
    super(opts);
    this.forest = new RandomForestBase({ ...opts, task: "classification" });
  }

  /**
   * Fit the classifier on training data.
   * @param {Array<Array<number>>|Object} X - Feature matrix (n samples × p features), or `{ X, y, data }`
   * @param {Array<number>|Array<string>} [y] - Class labels
   * @param {Array<number>|null} [sampleWeight] - Per-sample weights of the bootstrap draws
   * @returns {this} The fitted estimator (for chaining)
   */
  fit(X, y = null, sampleWeight = null) {
    const prepared = prepareDataset(X, y);

    // Use centralized label encoder extraction
    this._extractLabelEncoder(prepared);

    // Use centralized class extraction to handle encoded labels
    const { numericY, classes } = this._getClasses(prepared.y, false);

    // Store classes on both this instance and the forest
    this.classes_ = classes;
    this.forest.classes_ = classes;
    this.forest.classes = classes;

    // classWeight is keyed by class label; the forest sees the class codes
    const { classWeight = null } = this.params;
    if (classWeight && typeof classWeight === "object") {
      const codes = this._classCodes();
      this.forest.classWeight = Object.fromEntries(
        classes.map((label, k) => [codes[k], classWeight[label] ?? 1]),
      );
    }

    // Fit forest with numeric labels using prepared data
    this.forest._fitPrepared(
      prepared.X,
      numericY,
      prepared.columns,
      sampleWeight,
    );

    this.fitted = true;
    return this;
  }

  /**
   * Predict class labels for samples in X: the class of highest
   * `predictProba` (the first in `classes_` order on a tie), as
   * scikit-learn's RandomForestClassifier, so the two always agree.
   * @param {Array<Array<number>>|Object} X - Feature matrix, or `{ data }`
   * @returns {Array<number>|Array<string>} Predicted class labels
   */
  predict(X) {
    return this._meanProba(X).map((p) => {
      let best = 0;
      for (let k = 1; k < p.length; k++) {
        if (p[k] > p[best]) best = k;
      }
      return this.classes_[best];
    });
  }

  /**
   * Class probabilities: the trees' leaf distributions, averaged.
   * @param {Array<Array<number>>|Object} X - Feature matrix, or `{ data }`
   * @returns {Array<Object<string, number>>} One object per row, keyed by class label in `classes_` order
   */
  predictProba(X) {
    return this._meanProba(X).map((p) => {
      const dist = {};
      this.classes_.forEach((label, k) => {
        dist[label] = p[k];
      });
      return dist;
    });
  }

  /**
   * Each row's mean of the trees' leaf class shares, one per class of
   * `classes_`, summed tree by tree as scikit-learn.
   * @private
   */
  _meanProba(X) {
    this._ensureFitted('predictProba');
    const data = preparePredict(X, this.forest.columns);
    // The trees are fit on the class codes, and key their leaf shares by them
    const codes = this._classCodes();
    const total = this.forest.trees.length;

    return data.map((row) => {
      const sums = codes.map(() => 0);
      this.forest.trees.forEach((tree) => {
        const leafProba = tree.predictProba([row])[0];
        codes.forEach((code, k) => {
          sums[k] += leafProba[code] || 0;
        });
      });
      return sums.map((v) => v / total);
    });
  }

  /**
   * Mean decrease in impurity of each feature, summing to 1.
   */
  get featureImportances() {
    return this.forest.featureImportances;
  }

  /**
   * Out-of-bag accuracy; needs `oobScore: true`, else throws.
   */
  get oobScore() {
    return this.forest.oobScoreValue;
  }

  /**
   * Leaf index of each row in each tree (rows × trees).
   */
  apply(X) {
    return this.forest.apply(X);
  }

  /**
   * Nodes each row passes through, per tree.
   */
  decisionPath(X) {
    return this.forest.decisionPath(X);
  }
}

/**
 * Random forest regressor: bootstrapped CART trees (MSE), mean prediction.
 *
 * Fit on arrays, `fit(X, y, sampleWeight)`, or on a table, `fit({ X: ['x1', 'x2'],
 * y: 'y', data })`; `predict({ data })` then reads the same columns. `score`
 * gives R²; after `fit`: `featureImportances`, `oobScore`.
 */
export class RandomForestRegressor extends Regressor {
  /**
   * @param {Object} [opts]
   * @param {number} [opts.nEstimators=50] - Number of trees
   * @param {number} [opts.maxDepth=10]
   * @param {number} [opts.minSamplesSplit=2] - Smallest node that is split
   * @param {number|null} [opts.maxFeatures=null] - Features drawn per split; null: floor(p / 3)
   * @param {number} [opts.minImpurityDecrease=0] - Smallest impurity decrease for a split
   * @param {number|null} [opts.maxSamples=null] - Bootstrap sample size (null: n)
   * @param {boolean} [opts.warmStart=false] - Keep the trees of the previous fit and add up to `nEstimators`
   * @param {boolean} [opts.oobScore=false] - Compute the out-of-bag score (`oobScore` getter)
   * @param {number|null} [opts.seed=null] - Seed; `null` uses `Math.random`
   */
  constructor(opts = {}) {
    checkOptions('RandomForestRegressor', opts);
    super(opts);
    this.forest = new RandomForestBase({ ...opts, task: "regression" });
  }

  /**
   * Fit the regressor on training data.
   * @param {Array<Array<number>>|Object} X - Feature matrix (n samples × p features), or `{ X, y, data }`
   * @param {Array<number>} [y] - Target values
   * @param {Array<number>|null} [sampleWeight] - Per-sample weights of the bootstrap draws
   * @returns {this} The fitted estimator (for chaining)
   */
  fit(X, y = null, sampleWeight = null) {
    this.forest.fit(X, y, sampleWeight);
    this.fitted = true;
    return this;
  }

  /**
   * Predict target values for samples in X.
   * @param {Array<Array<number>>|Object} X - Feature matrix, or `{ data }`
   * @returns {Array<number>} Predicted target values
   */
  predict(X) {
    return this.forest._predictRaw(X);
  }

  /**
   * Mean decrease in impurity of each feature, summing to 1.
   */
  get featureImportances() {
    return this.forest.featureImportances;
  }

  /**
   * Out-of-bag R²; needs `oobScore: true`, else throws.
   */
  get oobScore() {
    return this.forest.oobScoreValue;
  }

  /**
   * Leaf index of each row in each tree (rows × trees).
   */
  apply(X) {
    return this.forest.apply(X);
  }

  /**
   * Nodes each row passes through, per tree.
   */
  decisionPath(X) {
    return this.forest.decisionPath(X);
  }
}


registerSerializable({ RandomForestBase, RandomForestClassifier, RandomForestRegressor });

export default {
  RandomForestClassifier,
  RandomForestRegressor,
};
