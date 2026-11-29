import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { GridSearchCV } from '../src/ml/pipeline.js';
import { BranchPipeline } from '../src/pipeline/BranchPipeline.js';
import { DecisionTreeClassifier, KNNClassifier } from '../src/ml/index.js';

// Penguins and scikit-learn's VotingClassifier(voting='hard') on fixed branch
// predictions (tests_compare-to-python/classifiers_reference.py)
const ref = JSON.parse(readFileSync(new URL('./fixtures/classifiers-sklearn.json', import.meta.url), 'utf8'));
const table = { X: ref.features, y: 'species' };

describe('GridSearchCV (pipeline)', () => {
  it('should accept table descriptors for fit()', () => {
    const data = [
      { feature: 1, target: 1 },
      { feature: 2, target: 2 },
      { feature: 3, target: 3 },
      { feature: 4, target: 4 },
    ];

    const grid = new GridSearchCV(
      (params) => ({
        offset: params.offset,
        mean: 0,
        fit(X, y) {
          this.mean = y.reduce((sum, val) => sum + val, 0) / y.length;
          return this;
        },
        predict(X) {
          return X.map(() => this.mean + this.offset);
        },
      }),
      { offset: [0, 0.5] },
      (yTrue, yPred) => -yTrue.reduce((acc, val, idx) => acc + Math.abs(val - yPred[idx]), 0),
      2,
    );

    grid.fit({ data, X: ['feature'], y: 'target' });

    expect(grid.bestParams).toHaveProperty('offset');
    expect(grid.bestEstimator).not.toBeNull();
    const preds = grid.predict([[10]]);
    expect(Array.isArray(preds)).toBe(true);
    expect(preds).toHaveLength(1);
  });

  it('should spread fold remainders evenly and reuse one split across candidates', () => {
    const X = [[1], [2], [3], [4], [5], [6], [7]];
    const y = [1, 2, 3, 4, 5, 6, 7];
    const seenByOffset = new Map();

    const grid = new GridSearchCV(
      (params) => ({
        offset: params.offset,
        fit(_X, yTrain) {
          if (yTrain.length < y.length) {
            if (!seenByOffset.has(params.offset)) {
              seenByOffset.set(params.offset, []);
            }
            seenByOffset.get(params.offset).push(yTrain);
          }
          return this;
        },
        predict(XTest) {
          return XTest.map(([v]) => v + this.offset);
        },
      }),
      { offset: [0, 1] },
      (yTrue, yPred) => -yTrue.reduce((acc, v, i) => acc + Math.abs(v - yPred[i]), 0),
      3,
    );

    grid.fit(X, y);

    const baseline = seenByOffset.get(0);
    // 7 samples across 3 folds => test sizes [3, 2, 2], train sizes [4, 5, 5]
    expect(baseline.map((arr) => arr.length)).toEqual([4, 5, 5]);
    expect(seenByOffset.get(1)).toEqual(baseline);
  });
});

describe('BranchPipeline vote combiners', () => {
  // A branch that predicts fixed labels
  const fixed = (labels) => ({ fit() { return this; }, predict: () => labels });

  it.each(ref.vote.map((c) => [`${c.predictions[0].length} branches, weights ${JSON.stringify(c.weights)}`, c]))(
    'match sklearn VotingClassifier(voting="hard"), ties included: %s',
    (_name, c) => {
      const branches = Object.fromEntries(c.predictions[0].map((_, j) => [`b${j}`, fixed(c.predictions.map((row) => row[j]))]));
      const pipe = new BranchPipeline({ branches, combiner: c.weights ? 'weighted_vote' : 'vote', weights: c.weights });
      const X = c.predictions.map((_, i) => [i]);
      pipe.fit(X);
      expect(pipe.predict(X)).toEqual(c.combined);
    },
  );

  it('keep numeric labels numbers', () => {
    const pipe = new BranchPipeline({
      branches: { a: fixed([1, 2, 2.5]), b: fixed([1, 3, 2.5]), c: fixed([0, 3, -1]) },
      combiner: 'vote',
    });
    pipe.fit([[0], [1], [2]]);
    expect(pipe.predict([[0], [1], [2]])).toEqual([1, 3, 2.5]);
  });

  it('vote the species of fitted classifiers, on a table', () => {
    const pipe = new BranchPipeline({
      branches: {
        knn1: new KNNClassifier({ k: 1 }),
        knn7: new KNNClassifier({ k: 7 }),
        tree: new DecisionTreeClassifier({ maxDepth: 3 }),
      },
      combiner: 'weighted_vote',
      weights: [1, 2, 2],
    });
    pipe.fit({ ...table, data: ref.train });
    const predicted = pipe.predict({ data: ref.test });
    expect(predicted).toHaveLength(ref.test.length);
    const all = pipe.predictAll({ data: ref.test });
    const weights = { knn1: 1, knn7: 2, tree: 2 };
    predicted.forEach((label, i) => {
      const votes = {};
      for (const [name, w] of Object.entries(weights)) votes[all[name][i]] = (votes[all[name][i]] || 0) + w;
      const top = Math.max(...Object.values(votes));
      // A tie goes to the first label in sort order
      expect(label).toBe(Object.keys(votes).filter((k) => votes[k] === top).sort()[0]);
    });
    expect(predicted.filter((p, i) => p === ref.test[i].species).length).toBeGreaterThan(ref.test.length * 0.8);
  });
});
