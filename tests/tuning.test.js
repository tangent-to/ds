import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { distributions, GridSearchCV, RandomSearchCV } from '../src/ml/tuning.js';
import { KNNClassifier } from '../src/ml/index.js';
import { GLM } from '../src/stats/index.js';
import * as metrics from '../src/ml/metrics.js';

// Helper to create and fit a linear model using GLM
function fitLinearModel(X, y, options = {}) {
  const model = new GLM({ family: 'gaussian', intercept: options.intercept !== false });
  model.fit(X, y);
  return model;
}

describe('Hyperparameter Tuning', () => {
  // Simple dataset
  const X = [
    [1],
    [2],
    [3],
    [4],
    [5],
    [6],
    [7],
    [8],
    [9],
    [10],
  ];
  const y = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20];

  describe('GridSearchCV', () => {
    it('should search over parameter grid', () => {
      const fitFn = (Xtrain, ytrain, params) => {
        // Dummy params, just fit model
        return fitLinearModel(Xtrain, ytrain, { intercept: true });
      };

      const scoreFn = (model, Xtest, ytest) => {
        const yPred = model.predict(Xtest);
        return metrics.r2(ytest, yPred);
      };

      const paramGrid = {
        param1: [1, 2, 3],
        param2: [0.1, 0.2],
      };

      const result = GridSearchCV(fitFn, scoreFn, X, y, paramGrid, {
        k: 3,
        verbose: false,
      });

      expect(result.bestParams).toBeDefined();
      expect(result.bestScore).toBeGreaterThan(0);
      expect(result.bestModel).toBeDefined();
      expect(result.results).toHaveLength(6); // 3 * 2 combinations
    });

    it('should find best parameters', () => {
      let callCount = {};

      const fitFn = (Xtrain, ytrain, params) => {
        // Track which params were tried
        const key = JSON.stringify(params);
        callCount[key] = (callCount[key] || 0) + 1;

        return fitLinearModel(Xtrain, ytrain, { intercept: true });
      };

      const scoreFn = (model, Xtest, ytest) => {
        return metrics.r2(ytest, model.predict(Xtest));
      };

      const paramGrid = {
        dummyParam: [1, 2],
      };

      const result = GridSearchCV(fitFn, scoreFn, X, y, paramGrid, {
        k: 2,
        verbose: false,
      });

      // Should try all combinations
      expect(Object.keys(callCount).length).toBe(2);
      expect(result.bestScore).toBeGreaterThan(0.8); // Good R² for linear data
    });

    it('should return results for all combinations', () => {
      const fitFn = (Xtrain, ytrain, params) => {
        return fitLinearModel(Xtrain, ytrain);
      };

      const scoreFn = (model, Xtest, ytest) => {
        return metrics.r2(ytest, model.predict(Xtest));
      };

      const paramGrid = {
        a: [1, 2],
        b: [3, 4],
      };

      const result = GridSearchCV(fitFn, scoreFn, X, y, paramGrid, {
        k: 2,
        verbose: false,
      });

      expect(result.results).toHaveLength(4);
      result.results.forEach((r) => {
        expect(r).toHaveProperty('params');
        expect(r).toHaveProperty('meanScore');
        expect(r).toHaveProperty('stdScore');
        expect(r).toHaveProperty('scores');
      });
    });

    it('should handle errors gracefully', () => {
      const fitFn = (Xtrain, ytrain, params) => {
        if (params.bad === true) {
          throw new Error('Bad parameter');
        }
        return fitLinearModel(Xtrain, ytrain);
      };

      const scoreFn = (model, Xtest, ytest) => {
        return metrics.r2(ytest, model.predict(Xtest));
      };

      const paramGrid = {
        bad: [false, true],
      };

      const result = GridSearchCV(fitFn, scoreFn, X, y, paramGrid, {
        k: 2,
        verbose: false,
      });

      // Should have results for both, but one with error
      expect(result.results).toHaveLength(2);
      const errorResult = result.results.find((r) => r.params.bad === true);
      expect(errorResult.error).toBeDefined();
      expect(errorResult.meanScore).toBe(-Infinity);
    });

    it('should work with declarative table descriptors', () => {
      const data = [
        { feature: 1, target: 1 },
        { feature: 2, target: 2 },
        { feature: 3, target: 3 },
        { feature: 4, target: 4 },
      ];

      const fitFn = (Xtrain, ytrain, params) => fitLinearModel(Xtrain, ytrain, params);
      const scoreFn = (model, Xtest, ytest) => metrics.r2(ytest, model.predict(Xtest));

      const result = GridSearchCV(
        fitFn,
        scoreFn,
        { data, X: ['feature'], y: 'target' },
        null,
        { dummy: [1, 2] },
        { k: 2, verbose: false },
      );

      expect(result.bestModel).toBeDefined();
      expect(result.results.length).toBe(2);
    });

    it('should reuse one shared fold split across all candidates', () => {
      const splitsByCandidate = new Map();
      const XUneven = Array.from({ length: 11 }, (_, i) => [i + 1]);
      const yUneven = XUneven.map((x) => 2 * x[0]);

      const fitFn = (Xtrain, ytrain, params) => {
        const key = String(params.c);
        if (!splitsByCandidate.has(key)) {
          splitsByCandidate.set(key, []);
        }
        // Only record CV fits (full-data refits have length 11)
        if (ytrain.length < yUneven.length) {
          splitsByCandidate.get(key).push({ train: ytrain });
        }
        return fitLinearModel(Xtrain, ytrain);
      };

      const scoreFn = (model, Xtest, ytest) => {
        return metrics.r2(ytest, model.predict(Xtest));
      };

      const result = GridSearchCV(
        fitFn,
        scoreFn,
        XUneven,
        yUneven,
        { c: [1, 2, 3, 4] },
        { k: 4, shuffle: true, seed: 7, verbose: false },
      );

      expect(result.results).toHaveLength(4);
      const baseline = splitsByCandidate.get('1');
      expect(baseline).toHaveLength(4);
      // 11 items across 4 folds => test sizes [3,3,3,2], train sizes [8,8,8,9]
      expect(baseline.map((f) => f.train.length)).toEqual([8, 8, 8, 9]);

      for (const c of ['2', '3', '4']) {
        expect(splitsByCandidate.get(c)).toEqual(baseline);
      }
    });
  });

  describe('RandomSearchCV', () => {
    it('should sample random parameters', () => {
      const fitFn = (Xtrain, ytrain, params) => {
        return fitLinearModel(Xtrain, ytrain);
      };

      const scoreFn = (model, Xtest, ytest) => {
        return metrics.r2(ytest, model.predict(Xtest));
      };

      const paramDistributions = {
        param1: [1, 2, 3, 4, 5],
        param2: [0.1, 0.2, 0.3],
      };

      const result = RandomSearchCV(fitFn, scoreFn, X, y, paramDistributions, {
        nIter: 5,
        k: 2,
        verbose: false,
      });

      expect(result.results).toHaveLength(5);
      expect(result.bestParams).toBeDefined();
      expect(result.bestScore).toBeGreaterThan(0);
    });

    it('should use distribution objects', () => {
      const fitFn = (Xtrain, ytrain, params) => {
        return fitLinearModel(Xtrain, ytrain);
      };

      const scoreFn = (model, Xtest, ytest) => {
        return metrics.r2(ytest, model.predict(Xtest));
      };

      const paramDistributions = {
        param1: distributions.uniform(0, 1),
        param2: distributions.choice([1, 2, 3]),
      };

      const result = RandomSearchCV(fitFn, scoreFn, X, y, paramDistributions, {
        nIter: 3,
        k: 2,
        verbose: false,
      });

      expect(result.results).toHaveLength(3);
      // Check that uniform parameters are between 0 and 1
      result.results.forEach((r) => {
        expect(r.params.param1).toBeGreaterThanOrEqual(0);
        expect(r.params.param1).toBeLessThanOrEqual(1);
        expect([1, 2, 3]).toContain(r.params.param2);
      });
    });

    it('should respect nIter parameter', () => {
      const fitFn = (Xtrain, ytrain, params) => {
        return fitLinearModel(Xtrain, ytrain);
      };

      const scoreFn = (model, Xtest, ytest) => {
        return metrics.r2(ytest, model.predict(Xtest));
      };

      const paramDistributions = {
        param: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
      };

      const result = RandomSearchCV(fitFn, scoreFn, X, y, paramDistributions, {
        nIter: 4,
        k: 2,
        verbose: false,
      });

      expect(result.results).toHaveLength(4);
    });

    it('should accept declarative table descriptors as input', () => {
      const data = [
        { feature: 1, target: 1 },
        { feature: 2, target: 2 },
        { feature: 3, target: 3 },
        { feature: 4, target: 4 },
      ];

      const fitFn = (Xtrain, ytrain, params) => fitLinearModel(Xtrain, ytrain, params);
      const scoreFn = (model, Xtest, ytest) => metrics.r2(ytest, model.predict(Xtest));

      const paramDistributions = {
        dummy: [1, 2, 3],
      };

      const result = RandomSearchCV(
        fitFn,
        scoreFn,
        { data, X: ['feature'], y: 'target' },
        null,
        paramDistributions,
        { nIter: 2, k: 2, verbose: false },
      );

      expect(result.results).toHaveLength(2);
      expect(result.bestModel).toBeDefined();
    });

    it('should reuse one shared fold split across all random candidates', () => {
      const splitsByIter = [];
      let currentIterSplits = null;
      const XUneven = Array.from({ length: 11 }, (_, i) => [i + 1]);
      const yUneven = XUneven.map((x) => 3 * x[0]);

      const fitFn = (Xtrain, ytrain, _params) => {
        if (ytrain.length < yUneven.length) {
          if (!currentIterSplits || currentIterSplits.length === 4) {
            currentIterSplits = [];
            splitsByIter.push(currentIterSplits);
          }
          currentIterSplits.push(ytrain);
        }
        return fitLinearModel(Xtrain, ytrain);
      };

      const scoreFn = (model, Xtest, ytest) => metrics.r2(ytest, model.predict(Xtest));

      const result = RandomSearchCV(
        fitFn,
        scoreFn,
        XUneven,
        yUneven,
        { alpha: distributions.uniform(0, 1) },
        { nIter: 5, k: 4, shuffle: true, seed: 99, verbose: false },
      );

      expect(result.results).toHaveLength(5);
      expect(splitsByIter).toHaveLength(5);
      for (let i = 1; i < splitsByIter.length; i++) {
        expect(splitsByIter[i]).toEqual(splitsByIter[0]);
      }
    });
  });

  describe('distributions', () => {
    it('should create uniform distribution', () => {
      const dist = distributions.uniform(0, 10);
      expect(dist.type).toBe('uniform');
      expect(dist.low).toBe(0);
      expect(dist.high).toBe(10);
    });

    it('should create loguniform distribution', () => {
      const dist = distributions.loguniform(0.001, 1);
      expect(dist.type).toBe('loguniform');
      expect(dist.low).toBe(0.001);
      expect(dist.high).toBe(1);
    });

    it('should create randint distribution', () => {
      const dist = distributions.randint(1, 100);
      expect(dist.type).toBe('randint');
      expect(dist.low).toBe(1);
      expect(dist.high).toBe(100);
    });

    it('should create choice distribution', () => {
      const options = ['adam', 'sgd', 'rmsprop'];
      const dist = distributions.choice(options);
      expect(dist.type).toBe('choice');
      expect(dist.options).toEqual(options);
    });
  });

  describe('Integration', () => {
    it('should work end-to-end with real model', () => {
      // Larger dataset
      const XLarge = Array.from({ length: 50 }, (_, i) => [i + 1]);
      const yLarge = XLarge.map((x) => 2 * x[0] + 1 + (Math.random() - 0.5));

      const fitFn = (Xtrain, ytrain, params) => {
        // params doesn't affect linear model, but we test the flow
        return fitLinearModel(Xtrain, ytrain, { intercept: true });
      };

      const scoreFn = (model, Xtest, ytest) => {
        return metrics.r2(ytest, model.predict(Xtest));
      };

      const paramGrid = {
        dummy1: [1, 2],
        dummy2: [3, 4],
      };

      const result = GridSearchCV(fitFn, scoreFn, XLarge, yLarge, paramGrid, {
        k: 5,
        verbose: false,
      });

      expect(result.bestScore).toBeGreaterThan(0.95); // Should fit very well
      expect(result.bestModel).toBeDefined();
      expect(result.bestModel.coefficients).toBeDefined();
    });
  });
});

// A table's label column: the searches pass fitFn and scoreFn the labels, so
// the best model predicts labels. Against scikit-learn's GridSearchCV over
// KNeighborsClassifier on penguins (tests_compare-to-python/classifiers_reference.py)
describe('tuning searches on a table with a label column', () => {
  const ref = JSON.parse(readFileSync(new URL('./fixtures/classifiers-sklearn.json', import.meta.url), 'utf8'));
  const g = ref.gridSearch;
  const table = { X: ref.features, y: 'species', data: ref.train };
  const testX = ref.test.map((r) => ref.features.map((f) => r[f]));
  const fitFn = (Xtrain, ytrain, params) => {
    expect(typeof ytrain[0]).toBe('string');
    return new KNNClassifier(params).fit(Xtrain, ytrain);
  };
  const scoreFn = (model, Xtest, ytest) => metrics.accuracy(ytest, model.predict(Xtest));

  it('GridSearchCV: sklearn\'s fold scores, best k and predictions (labels)', () => {
    const result = GridSearchCV(fitFn, scoreFn, table, null, g.grid, { k: g.folds, shuffle: false, verbose: false });
    expect(result.results.map((r) => r.meanScore)).toEqual(g.meanScores);
    expect(result.bestParams).toEqual({ k: g.bestK });
    expect(result.bestModel.predict(testX)).toEqual(g.predicted);
  });

  it('RandomSearchCV: the best model predicts labels', () => {
    const result = RandomSearchCV(fitFn, scoreFn, table, null, { k: [g.bestK] },
      { nIter: 2, k: g.folds, shuffle: false, verbose: false, seed: 1 });
    expect(result.bestModel.predict(testX)).toEqual(g.predicted);
  });
});
