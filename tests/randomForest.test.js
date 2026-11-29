import { readFileSync } from 'node:fs';
import { describe, it, expect } from 'vitest';
import { RandomForestClassifier, RandomForestRegressor } from '../src/ml/index.js';

// Palmer penguins split into train and test (tests_compare-to-python/classifiers_reference.py)
const penguins = JSON.parse(readFileSync(new URL('./fixtures/classifiers-sklearn.json', import.meta.url), 'utf8'));
const table = { X: penguins.features, y: 'species' };
const SPECIES = ['Adelie', 'Chinstrap', 'Gentoo'];

describe('RandomForest estimators', () => {
  it('should classify blobs', () => {
    const X = [];
    const y = [];
    const random = () => Math.random();

    const addPoints = (centerX, centerY, label) => {
      for (let i = 0; i < 30; i++) {
        const x = centerX + (random() - 0.5);
        const yVal = centerY + (random() - 0.5);
        X.push([x, yVal]);
        y.push(label);
      }
    };

    addPoints(0, 0, 'A');
    addPoints(5, 5, 'B');

    const forest = new RandomForestClassifier({ nEstimators: 10, maxDepth: 5, seed: 42 });
    forest.fit(X, y);

    const preds = forest.predict([[0.1, -0.2], [5.2, 5.1]]);
    expect(preds).toEqual(['A', 'B']);
  });

  it('should regress smooth function', () => {
    const X = [];
    const y = [];
    for (let i = 0; i < 50; i++) {
      const x = -2 + (4 * i) / 49;
      X.push([x]);
      y.push(Math.sin(x));
    }

    const forest = new RandomForestRegressor({ nEstimators: 20, maxDepth: 6, seed: 7 });
    forest.fit(X, y);

    const preds = forest.predict([[0], [Math.PI / 2]]);
    expect(preds[0]).toBeCloseTo(0, 0);
    expect(preds[1]).toBeGreaterThan(0.7);
  });

  describe('Feature Importance', () => {
    it('should compute feature importances for classification', () => {
      const X = [];
      const y = [];

      // Create data where feature 0 is highly predictive
      for (let i = 0; i < 50; i++) {
        X.push([i < 25 ? 0 : 1, Math.random()]);
        y.push(i < 25 ? 'A' : 'B');
      }

      const forest = new RandomForestClassifier({ nEstimators: 10, seed: 42 });
      forest.fit(X, y);

      const importances = forest.featureImportances;
      expect(importances).toBeDefined();
      expect(importances.length).toBe(2);
      expect(importances[0]).toBeGreaterThan(0);
      expect(importances[1]).toBeGreaterThanOrEqual(0);
      // Sum should be 1 (normalized)
      const sum = importances.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1, 5);
    });

    it('should compute feature importances for regression', () => {
      const X = [];
      const y = [];

      // Create data where feature 0 is highly predictive
      for (let i = 0; i < 50; i++) {
        const x0 = i / 10;
        const x1 = Math.random();
        X.push([x0, x1]);
        y.push(x0 * 2);  // y depends on x0
      }

      const forest = new RandomForestRegressor({ nEstimators: 10, seed: 42 });
      forest.fit(X, y);

      const importances = forest.featureImportances;
      expect(importances).toBeDefined();
      expect(importances.length).toBe(2);
      expect(importances[0]).toBeGreaterThan(0);
    });
  });

  describe('Out-of-Bag Score', () => {
    it('should compute OOB score for classification', () => {
      const X = [];
      const y = [];

      for (let i = 0; i < 100; i++) {
        const x = i / 100;
        X.push([x, Math.random()]);
        y.push(i < 50 ? 'A' : 'B');
      }

      const forest = new RandomForestClassifier({
        nEstimators: 20,
        oobScore: true,
        seed: 42
      });
      forest.fit(X, y);

      const oobScore = forest.oobScore;
      expect(oobScore).toBeDefined();
      expect(oobScore).toBeGreaterThan(0.5);  // Should be better than random
      expect(oobScore).toBeLessThanOrEqual(1.0);
    });

    it('should compute OOB score for regression', () => {
      const X = [];
      const y = [];

      for (let i = 0; i < 100; i++) {
        const x = i / 100;
        X.push([x]);
        y.push(x * 2 + Math.random() * 0.1);
      }

      const forest = new RandomForestRegressor({
        nEstimators: 20,
        oobScore: true,
        seed: 42
      });
      forest.fit(X, y);

      const oobScore = forest.oobScore;
      expect(oobScore).toBeDefined();
      expect(oobScore).toBeGreaterThan(0.5);  // R^2 should be positive
    });

    it('scores OOB as scikit-learn: the argmax of the averaged leaf shares, R² over the rows with OOB trees', () => {
      const X = Array.from({ length: 120 }, (_, i) => [Math.sin(i), Math.cos(3 * i), (i * 37) % 11]);
      const labels = ['Adelie', 'Chinstrap', 'Gentoo'];
      const y = X.map(([a, b], i) => labels[((a + b > 0.3 ? 2 : a > 0 ? 1 : 0) + (i % 9 === 0 ? 1 : 0)) % 3]);
      const clf = new RandomForestClassifier({ nEstimators: 15, maxDepth: 3, oobScore: true, seed: 7 }).fit(X, y);
      const decision = clf.forest._oobDecisionFunction;
      let n = 0;
      let correct = 0;
      decision.forEach((row, i) => {
        if (!row) return;
        expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
        n++;
        const best = row.indexOf(Math.max(...row));
        if (clf.classes_[best] === y[i]) correct++;
      });
      expect(n).toBeGreaterThan(100);
      expect(clf.oobScore).toBe(correct / n);

      const yr = X.map(([a, b, c]) => a - 2 * b + c / 10);
      const reg = new RandomForestRegressor({ nEstimators: 15, maxDepth: 4, oobScore: true, seed: 7 }).fit(X, yr);
      const pred = reg.forest._oobDecisionFunction;
      const rows = pred.map((p, i) => (p === null ? -1 : i)).filter((i) => i >= 0);
      const mean = rows.reduce((t, i) => t + yr[i], 0) / rows.length;
      const ss = rows.reduce((t, i) => t + (yr[i] - mean) ** 2, 0);
      const sse = rows.reduce((t, i) => t + (yr[i] - pred[i]) ** 2, 0);
      expect(reg.oobScore).toBeCloseTo(1 - sse / ss, 12);
    });

    it('should throw error when accessing OOB score without oobScore=true', () => {
      const X = [[1, 2], [3, 4]];
      const y = ['A', 'B'];

      const forest = new RandomForestClassifier({ nEstimators: 5 });
      forest.fit(X, y);

      expect(() => forest.oobScore).toThrow();
    });
  });

  describe('Hyperparameters', () => {
    it('should support class_weight="balanced"', () => {
      const X = [];
      const y = [];

      // Imbalanced dataset: 80 A, 20 B
      for (let i = 0; i < 80; i++) {
        X.push([Math.random(), Math.random()]);
        y.push('A');
      }
      for (let i = 0; i < 20; i++) {
        X.push([Math.random() + 5, Math.random() + 5]);
        y.push('B');
      }

      const forest = new RandomForestClassifier({
        nEstimators: 10,
        classWeight: 'balanced',
        seed: 42
      });
      forest.fit(X, y);

      expect(forest.fitted).toBe(true);
      // With balanced weights, the model should be able to predict both classes
      const preds = forest.predict([[5.5, 5.5]]);
      expect(preds[0]).toBe('B');
    });

    it('should support sample_weight', () => {
      const X = [[1], [2], [3], [4]];
      const y = [1, 2, 3, 100];  // Last point is outlier

      // Give very low weight to the outlier
      const sampleWeight = [1, 1, 1, 0.01];

      const forest = new RandomForestRegressor({ nEstimators: 10, seed: 42 });
      forest.fit(X, y, sampleWeight);

      const preds = forest.predict([[5]]);
      // Should predict closer to the trend 1,2,3 rather than being influenced by 100
      expect(preds[0]).toBeLessThan(20);
    });

    it('should support max_samples', () => {
      const X = [];
      const y = [];

      for (let i = 0; i < 100; i++) {
        X.push([i]);
        y.push(i % 2 === 0 ? 'A' : 'B');
      }

      const forest = new RandomForestClassifier({
        nEstimators: 5,
        maxSamples: 50,  // Use only 50 samples per tree
        seed: 42
      });
      forest.fit(X, y);

      expect(forest.fitted).toBe(true);
      const preds = forest.predict([[0], [1]]);
      expect(preds.length).toBe(2);
    });

    it('should support warm_start', () => {
      const X = [[1], [2], [3], [4]];
      const y = ['A', 'A', 'B', 'B'];

      const forest = new RandomForestClassifier({
        nEstimators: 5,
        warmStart: true,
        seed: 42
      });

      forest.fit(X, y);
      expect(forest.forest.trees.length).toBe(5);

      // Fit again with more estimators
      forest.forest.nEstimators = 10;
      forest.fit(X, y);
      expect(forest.forest.trees.length).toBe(10);  // Should have added 5 more
    });

    it('should support min_impurity_decrease', () => {
      const X = [];
      const y = [];

      for (let i = 0; i < 50; i++) {
        X.push([i]);
        y.push(i % 2 === 0 ? 'A' : 'B');
      }

      const forest = new RandomForestClassifier({
        nEstimators: 5,
        minImpurityDecrease: 0.1,  // Require significant impurity decrease
        seed: 42
      });
      forest.fit(X, y);

      expect(forest.fitted).toBe(true);
    });
  });

  describe('Methods', () => {
    it('should support apply() method', () => {
      const X = [[1, 2], [3, 4], [5, 6]];
      const y = ['A', 'A', 'B'];

      const forest = new RandomForestClassifier({ nEstimators: 3, seed: 42 });
      forest.fit(X, y);

      const leafIndices = forest.apply([[1, 2], [5, 6]]);
      expect(leafIndices.length).toBe(2);  // 2 samples
      expect(leafIndices[0].length).toBe(3);  // 3 trees
      expect(leafIndices[1].length).toBe(3);
      // Leaf indices should be numbers
      expect(typeof leafIndices[0][0]).toBe('number');
    });

    it('should support decision_path() method', () => {
      const X = [[1, 2], [3, 4]];
      const y = ['A', 'B'];

      const forest = new RandomForestClassifier({ nEstimators: 2, seed: 42 });
      forest.fit(X, y);

      const paths = forest.decisionPath([[1, 2]]);
      expect(paths.length).toBe(1);  // 1 sample
      expect(paths[0].length).toBe(2);  // 2 trees
      expect(Array.isArray(paths[0][0])).toBe(true);  // Each tree has a path
    });
  });

  // sklearn's numbers come from other random draws; these are the properties that define predict_proba
  describe('predictProba with string labels (penguin species)', () => {
    it('gives each row the mean of its leaves\' class shares, keyed by classes_, summing to 1', () => {
      const forest = new RandomForestClassifier({ nEstimators: 25, seed: 11 }).fit({ ...table, data: penguins.train });
      const proba = forest.predictProba({ data: penguins.test });
      const predicted = forest.predict({ data: penguins.test });
      expect([...forest.classes_].sort()).toEqual(SPECIES);
      expect(proba).toHaveLength(penguins.test.length);
      let compared = 0;
      proba.forEach((p, i) => {
        expect(Object.keys(p)).toEqual(forest.classes_);
        Object.values(p).forEach((v) => {
          expect(v).toBeGreaterThanOrEqual(0);
          expect(v).toBeLessThanOrEqual(1);
        });
        expect(Math.abs(Object.values(p).reduce((a, b) => a + b, 0) - 1)).toBeLessThan(1e-12);
        // predict is the argmax (the first in classes_ on a tie), as sklearn's
        const top = Math.max(...Object.values(p));
        expect(forest.classes_.find((c) => p[c] === top), `row ${i}`).toBe(predicted[i]);
        compared++;
      });
      expect(compared).toBe(penguins.test.length);
      // The species are told apart: each row puts most of its mass on one
      expect(proba.filter((p) => Math.max(...Object.values(p)) > 0.5).length).toBeGreaterThan(penguins.test.length * 0.9);
    });

    it('predict is the argmax of predictProba, as sklearn\'s, also where the trees\' majority vote differs', () => {
      // Shallow trees: impure leaves, so the vote and the mean of the leaf shares disagree on some rows
      const forest = new RandomForestClassifier({ nEstimators: 15, maxDepth: 2, seed: 4 })
        .fit({ ...table, data: penguins.train });
      const proba = forest.predictProba({ data: penguins.test });
      const predicted = forest.predict({ data: penguins.test });
      const argmax = proba.map((p) => forest.classes_.reduce((best, c) => (p[c] > p[best] ? c : best)));
      expect(predicted).toEqual(argmax);
      const majority = penguins.test.map((row) => {
        const votes = forest.forest.trees.map((tree) => tree.predict({ data: [row] })[0]);
        const counts = [0, 1, 2].map((k) => votes.filter((v) => v === k).length);
        return forest.classes_[counts.indexOf(Math.max(...counts))];
      });
      expect(majority.filter((m, i) => m !== predicted[i]).length).toBeGreaterThan(0);
      // On arrays as on a table
      const toX = (rows) => rows.map((r) => penguins.features.map((f) => r[f]));
      const arrays = new RandomForestClassifier({ nEstimators: 15, maxDepth: 2, seed: 4 })
        .fit(toX(penguins.train), penguins.train.map((r) => r.species));
      expect(arrays.predict(toX(penguins.test))).toEqual(predicted);
    });

    it('with one tree, is that tree\'s leaf distribution', () => {
      const forest = new RandomForestClassifier({ nEstimators: 1, maxDepth: 3, seed: 5 })
        .fit({ ...table, data: penguins.train });
      const proba = forest.predictProba({ data: penguins.test });
      const paths = forest.decisionPath({ data: penguins.test });
      proba.forEach((p, i) => {
        const leaf = paths[i][0].at(-1);
        expect(leaf.type).toBe('leaf');
        // The tree is fit on the species' codes, their indices in classes_
        expect(p).toEqual(Object.fromEntries(forest.classes_.map((c, k) => [c, leaf.distribution[k] ?? 0])));
      });
      // Impure leaves at depth 3 give fractional shares
      expect(proba.some((p) => Object.values(p).some((v) => v > 0 && v < 1))).toBe(true);
    });

    it('with numeric labels, keys by the labels', () => {
      const data = penguins.train.map((r) => ({ ...r, code: SPECIES.indexOf(r.species) + 1 }));
      const forest = new RandomForestClassifier({ nEstimators: 10, seed: 2 }).fit({ X: penguins.features, y: 'code', data });
      expect(forest.classes_).toEqual([1, 2, 3]);
      forest.predictProba({ data: penguins.test }).forEach((p) => {
        expect(Object.keys(p)).toEqual(['1', '2', '3']);
        expect(Math.abs(p[1] + p[2] + p[3] - 1)).toBeLessThan(1e-12);
      });
    });
  });

  it('classWeight is keyed by class label, string labels included', () => {
    // Weight only Gentoo: the bootstrap samples are all Gentoo, and so are the predictions
    const classWeight = { Adelie: 1e-9, Chinstrap: 1e-9, Gentoo: 1 };
    const forest = new RandomForestClassifier({ nEstimators: 5, seed: 1, classWeight })
      .fit({ ...table, data: penguins.train });
    expect(new Set(forest.predict({ data: penguins.test }))).toEqual(new Set(['Gentoo']));
    expect(forest.predictProba({ data: penguins.test }).every((p) => p.Gentoo === 1)).toBe(true);
    // As with labels given as arrays
    const arrays = new RandomForestClassifier({ nEstimators: 5, seed: 1, classWeight })
      .fit(penguins.train.map((r) => penguins.features.map((f) => r[f])), penguins.train.map((r) => r.species));
    expect(new Set(arrays.predict(penguins.test.map((r) => penguins.features.map((f) => r[f]))))).toEqual(new Set(['Gentoo']));
  });
});
