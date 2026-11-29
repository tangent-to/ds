import { readFileSync } from 'node:fs';
import { describe, it, expect } from 'vitest';
import {
  DecisionTreeClassifier,
  DecisionTreeRegressor,
  GAMClassifier,
  GradientBoostingClassifier,
  KNNClassifier,
  RandomForestClassifier,
} from '../src/ml/index.js';

// Palmer penguins split into train and test (tests_compare-to-python/classifiers_reference.py)
const ref = JSON.parse(readFileSync(new URL('./fixtures/classifiers-sklearn.json', import.meta.url), 'utf8'));
const table = { X: ref.features, y: 'species' };

describe('DecisionTree estimators', () => {
  it('should classify axis-aligned regions', () => {
    const X = [
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1],
      [3, 3],
      [3, 4],
      [4, 3],
      [4, 4]
    ];
    const y = ['A', 'A', 'A', 'A', 'B', 'B', 'B', 'B'];

    const tree = new DecisionTreeClassifier({ maxDepth: 3 });
    tree.fit(X, y);

    const preds = tree.predict([[0.2, 0.3], [3.5, 3.2]]);
    expect(preds).toEqual(['A', 'B']);
  });

  it('should regress simple function', () => {
    const X = [];
    const y = [];
    for (let i = 0; i <= 10; i++) {
      const x = i / 10;
      X.push([x]);
      y.push(x * x);
    }

    const tree = new DecisionTreeRegressor({ maxDepth: 4, minSamplesSplit: 2 });
    tree.fit(X, y);

    const preds = tree.predict([[0.15], [0.85]]);
    expect(preds[0]).toBeCloseTo(0.15 * 0.15, 1);
    expect(preds[1]).toBeCloseTo(0.85 * 0.85, 0);
  });

  it('predictProba keys each row by class label, every class present, as predict decodes', () => {
    const tree = new DecisionTreeClassifier({ maxDepth: 3 }).fit({ ...table, data: ref.train });
    expect([...tree.classes_].sort()).toEqual(['Adelie', 'Chinstrap', 'Gentoo']);
    const proba = tree.predictProba({ data: ref.test });
    const predicted = tree.predict({ data: ref.test });
    proba.forEach((p, i) => {
      expect(Object.keys(p)).toEqual(tree.classes_);
      expect(Math.abs(Object.values(p).reduce((a, b) => a + b, 0) - 1)).toBeLessThan(1e-12);
      const top = Math.max(...Object.values(p));
      if (Object.values(p).filter((v) => v === top).length === 1) {
        expect(tree.classes_.find((c) => p[c] === top)).toBe(predicted[i]);
      }
    });
    // A pure leaf gives its class 1 and the others 0
    expect(proba.some((p) => Object.values(p).filter((v) => v === 0).length === 2)).toBe(true);
  });
});

// Classifier.score({ X, y, data }) is the base class's, shared by every classifier
describe('Classifier.score({ X, y, data }) with string labels is the accuracy', () => {
  const classifiers = {
    DecisionTreeClassifier: () => new DecisionTreeClassifier({ maxDepth: 4 }),
    RandomForestClassifier: () => new RandomForestClassifier({ nEstimators: 15, seed: 3 }),
    GradientBoostingClassifier: () => new GradientBoostingClassifier({ nEstimators: 20, seed: 3 }),
    KNNClassifier: () => new KNNClassifier({ k: 5 }),
    GAMClassifier: () => new GAMClassifier(),
  };
  it.each(Object.keys(classifiers))('%s', (name) => {
    const model = classifiers[name]().fit({ ...table, data: ref.train });
    // Scored on test rows of two species, so a fresh label encoding of y would also code them differently
    for (const data of [ref.test, ref.test.filter((r) => r.species !== 'Adelie')]) {
      const predicted = model.predict({ data });
      const accuracy = predicted.filter((p, i) => p === data[i].species).length / data.length;
      expect(accuracy).toBeGreaterThan(0.8);
      expect(model.score({ ...table, data })).toBe(accuracy);
    }
  });
});
