import { readFileSync } from 'node:fs';
import { describe, it, expect } from 'vitest';
import {
  DecisionTreeClassifier,
  DecisionTreeRegressor,
  GAMClassifier,
  GradientBoostingClassifier,
  KNNClassifier,
  RandomForestClassifier,
  metrics,
} from '../src/ml/index.js';
import { LDA } from '../src/mva/index.js';
import { GLM } from '../src/stats/index.js';
import { plotConfusionMatrix } from '../src/plot/classification.js';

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

// Classes in sorted order (scikit-learn's classes_, the factor levels of ds's
// formulas), whether the labels come from a table or an array. The penguin
// rows list the species Adelie, Gentoo, Chinstrap: first-appearance order is
// not sorted.
describe('classes_ are sorted, for table and array fits alike', () => {
  const sorted = ['Adelie', 'Chinstrap', 'Gentoo'];
  const toX = (rows) => rows.map((r) => ref.features.map((f) => r[f]));
  const species = (rows) => rows.map((r) => r.species);
  const classifiers = {
    DecisionTreeClassifier: () => new DecisionTreeClassifier({ maxDepth: 4 }),
    RandomForestClassifier: () => new RandomForestClassifier({ nEstimators: 15, seed: 3 }),
    GradientBoostingClassifier: () => new GradientBoostingClassifier({ nEstimators: 20, seed: 3 }),
    KNNClassifier: () => new KNNClassifier({ k: 5 }),
    GAMClassifier: () => new GAMClassifier(),
  };

  it('the training rows list the species out of sorted order', () => {
    expect([...new Set(species(ref.train))]).not.toEqual(sorted);
  });

  it.each(Object.keys(classifiers))('%s: classes_, predictProba keys and predictions', (name) => {
    const fromTable = classifiers[name]().fit({ ...table, data: ref.train });
    const fromArrays = classifiers[name]().fit(toX(ref.train), species(ref.train));
    expect(fromTable.classes_).toEqual(sorted);
    expect(fromArrays.classes_).toEqual(sorted);
    const proba = fromTable.predictProba({ data: ref.test });
    proba.forEach((p) => expect(Object.keys(p)).toEqual(sorted));
    expect(fromArrays.predictProba(toX(ref.test))).toEqual(proba);
    expect(fromArrays.predict(toX(ref.test))).toEqual(fromTable.predict({ data: ref.test }));
  });

  it('a table\'s labels are coded by their index in sorted order', () => {
    const tree = new DecisionTreeClassifier({ maxDepth: 4 }).fit({ ...table, data: ref.train });
    expect(tree.labelEncoder_.classes_).toEqual(sorted);
    expect(tree.labelEncoder_.transform(sorted)).toEqual([0, 1, 2]);
  });

  it('LDA and the GLM\'s classes are sorted too; the multinomial reference is the first, as R', () => {
    const lda = new LDA().fit({ ...table, data: ref.train });
    expect(lda.classes_).toEqual(sorted);
    expect(lda.model.classes).toEqual([0, 1, 2]);
    const glm = new GLM({ family: 'binomial', multiclass: 'multinomial' }).fit({ ...table, data: ref.train });
    expect(glm._classes).toEqual(sorted);
    expect(Object.keys(glm.predict({ data: ref.test }, { type: 'proba' })[0])).toEqual(sorted);
  });

  it('confusion matrices list the classes in the same order (numbers by value)', () => {
    const model = new KNNClassifier({ k: 5 }).fit({ ...table, data: ref.train });
    const predicted = model.predict({ data: ref.test });
    expect(metrics.confusionMatrix(species(ref.test), predicted).labels).toEqual(model.classes_);
    expect(plotConfusionMatrix(species(ref.test), predicted).data.classes).toEqual(model.classes_);
    expect(metrics.confusionMatrix([10, 2, 1], [2, 10, 1]).labels).toEqual([1, 2, 10]);
    const numeric = new DecisionTreeClassifier().fit([[0], [1], [2]], [10, 2, 1]);
    expect(numeric.classes_).toEqual([1, 2, 10]);
  });
});
