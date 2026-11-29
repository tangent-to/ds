import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, it, expect } from 'vitest';
import { KNNClassifier, KNNRegressor } from '../src/ml/index.js';

// Palmer penguins, scikit-learn's KNeighborsClassifier and accuracy_score
// (tests_compare-to-python/classifiers_reference.py)
const FIXTURE = fileURLToPath(new URL('./fixtures/classifiers-sklearn.json', import.meta.url));
const SCRIPT = fileURLToPath(new URL('../tests_compare-to-python/classifiers_reference.py', import.meta.url));
const ref = JSON.parse(readFileSync(FIXTURE, 'utf8'));

describe('KNN estimators', () => {
  describe('KNNClassifier', () => {
    it('should classify simple dataset', () => {
      const X = [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
        [5, 5],
        [5, 6],
        [6, 5],
        [6, 6]
      ];
      const y = ['A', 'A', 'A', 'A', 'B', 'B', 'B', 'B'];

      const clf = new KNNClassifier({ k: 3 });
      clf.fit(X, y);

      const preds = clf.predict([[0.2, 0.3], [5.5, 5.2]]);
      expect(preds).toEqual(['A', 'B']);

      const proba = clf.predictProba([[0.2, 0.3]])[0];
      expect(proba.A).toBeGreaterThan(proba.B);
    });
  });

  describe('KNNClassifier against scikit-learn on penguins (string species)', () => {
    const table = { X: ref.features, y: 'species' };

    it.each(ref.knn.map((c) => [JSON.stringify(c.options), c]))('%s', (_name, c) => {
      const model = new KNNClassifier(c.options).fit({ ...table, data: ref.train });
      const rows = c.rows.map((i) => ref.test[i]);

      expect(model.predict({ data: rows })).toEqual(c.predicted);
      const proba = model.predictProba({ data: rows });
      proba.forEach((p, i) => {
        expect(Object.keys(p).sort()).toEqual(c.classes);
        c.classes.forEach((cls, j) => {
          expect(Math.abs(p[cls] - c.proba[i][j]), `row ${i} ${cls}`).toBeLessThanOrEqual(1e-15);
        });
      });
      // score({ X, y, data }) is sklearn's accuracy_score of the predictions
      expect(model.score({ ...table, data: rows })).toBe(c.accuracy);
      expect(model.score(rows.map((r) => r.species), c.predicted)).toBe(c.accuracy);
    });

    it('is fitted after fit, so score() and isFitted() work', () => {
      const model = new KNNClassifier({ k: 5 });
      expect(model.isFitted()).toBe(false);
      model.fit({ ...table, data: ref.train });
      expect(model.isFitted()).toBe(true);
      // Scored on rows of two of the three species: the labels, not their codes, are compared
      const twoSpecies = ref.test.filter((r) => r.species !== 'Adelie');
      const predicted = model.predict({ data: twoSpecies });
      const correct = predicted.filter((p, i) => p === twoSpecies[i].species).length;
      expect(correct).toBeGreaterThan(twoSpecies.length / 2);
      expect(model.score({ ...table, data: twoSpecies })).toBe(correct / twoSpecies.length);
    });

    it.skipIf(process.env.TANGENT_REGRESSION_REFERENCES !== '1')(
      'the Python script still reproduces the committed fixture',
      () => {
        const dir = mkdtempSync(join(tmpdir(), 'classifiers-ref-'));
        try {
          const out = join(dir, 'classifiers-sklearn.json');
          execFileSync('python3', [SCRIPT, out], { encoding: 'utf8', timeout: 60_000 });
          const { meta: _m1, ...fresh } = JSON.parse(readFileSync(out, 'utf8'));
          const { meta: _m2, ...committed } = ref;
          expect(fresh).toEqual(committed);
        } finally {
          rmSync(dir, { recursive: true, force: true });
        }
      },
    );
  });

  describe('KNNRegressor', () => {
    it('is fitted after fit, so score() gives R²', () => {
      const reg = new KNNRegressor({ k: 2 });
      expect(reg.isFitted()).toBe(false);
      reg.fit([[0], [1], [2], [3]], [0, 2, 4, 6]);
      expect(reg.isFitted()).toBe(true);
      // Neighbours of 0..3 with k = 2 (ties to the lower index): predictions 1, 1, 3, 5
      const predicted = reg.predict([[0], [1], [2], [3]]);
      expect(predicted).toEqual([1, 1, 3, 5]);
      expect(reg.score([0, 2, 4, 6], predicted)).toBeCloseTo(1 - 4 / 20, 14);
    });

    it('should predict average of neighbors', () => {
      const X = [[0], [1], [2], [3]];
      const y = [0, 2, 4, 6];

      const reg = new KNNRegressor({ k: 2 });
      reg.fit(X, y);

      const preds = reg.predict([[1.5], [2.5]]);
      expect(preds[0]).toBeCloseTo(3, 5);
      expect(preds[1]).toBeCloseTo(5, 5);
    });
  });
});
