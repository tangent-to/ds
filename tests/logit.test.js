import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, it, expect } from 'vitest';
import { GLM } from '../src/stats/index.js';
import { approxEqual } from '../src/core/math.js';

describe('logistic regression with GLM', () => {
  describe('fit', () => {
    it('should fit logistic regression model', () => {
      // Simple separable data
      const X = [
        [1],
        [2],
        [3],
        [4],
        [5],
        [6]
      ];
      const y = [0, 0, 0, 1, 1, 1];

      const clf = new GLM({ family: 'binomial', link: 'logit', intercept: true, maxIter: 100 });
      clf.fit(X, y);
      const model = clf._model;

      expect(model.coefficients.length).toBe(2);
      expect(model.fitted.length).toBe(6);
      expect(model.iterations).toBeGreaterThan(0);
      expect(model.logLikelihood).toBeLessThan(0);
    });

    it('should produce probabilities between 0 and 1', () => {
      const X = [[1], [2], [3], [4]];
      const y = [0, 0, 1, 1];
      const clf = new GLM({ family: 'binomial', intercept: true });
      clf.fit(X, y);

      for (const p of clf._model.fitted) {
        expect(p).toBeGreaterThanOrEqual(0);
        expect(p).toBeLessThanOrEqual(1);
      }
    });

    it('should handle extreme values gracefully', () => {
      const X = [[1], [2]];
      const y = [0, 1];

      const clf = new GLM({ family: 'binomial' });
      clf.fit(X, y);

      expect(clf.fitted).toBe(true);
    });
  });

  describe('predict', () => {
    it('should predict probabilities for new data', () => {
      const X = [[1], [2], [3], [4]];
      const y = [0, 0, 1, 1];
      const clf = new GLM({ family: 'binomial', intercept: true });
      clf.fit(X, y);

      const Xnew = [[2.5], [3.5]];
      const predictions = clf.predict(Xnew);

      expect(predictions.length).toBe(2);
      expect(predictions[0]).toBeGreaterThan(0);
      expect(predictions[0]).toBeLessThan(1);
    });
  });

  describe('classify', () => {
    it('should classify based on threshold', () => {
      const X = [[1], [2], [3], [4]];
      const y = [0, 0, 1, 1];
      const clf = new GLM({ family: 'binomial' });
      clf.fit(X, y);

      const predictions = clf.predict(X);
      const classes = predictions.map(p => p >= 0.5 ? 1 : 0);

      // Should classify correctly (at least some)
      expect(classes.length).toBe(4);
    });

    it('should use custom threshold', () => {
      const X = [[1], [2], [3], [4]];
      const y = [0, 0, 1, 1];
      const clf = new GLM({ family: 'binomial' });
      clf.fit(X, y);

      const predictions = clf.predict(X);
      const classes = predictions.map(p => p >= 0.7 ? 1 : 0);

      expect(classes.length).toBe(4);
    });
  });
});

// A response of labels (text, logical), given as an array, a table column or
// in a formula, against R: glm(binomial) codes text as a factor (levels
// sorted, the first failure), logical as FALSE 0 / TRUE 1
// (tests_compare-to-R/glm_labels.R); nnet::multinom and glm(binomial) on each
// class's indicator for three classes (multinomial_missing.R, glm_ovr.R)
describe('GLM with a response of labels, fit on arrays as on a table or formula', () => {
  const load = (name) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8'));
  const columns = (data) => Array.from({ length: Object.values(data)[0].length }, (_, i) =>
    Object.fromEntries(Object.keys(data).map((k) => [k, data[k][i]])));
  const rel = (a, b) => Math.abs(a - b) / (1 + Math.abs(b));
  const labels = load('glm-labels-r.json');
  const rows = columns(labels.data);
  const X = ['bill_length_mm', 'bill_depth_mm'];
  const matrix = rows.map((r) => X.map((c) => r[c]));
  const binomial = () => new GLM({ family: 'binomial', tol: 1e-12 });

  it('the rows list Gentoo before Chinstrap, so first-appearance coding would flip the response', () => {
    expect(rows[0].species).toBe('Gentoo');
    expect(labels.fits.text.levels).toEqual(['Chinstrap', 'Gentoo']);
  });

  it.each([
    ['text array', () => binomial().fit(matrix, rows.map((r) => r.species))],
    ['logical array', () => binomial().fit(matrix, rows.map((r) => r.gentoo))],
    ['text column', () => binomial().fit({ X, y: 'species', data: rows })],
    ['formula', () => binomial().fit('species ~ bill_length_mm + bill_depth_mm', rows)],
  ])('%s: R\'s coefficients and fitted probabilities (of Gentoo)', (_name, fit) => {
    const model = fit();
    const ref = labels.fits.text;
    model.coefficients.forEach((c, i) => expect(rel(c, ref.coefficients[i]), `coef ${i}`).toBeLessThan(1e-8));
    const fitted = model.predict(model._formula ? { data: rows } : matrix);
    fitted.forEach((p, i) => expect(Math.abs(p - ref.fitted[i]), `row ${i}`).toBeLessThan(1e-10));
    expect(Math.abs(model._model.deviance - ref.deviance)).toBeLessThan(1e-8);
  });

  it('a gaussian fit on text labels is refused; booleans are 0 and 1', () => {
    expect(() => new GLM().fit(matrix, rows.map((r) => r.species))).toThrow(/binomial/);
    const gaussian = new GLM().fit(matrix, rows.map((r) => r.gentoo));
    expect(gaussian.coefficients).toEqual(new GLM().fit(matrix, rows.map((r) => (r.gentoo ? 1 : 0))).coefficients);
  });

  it.skipIf(process.env.TANGENT_REGRESSION_REFERENCES !== '1')('the R script still reproduces the fixture', () => {
    const dir = mkdtempSync(join(tmpdir(), 'glm-labels-'));
    try {
      const out = join(dir, 'glm-labels-r.json');
      const script = fileURLToPath(new URL('../tests_compare-to-R/glm_labels.R', import.meta.url));
      execFileSync('Rscript', [script, out], { encoding: 'utf8', timeout: 120_000 });
      const { generator: _g1, ...fresh } = JSON.parse(readFileSync(out, 'utf8'));
      const { generator: _g2, ...committed } = labels;
      expect(fresh).toEqual(committed);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('missing labels are an error, not a class', () => {
    expect(() => binomial().fit(matrix, rows.map((r, i) => (i === 3 ? null : r.species)))).toThrow(/missing/);
  });

  describe('three classes', () => {
    const multinom = load('multinomial-missing-r.json');
    const ovrRef = load('glm-ovr-r.json').fits.island;
    const all = columns(multinom.data);
    const complete = all.filter((r) => r.island !== null && r.bill_length_mm !== null && r.body_mass_g !== null);
    const islandX = ['bill_length_mm', 'body_mass_g'];
    const islandMatrix = complete.map((r) => islandX.map((c) => r[c]));
    const islands = complete.map((r) => r.island);

    it('multinomial: nnet::multinom\'s coefficients, the first class (sorted) the reference', () => {
      const ref = multinom.fits.island;
      const arrays = new GLM({ family: 'binomial', multiclass: 'multinomial', tol: 1e-12 }).fit(islandMatrix, islands);
      const table = new GLM({ family: 'binomial', multiclass: 'multinomial', tol: 1e-12 })
        .fit({ X: islandX, y: 'island', data: complete });
      expect(arrays._classes).toEqual(ref.classes);
      expect(arrays._model.coefficients).toEqual(table._model.coefficients);
      arrays._model.coefficients.flat().forEach((c, i) =>
        expect(rel(c, ref.coefficients.flat()[i]), `coef ${i}`).toBeLessThan(5e-7));
      expect(arrays.predict(islandMatrix)).toEqual(table.predict({ data: complete }));
      expect(arrays.predict(islandMatrix, { type: 'proba' })).toEqual(table.predict({ data: complete }, { type: 'proba' }));
    });

    it('one-vs-rest: glm(binomial) on each class\'s indicator', () => {
      const arrays = new GLM({ family: 'binomial', multiclass: 'ovr', tol: 1e-12 }).fit(islandMatrix, islands);
      expect(arrays._classes).toEqual(ovrRef.classes);
      for (const cls of ovrRef.classes) {
        arrays._models[cls].coefficients.forEach((c, i) =>
          expect(rel(c, ovrRef.models[cls].coefficients[i]), `${cls} coef ${i}`).toBeLessThan(1e-9));
      }
      const table = new GLM({ family: 'binomial', multiclass: 'ovr', tol: 1e-12 })
        .fit({ X: islandX, y: 'island', data: complete });
      expect(arrays.predict(islandMatrix)).toEqual(table.predict({ data: complete }));
    });
  });
});

describe('GLM multiclass table fits order numeric classes by value', () => {
  // R's factor() of numbers: levels 2, 3, 10, so 2 is the multinomial reference
  const rows = Array.from({ length: 60 }, (_, i) => ({ x: Math.sin(i), z: Math.cos(2 * i), y: [2, 3, 10][(i * 7) % 3] }));
  for (const multiclass of ['multinomial', 'ovr']) {
    it(multiclass, () => {
      const glm = new GLM({ family: 'binomial', multiclass }).fit({ X: ['x', 'z'], y: 'y', data: rows });
      expect(glm._classes).toEqual([2, 3, 10]);
    });
  }
});
