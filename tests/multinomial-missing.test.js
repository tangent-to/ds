// Multinomial logistic regression on penguins rows with missing values,
// against R's nnet::multinom (na.omit) and scikit-learn's unpenalized
// multinomial LogisticRegression. Fixtures from
// tests_compare-to-R/multinomial_missing.R and
// tests_compare-to-python/multinomial_missing.py.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { GLM } from '../src/stats/index.js';

const load = (name) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8'));
const r = load('multinomial-missing-r.json');
const py = load('multinomial-missing-sklearn.json');
const n = r.data.island.length;
const rows = Array.from({ length: n }, (_, i) =>
  Object.fromEntries(Object.keys(r.data).map((k) => [k, r.data[k][i]]))
);
const cases = {
  island: ['bill_length_mm', 'body_mass_g'],
  island_depth: ['bill_length_mm', 'bill_depth_mm'],
};
const fit = (X) =>
  new GLM({ family: 'binomial', multiclass: 'multinomial', tol: 1e-12 }).fit({ X, y: 'island', data: rows });
const maxRel = (a, b) => Math.max(...a.flat().map((v, i) => Math.abs(v - b.flat()[i]) / (1 + Math.abs(b.flat()[i]))));

describe('multinomial GLM with missing values', () => {
  for (const [name, X] of Object.entries(cases)) {
    it(`${name}: matches nnet::multinom on the complete rows`, () => {
      const m = fit(X)._model;
      const ref = r.fits[name];
      expect(m.n ?? m.fitted.length).toBe(ref.nobs);
      // multinom's BFGS stops within about 1e-7 of the optimum in the
      // coefficients (the log-likelihood, flat there, agrees to 1e-12)
      expect(maxRel(m.coefficients, ref.coefficients)).toBeLessThan(5e-7);
      expect(Math.abs(m.logLikelihood - ref.logLik)).toBeLessThan(1e-9);
      expect(maxRel(m.fitted, ref.fitted)).toBeLessThan(1e-7);
    });

    it(`${name}: matches scikit-learn on the complete rows`, () => {
      const m = fit(X)._model;
      const ref = py.fits[name];
      expect(maxRel(m.coefficients, ref.coefficients)).toBeLessThan(1e-9);
      expect(Math.abs(m.logLikelihood - ref.logLik)).toBeLessThan(1e-9);
    });
  }

  it('drops a row missing the response instead of making it a class', () => {
    const model = fit(cases.island);
    expect(model._classes).toEqual(['Biscoe', 'Dream', 'Torgersen']);
  });

  it('one-vs-rest also leaves out rows missing the response', () => {
    const X = cases.island;
    const ovr = new GLM({ family: 'binomial', multiclass: 'ovr' }).fit({ X, y: 'island', data: rows });
    const complete = rows.filter((row) => row.island !== null);
    const ref = new GLM({ family: 'binomial', multiclass: 'ovr' }).fit({ X, y: 'island', data: complete });
    expect(ovr._classes).toEqual(['Biscoe', 'Dream', 'Torgersen']);
    for (const cls of ovr._classes) {
      expect(ovr._models[cls]._model.coefficients).toEqual(ref._models[cls]._model.coefficients);
    }
  });
});
