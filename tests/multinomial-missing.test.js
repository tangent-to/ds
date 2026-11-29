// Multinomial logistic regression on penguins rows with missing values,
// against R's nnet::multinom (na.omit) and scikit-learn's unpenalized
// multinomial LogisticRegression; one-vs-rest against R's glm(binomial) and
// statsmodels' Logit on each class's indicator. Fixtures from
// tests_compare-to-R/multinomial_missing.R and glm_ovr.R, and
// tests_compare-to-python/multinomial_missing.py and glm_ovr.py.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { GLM } from '../src/stats/index.js';

const load = (name) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8'));
const r = load('multinomial-missing-r.json');
const py = load('multinomial-missing-sklearn.json');
const rOvr = load('glm-ovr-r.json');
const pyOvr = load('glm-ovr-statsmodels.json');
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

  it('predicts a null class and NaN probabilities for a row missing a predictor, as predict() documents', () => {
    const missing = rows.findIndex((row) => row.bill_length_mm === null);
    for (const model of [fit(cases.island), new GLM({ family: 'binomial', multiclass: 'multinomial' })
      .fit({ formula: r.fits.island.formula, data: rows })]) {
      const classes = model.predict({ data: rows });
      expect(classes).toHaveLength(rows.length);
      expect(classes[missing]).toBeNull();
      const probs = model.predict({ data: rows }, { type: 'proba' });
      expect(probs).toHaveLength(rows.length);
      expect(Object.values(probs[missing]).every(Number.isNaN)).toBe(true);
      expect(model.predict({ data: rows, naOmit: true })).toHaveLength(rows.length - 2);
    }
  });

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

describe('one-vs-rest GLM matches glm(binomial) on each class indicator', () => {
  const ref = rOvr.fits.island;
  const X = ['bill_length_mm', 'body_mass_g'];
  const ovr = (spec) => new GLM({ family: 'binomial', multiclass: 'ovr', tol: 1e-12 }).fit(spec);
  const byFormula = ovr({ formula: ref.formula, data: rows });
  const byColumns = ovr({ X, y: 'island', data: rows });
  const rel = (a, b) => Math.abs(a - b) / (1 + Math.abs(b));

  for (const [name, model] of Object.entries({ formula: byFormula, 'column names': byColumns })) {
    it(`${name}: one binary model per class, as R and statsmodels`, () => {
      expect(model._classes).toEqual(ref.classes);
      for (const cls of ref.classes) {
        const sub = model._models[cls];
        const [r, s] = [ref.models[cls], pyOvr.fits.island.models[cls]];
        expect(sub._model.n).toBe(ref.nobs);
        sub.coefficients.forEach((c, i) => expect(rel(c, r.coefficients[i]), `${cls} coef ${i}`).toBeLessThan(1e-9));
        sub.coefficients.forEach((c, i) => expect(rel(c, s.coefficients[i]), `${cls} coef ${i}`).toBeLessThan(1e-9));
        sub._model.standardErrors.forEach((se, i) => expect(rel(se, r.se[i]), `${cls} se ${i}`).toBeLessThan(1e-9));
        sub.pvalues().forEach((p, i) => expect(Math.abs(p - r.p[i]) / r.p[i], `${cls} p ${i}`).toBeLessThan(1e-8));
        expect(Math.abs(sub.logLik - r.logLik), `${cls} logLik`).toBeLessThan(1e-9);
        expect(Math.abs(sub.logLik - s.logLik), `${cls} logLik`).toBeLessThan(1e-9);
        expect(rel(sub.aic, r.aic)).toBeLessThan(1e-12);
        expect(rel(sub.bic, r.bic)).toBeLessThan(1e-12);
      }
    });
  }

  it('a formula fit predicts, gives probabilities and summarizes as a column-name fit', () => {
    expect(byFormula._isMulticlass).toBe(true);
    expect(byFormula.predict({ data: rows })).toEqual(byColumns.predict({ data: rows }));
    const [pf, pc] = [byFormula, byColumns].map((m) => m.predict({ data: rows }, { type: 'proba' }));
    expect(pf).toHaveLength(rows.length);
    pf.forEach((p, i) => {
      expect(Object.keys(p)).toEqual(ref.classes);
      for (const cls of ref.classes) {
        if (Number.isNaN(pc[i][cls])) expect(p[cls]).toBeNaN();
        else expect(p[cls]).toBeCloseTo(pc[i][cls], 12);
      }
    });
    // The raw (unnormalized) probabilities are R's fitted values
    const raw = byFormula._models.Dream.predict({ data: rows });
    ref.rows.forEach((row, j) => expect(raw[row]).toBeCloseTo(ref.models.Dream.fitted[j], 9));
    const summary = byFormula.summary();
    expect(summary).toContain('Multiclass GLM (One-vs-Rest)');
    for (const cls of ref.classes) expect(summary).toContain(`Model for class: ${cls} (vs rest)`);
    expect(summary).toContain('bill_length_mm');
    expect(GLM.fromJSON(JSON.parse(JSON.stringify(byFormula))).predict({ data: rows })).toEqual(byFormula.predict({ data: rows }));
  });

  it('predicts NaN probabilities and a null class for a row missing a predictor', () => {
    const missing = rows.findIndex((row) => row.bill_length_mm === null);
    for (const model of [byFormula, byColumns]) {
      expect(model.predict({ data: rows })[missing]).toBeNull();
      const p = model.predict({ data: rows }, { type: 'proba' })[missing];
      for (const cls of ref.classes) expect(p[cls]).toBeNaN();
    }
  });

  it('multinomial formula fits keep working', () => {
    const model = new GLM({ family: 'binomial', multiclass: 'multinomial', tol: 1e-12 })
      .fit({ formula: ref.formula, data: rows });
    expect(model._isMultinomial).toBe(true);
    expect(maxRel(model._model.coefficients, r.fits.island.coefficients)).toBeLessThan(5e-7);
  });
});
