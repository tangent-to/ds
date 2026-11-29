// Factors in formulas, against R's model.matrix(), glm() and nnet::multinom()
// (tests_compare-to-R/factor_coding.R) and patsy's dmatrix() and statsmodels
// (tests_compare-to-python/factor_coding.py), on Palmer penguins.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { applyFormula, parseFormula } from '../src/core/index.js';
import { GLM } from '../src/stats/index.js';

const load = (name) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8'));
const r = load('factor-coding-r.json');
const py = load('factor-coding-patsy.json');
const rowsOf = (d) => d.species.map((_, i) => Object.fromEntries(Object.keys(d).map((k) => [k, d[k][i]])));
const rows = rowsOf(r.data);
const rel = (a, b) => Math.abs(a - b) / (1 + Math.abs(b));
const maxRel = (a, b) => Math.max(...a.flat().map((v, i) => rel(v, b.flat()[i])));
// Equal, but for the last bit of a transformed value (Math.log and the C
// library's log differ by one ulp on a few values)
const sameDesign = (X, ref) => {
  expect(X.length).toBe(ref.length);
  X.forEach((row, i) =>
    row.forEach((v, j) => {
      const e = ref[i][j];
      if (v !== e) expect(Math.abs(v - e), `[${i}][${j}] ${v} vs ${e}`).toBeLessThanOrEqual(Number.EPSILON * Math.abs(e));
    })
  );
};

describe('design matrices match R model.matrix', () => {
  for (const ref of r.designs) {
    it(ref.formula, () => {
      const design = applyFormula(ref.formula, rows);
      expect(design.columnNames).toEqual(ref.columns);
      expect(design.omitted).toEqual(ref.omitted);
      sameDesign(design.X, ref.X);
    });
  }
});

describe('design matrices match patsy dmatrix', () => {
  it('codes the formulas patsy codes as R (the others it codes by its own rule)', () => {
    expect(py.designs.length).toBe(r.designs.length - 3);
  });
  for (const ref of py.designs) {
    it(ref.formula, () => {
      const design = applyFormula(ref.formula, rows);
      expect(design.columnNames).toEqual(ref.columns);
      expect(design.rowIndices).toEqual(ref.rows);
      sameDesign(design.X, ref.X);
    });
  }
});

describe('GLM with factors matches R glm and statsmodels', () => {
  const fit = (ref) =>
    new GLM({ family: ref.family, tol: 1e-14, warnOnNoConvergence: false }).fit({ formula: ref.formula, data: rows });

  for (const [name, ref] of Object.entries(r.glm)) {
    it(name, () => {
      const model = fit(ref);
      const m = model._model;
      expect(model._getCoefLabels()).toEqual(ref.names);
      expect(m.n ?? m.fitted.length).toBe(ref.nobs);
      expect(model._omitted).toEqual(ref.omitted);
      expect(maxRel(m.coefficients, ref.coefficients), 'coefficients').toBeLessThan(1e-10);
      // R's binomial standard errors come from the IRLS weights one iteration
      // before the last, within ~sqrt(epsilon) of the optimum: 1.5e-8 from the
      // exact values (computed at 50 digits at R's estimates), which ds and
      // statsmodels match to 1e-11
      expect(maxRel(m.standardErrors, ref.se), 'se').toBeLessThan(ref.family === 'binomial' ? 1e-7 : 1e-10);
      expect(rel(m.logLikelihood, ref.logLik), 'logLik').toBeLessThan(1e-10);
      expect(rel(m.aic, ref.aic), 'AIC').toBeLessThan(1e-10);

      const p = py.glm[name];
      expect(maxRel(m.coefficients, p.coefficients), 'statsmodels coefficients').toBeLessThan(1e-10);
      expect(maxRel(m.standardErrors, p.se), 'statsmodels se').toBeLessThan(1e-10);
      expect(rel(m.logLikelihood, p.logLik), 'statsmodels logLik').toBeLessThan(1e-10);

      // New rows, coded with the levels of the fit (one row has one level
      // of each factor only); a row missing a factor predicts NaN as R's NA
      const newdata = rowsOf(ref.newdata);
      const predicted = model.predict({ data: newdata });
      ref.predicted.forEach((v, i) => {
        if (v === null) expect(predicted[i]).toBeNaN();
        else expect(rel(predicted[i], v), `predict ${i}`).toBeLessThan(1e-10);
      });
      const one = model.predict({ data: [newdata[2]] });
      expect(rel(one[0], ref.predicted[2])).toBeLessThan(1e-10);

      // The levels travel with the model
      const restored = GLM.fromJSON(JSON.parse(JSON.stringify(model.toJSON())));
      expect(restored.predict({ data: newdata })).toEqual(predicted);
      expect(restored.predict({ data: [newdata[2]] })).toEqual(one);
    });
  }

  it('binomial: a string response is a factor whose first level is failure, as glm', () => {
    const model = fit(r.glm.binomial);
    expect(model._responseLevels).toEqual(['female', 'male']);
    const accuracy = model.score({ data: rows.filter((row) => row.sex !== null && row.bill_length_mm !== null) });
    expect(accuracy).toBeGreaterThan(0.85);
  });

  it('binomial: a boolean response is FALSE 0 and TRUE 1', () => {
    const data = rows.filter((row) => row.sex !== null).map((row) => ({ ...row, male: row.sex === 'male' }));
    const viaString = fit(r.glm.binomial)._model.coefficients;
    const viaBoolean = new GLM({ family: 'binomial', tol: 1e-14 })
      .fit({ formula: 'male ~ bill_length_mm + bill_depth_mm + species', data })._model.coefficients;
    expect(maxRel(viaBoolean, viaString)).toBeLessThan(1e-12);
  });
});

describe('multinomial GLM with a factor predictor matches nnet::multinom', () => {
  it('island ~ bill_length_mm + sex', () => {
    const ref = r.multinom.island;
    const model = new GLM({ family: 'binomial', multiclass: 'multinomial', tol: 1e-12 })
      .fit({ formula: ref.formula, data: rows });
    const m = model._model;
    expect(model._classes).toEqual(ref.classes);
    expect(['(Intercept)', ...model._columnsX]).toEqual(ref.names);
    expect(m.n).toBe(ref.nobs);
    // multinom's BFGS stops within about 1e-7 of the optimum
    expect(maxRel(m.coefficients, ref.coefficients)).toBeLessThan(5e-7);
    expect(Math.abs(m.logLikelihood - ref.logLik)).toBeLessThan(1e-9);

    const probs = model.predict({ data: [rows[0], rows[1]] }, { type: 'proba' });
    expect(Object.keys(probs[0])).toEqual(ref.classes);
    expect(model.predict({ data: [rows[0]] })).toHaveLength(1);
  });
});

describe('factor coding', () => {
  const small = [
    { y: 1, x: 1, f: 'b', g: 'u', ok: true },
    { y: 2, x: 2, f: 'a', g: 'v', ok: false },
    { y: 4, x: 3, f: 'c', g: 'u', ok: true },
    { y: 3, x: 4, f: 'a', g: 'v', ok: false },
    { y: 6, x: 5, f: 'B', g: 'u', ok: true },
    { y: 5, x: 6, f: 'c', g: 'v', ok: false },
  ];

  it('sorts levels in code-point order (R under LC_COLLATE=C) and booleans FALSE < TRUE', () => {
    const design = applyFormula('y ~ f + ok', small);
    expect(design.columnNames).toEqual(['(Intercept)', 'fa', 'fb', 'fc', 'okTRUE']);
    expect(design.xlevels).toEqual({ f: ['B', 'a', 'b', 'c'], ok: ['FALSE', 'TRUE'] });
  });

  it('removes the intercept with 0 + or - 1, and keeps it with - 0', () => {
    expect(parseFormula('y ~ 0 + x').intercept).toBe(false);
    expect(parseFormula('y ~ x - 1').intercept).toBe(false);
    expect(parseFormula('y ~ -1 + x').intercept).toBe(false);
    expect(parseFormula('y ~ x - 0').intercept).toBe(true);
    expect(parseFormula('y ~ 0 + x + 1').intercept).toBe(true);
    expect(applyFormula('y ~ 0 + g', small).columnNames).toEqual(['gu', 'gv']);
    expect(() => parseFormula('y ~ x - z')).toThrow(/'- 1'/);
  });

  it('orders terms by degree and names an interaction in the order of the variables', () => {
    expect(applyFormula('y ~ g:x + x + g', small).columnNames).toEqual(['(Intercept)', 'x', 'gv', 'gv:x']);
    expect(applyFormula('y ~ x + g + g:x', small).columnNames).toEqual(['(Intercept)', 'x', 'gv', 'x:gv']);
  });

  it('GLM: 0 + f fits one coefficient per level, without an intercept', () => {
    const model = new GLM().fit('y ~ 0 + g', small);
    expect(model._model.intercept).toBe(false);
    expect(model._getCoefLabels()).toEqual(['gu', 'gv']);
    expect(model._model.coefficients[0]).toBeCloseTo((1 + 4 + 6) / 3, 12);
    expect(model._model.coefficients[1]).toBeCloseTo((2 + 3 + 5) / 3, 12);
  });

  it('GLM: intercept: false codes the factors as 0 + would', () => {
    const a = new GLM({ intercept: false }).fit('y ~ x + g', small);
    const b = new GLM().fit('y ~ 0 + x + g', small);
    expect(a._getCoefLabels()).toEqual(['x', 'gu', 'gv']);
    expect(a._model.coefficients).toEqual(b._model.coefficients);
  });

  it('predict refuses a level not seen in the fit, as R', () => {
    const model = new GLM().fit('y ~ x + g', small);
    expect(() => model.predict({ data: [{ x: 1, g: 'w' }] })).toThrow(/new level 'w'/);
    expect(() => model.predict({ data: [{ x: 'one', g: 'u' }] })).toThrow(/'x' was numeric/);
  });

  it('a factor needs two levels', () => {
    expect(() => applyFormula('y ~ x + g', small.filter((row) => row.g === 'u'))).toThrow(/only one level/);
  });

  it('drops rows missing a factor value', () => {
    const data = small.map((row, i) => (i === 1 ? { ...row, g: null } : row));
    const design = applyFormula('y ~ g', data);
    expect(design.omitted).toEqual([1]);
    expect(design.X).toHaveLength(5);
  });

  it('factor() of a number codes by numeric level; C() takes only treatment contrasts', () => {
    const data = small.map((row, i) => ({ ...row, n: [10, 2, 10, 2, 33, 33][i] }));
    const design = applyFormula('y ~ factor(n)', data);
    expect(design.columnNames).toEqual(['(Intercept)', 'factor(n)10', 'factor(n)33']);
    expect(design.X.map((row) => row.slice(1))).toEqual([[1, 0], [0, 0], [1, 0], [0, 0], [0, 1], [0, 1]]);
    expect(applyFormula('y ~ C(g, treatment)', data).columnNames).toEqual(['(Intercept)', 'C(g, treatment)v']);
    expect(() => applyFormula('y ~ C(g, sum)', data)).toThrow(/treatment/);
  });

  it('a gaussian response of strings is an error', () => {
    expect(() => new GLM().fit('g ~ x', small)).toThrow(/only the binomial family/);
  });
});
