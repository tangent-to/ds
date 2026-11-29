import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { applyFormula } from '../src/core/formula.js';
import { GLM } from '../src/stats/estimators/GLM.js';
import { compareModels, likelihoodRatioTest } from '../src/stats/model_comparison.js';

// y = 1 + 2x + 0.5z + noise, a binary b, a log-able w, weights wt, groups g
let seed = 7;
const uniform = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const data = Array.from({ length: 60 }, (_, i) => {
  const x = (i % 15) / 3 + uniform();
  const z = uniform() * 4;
  const g = 'abcde'[i % 5];
  const shift = { a: -1, b: -0.5, c: 0, d: 0.5, e: 1 }[g];
  return {
    x,
    z,
    w: 0.5 + uniform() * 3,
    wt: 0.5 + uniform(),
    g,
    y: 1 + 2 * x + 0.5 * z + shift + (uniform() - 0.5) * 2,
    b: uniform() < 1 / (1 + Math.exp(-(-2 + 0.8 * x))) ? 1 : 0,
  };
});
data[3].x = null;
data[7].z = undefined;
data[12].y = null;
data[15].b = null;
data[20].w = -1; // log(w) is NaN: R's na.omit drops the row too
data[25].wt = null;
data[30].g = null;
data[33].x = NaN;

const complete = (vars) => data.filter((row) =>
  vars.every((v) => row[v] !== null && row[v] !== undefined && !Number.isNaN(row[v])));

const newdata = [
  { x: 1.5, z: 2, w: 1, g: 'a' },
  { x: null, z: 2, w: 1, g: 'b' },
  { x: 3, z: NaN, w: 2, g: 'c' },
  { x: 4, z: 1, w: 0.5, g: 'd' },
];

describe('formula fits drop incomplete rows (na.omit)', () => {
  it('fits on the rows complete on the formula variables, like the table interface', () => {
    const formula = new GLM().fit({ formula: 'y ~ x + z', data });
    const table = new GLM().fit({ X: ['x', 'z'], y: 'y', data });
    const dropped = new GLM().fit({ formula: 'y ~ x + z', data: complete(['x', 'z', 'y']) });

    expect(formula.coefficients).toEqual(table.coefficients);
    expect(formula.coefficients).toEqual(dropped.coefficients);
    expect(formula._model.n).toBe(56);
    expect(formula._model.residuals).toHaveLength(56);
    expect(formula._omitted).toEqual([3, 7, 12, 33]);
    expect(formula.summary()).toMatch(/4 observations deleted due to missingness/);
    // b, w, wt and g are not in the formula: their missing values keep the row
    expect(new GLM().fit('y ~ x', data)._model.n).toBe(57);
  });

  it('drops rows whose transformed value is NaN and rows missing a weights column', () => {
    const logged = new GLM().fit({ formula: 'y ~ log(w) + x', data });
    expect(logged._omitted).toEqual([3, 12, 20, 33]);
    expect(logged.coefficients.every(Number.isFinite)).toBe(true);

    const weighted = new GLM().fit({ formula: 'y ~ x', data, weights: 'wt' });
    const rows = complete(['x', 'y', 'wt']);
    const byArray = new GLM().fit({ formula: 'y ~ x', data: rows, weights: rows.map((r) => r.wt) });
    expect(weighted._omitted).toEqual([3, 12, 25, 33]);
    expect(weighted.coefficients).toEqual(byArray.coefficients);
  });

  it('drops rows missing a grouping variable in a mixed model', () => {
    const mixed = new GLM().fit({ formula: 'y ~ x + (1 | g)', data });
    const dropped = new GLM().fit({ formula: 'y ~ x + (1 | g)', data: complete(['x', 'y', 'g']) });
    expect(mixed._model.n).toBe(56);
    expect(mixed._omitted).toEqual([3, 12, 30, 33]);
    expect(mixed.coefficients).toEqual(dropped.coefficients);
  });

  it('keeps every row with naOmit: false, and applyFormula reports kept and omitted rows', () => {
    const design = applyFormula('y ~ x', data);
    expect(design.X).toHaveLength(57);
    expect(design.rowIndices).toHaveLength(57);
    expect(design.omitted).toEqual([3, 12, 33]);
    expect(applyFormula('y ~ x', data, { naOmit: false }).X).toHaveLength(60);
  });
});

describe('predict on rows with a missing predictor', () => {
  const model = new GLM().fit({ formula: 'y ~ x + z', data });

  it('gives NaN for those rows and keeps the others aligned', () => {
    const predicted = model.predict({ data: newdata });
    expect(predicted).toHaveLength(4);
    expect(predicted[1]).toBeNaN();
    expect(predicted[2]).toBeNaN();
    expect(predicted[0]).toBe(model.predict({ data: [newdata[0]] })[0]);
    expect(predicted[3]).toBe(model.predict({ data: [newdata[3]] })[0]);

    const intervals = model.predict({ data: newdata }, { interval: true });
    expect(intervals[1]).toEqual({ fit: NaN, lower: NaN, upper: NaN });
    expect(intervals[0].fit).toBe(predicted[0]);
  });

  it('does the same for the table and array interfaces, and score skips them', () => {
    const table = new GLM().fit({ X: ['x', 'z'], y: 'y', data });
    const predicted = table.predict({ data: newdata });
    expect(predicted.map(Number.isNaN)).toEqual([false, true, true, false]);
    expect(table.predict({ data: newdata, omit_missing: true })).toEqual([predicted[0], predicted[3]]);

    const matrix = table.predict(newdata.map((r) => [r.x, r.z]));
    expect(matrix.map(Number.isNaN)).toEqual([false, true, true, false]);
    expect(matrix[0]).toBe(predicted[0]);

    const rows = complete(['x', 'z', 'y']);
    expect(table.score({ data })).toBe(table.score({ data: rows }));
    expect(model.score({ data })).toBe(model.score({ data: rows }));
  });

  it('survives a JSON round trip of a formula model', () => {
    const restored = GLM.fromJSON(JSON.parse(JSON.stringify(model.toJSON())));
    expect(restored.predict({ data: newdata })).toEqual(model.predict({ data: newdata }));
  });
});

describe('model comparison on different rows', () => {
  it('refuses a likelihood ratio test on models fitted to different numbers of rows', () => {
    const small = new GLM().fit({ formula: 'y ~ x', data });
    const large = new GLM().fit({ formula: 'y ~ x + z', data });
    expect(() => likelihoodRatioTest(small, large)).toThrow(/same size of dataset/);

    const rows = complete(['x', 'z', 'y']);
    const nested = new GLM().fit({ formula: 'y ~ x', data: rows });
    expect(likelihoodRatioTest(nested, large).df).toBe(1);
    expect(compareModels([nested, large]).warning).toBeNull();
    const warn = console.warn;
    console.warn = () => {};
    try {
      expect(compareModels([small, large]).warning).toMatch(/same number of observations/);
    } finally {
      console.warn = warn;
    }
  });
});

// R's glm()/lmer() and NumPy/scikit-learn on the same data with missing values
const columns = Object.fromEntries(
  Object.keys(data[0]).map((key) => [key, data.map((row) => row[key] ?? null)]),
);
const newColumns = Object.fromEntries(
  ['x', 'z', 'w', 'g'].map((key) => [key, newdata.map((row) => row[key] ?? null)]),
);
const fixture = JSON.stringify({ columns, newdata: newColumns });
const reference = (interpreter, script) => JSON.parse(execFileSync(
  interpreter,
  [fileURLToPath(new URL(script, import.meta.url))],
  { input: fixture, encoding: 'utf8', timeout: 60_000 },
));
const close = (actual, expected, tol, label) => {
  expect(actual, label).toHaveLength(expected.length);
  actual.forEach((value, i) => {
    if (expected[i] === null) expect(value, `${label}[${i}]`).toBeNaN();
    else expect(Math.abs(value - expected[i]), `${label}[${i}]`).toBeLessThanOrEqual(tol * (1 + Math.abs(expected[i])));
  });
};
const fits = {
  gaussian: () => new GLM().fit({ formula: 'y ~ x + z', data }),
  binomial: () => new GLM({ family: 'binomial' }).fit({ formula: 'b ~ x', data }),
  transform: () => new GLM().fit({ formula: 'y ~ log(w) + x', data }),
  weighted: () => new GLM().fit({ formula: 'y ~ x', data, weights: 'wt' }),
};
const references = process.env.TANGENT_REGRESSION_REFERENCES === '1';

describe.skipIf(!references)('formula fits with missing values against references', () => {
  it('match R glm() with na.omit to 1e-8, and lmer() on the same rows', () => {
    const r = reference('Rscript', '../tests_compare-to-R/formula_missing.R');
    for (const [name, fit] of Object.entries(fits)) {
      const model = fit();
      const m = model._model;
      expect(m.n, name).toBe(r[name].nobs);
      expect(model._omitted, name).toEqual(r[name].omitted);
      close(m.coefficients, r[name].coefficients, 1e-8, `${name} coefficients`);
      close([m.deviance], [r[name].deviance], 1e-8, `${name} deviance`);
      close(m.residuals, r[name].residuals, 1e-8, `${name} residuals`);
      close(m.fitted, r[name].fitted, 1e-8, `${name} fitted`);
      close(model.predict({ data: newdata }), r[name].predicted, 1e-8, `${name} predicted`);
    }
    if (r.lmer) {
      const mixed = new GLM().fit({ formula: 'y ~ x + (1 | g)', data });
      expect(mixed._model.n).toBe(r.lmer.nobs);
      expect(mixed._omitted).toEqual(r.lmer.omitted);
      // The GLMM fitter is approximate; same tolerance as the other lmer() checks
      mixed.coefficients.forEach((value, i) => expect(value).toBeCloseTo(r.lmer.fixed[i], 1));
    }
  });

  it('match NumPy least squares and scikit-learn logistic regression on the complete rows', () => {
    const py = reference('python3', '../tests_compare-to-python/formula_missing.py');
    for (const [name, fit] of Object.entries(fits)) {
      const model = fit();
      expect(model._model.n, name).toBe(py[name].nobs);
      expect(model._omitted, name).toEqual(py[name].omitted);
      close(model.coefficients, py[name].coefficients, 1e-8, `${name} coefficients`);
      close(model.predict({ data: newdata }), py[name].predicted, 1e-8, `${name} predicted`);
    }
  });
});
