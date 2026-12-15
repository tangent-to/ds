/**
 * Canonical correspondence analysis against vegan's cca(Y ~ X)
 * (tests_compare-to-R/cca_reference.R): varespec ~ N + P + K + pH + Al,
 * varespec ~ Al, and dune ~ A1 + Moisture.
 */
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { fit, permutationTest } from '../src/mva/cca.js';
import { CCA } from '../src/mva/estimators/CCA.js';
import { ordiplot } from '../src/plot/ordiplot.js';

const ref = JSON.parse(readFileSync(new URL('./fixtures/cca-vegan.json', import.meta.url)));
// write_json(auto_unbox = TRUE) turns one-element vectors into scalars
const arr = (v) => (Array.isArray(v) ? v : [v]);
/** Largest difference between two matrices, each column matched up to its sign. */
const diffUpToSign = (A, B) => {
  let worst = 0;
  for (let a = 0; a < B[0].length; a++) {
    const same = Math.max(...A.map((row, i) => Math.abs(row[a] - B[i][a])));
    const flipped = Math.max(...A.map((row, i) => Math.abs(row[a] + B[i][a])));
    worst = Math.max(worst, Math.min(same, flipped));
  }
  return worst;
};
const matrix = (objects, prefix, k) =>
  objects.map((o) => Array.from({ length: k }, (_, a) => o[`${prefix}${a + 1}`]));
const TOL = 1e-8;

for (const [name, r] of Object.entries(ref)) {
  describe(`CCA ${name}`, () => {
    const model = fit(r.Y, r.X);
    const eig = arr(r.eig);
    const k = eig.length;

    it('has vegan\'s constrained and unconstrained eigenvalues and inertias', () => {
      expect(model.eigenvalues.length).toBe(k);
      model.eigenvalues.forEach((v, i) => expect(v).toBeCloseTo(eig[i], 12));
      arr(r.ca_eig).forEach((v, i) => expect(model.unconstrainedEigenvalues[i]).toBeCloseTo(v, 12));
      expect(model.totalInertia).toBeCloseTo(r.tot_chi, 12);
      expect(model.constrainedInertia).toBeCloseTo(r.constrained_chi, 12);
      expect(model.residualInertia).toBeCloseTo(r.residual_chi, 12);
    });

    it('has vegan\'s raw u (lc), v, wa and biplot scores', () => {
      expect(diffUpToSign(model.rawLcScores, r.u)).toBeLessThan(TOL);
      expect(diffUpToSign(model.rawLoadings, r.v)).toBeLessThan(TOL);
      expect(diffUpToSign(model.rawScores, r.wa)).toBeLessThan(TOL);
      expect(diffUpToSign(model.rawConstraintScores, r.biplot)).toBeLessThan(TOL);
      expect(diffUpToSign(model.unconstrained.rawScores.map((row) => row.slice(0, 3)),
        r.ca_u.map((row) => row.slice(0, 3)))).toBeLessThan(TOL);
    });

    for (const scaling of [1, 2]) {
      it(`scales the scores as Legendre and Legendre, scaling ${scaling}`, () => {
        const m = fit(r.Y, r.X, { scaling });
        const s = r[`scaling${scaling}`];
        expect(diffUpToSign(matrix(m.scores, 'cca', k), s.wa)).toBeLessThan(TOL);
        expect(diffUpToSign(matrix(m.lcScores, 'cca', k), s.lc)).toBeLessThan(TOL);
        expect(diffUpToSign(matrix(m.loadings, 'cca', k), s.species)).toBeLessThan(TOL);
        expect(diffUpToSign(matrix(m.constraintScores, 'cca', k), s.biplot)).toBeLessThan(TOL);
      });
    }

    it('has vegan\'s anova.cca F, and a small permutation p-value', () => {
      expect(model.pseudoF).toBeCloseTo(r.F, 9);
      expect(model.dfModel).toBe(arr(r.df)[0]);
      const test = permutationTest(model, { permutations: 199, seed: 1 });
      expect(test.pseudoF).toBeCloseTo(r.F, 9);
      expect(test.pValue).toBeLessThan(0.05);
      expect(permutationTest(model, { permutations: 99, seed: 7 }))
        .toEqual(permutationTest(model, { permutations: 99, seed: 7 }));
    });
  });
}

describe('CCA checks and estimator', () => {
  const r = ref.varespec;
  const rows = r.Y.map((y, i) => Object.fromEntries([
    ...r.species.map((s, j) => [s, y[j]]),
    ...r.predictors.map((p, j) => [p, r.X[i][j]]),
    ['site', `s${i}`],
  ]));

  it('refuses negative values, empty rows and non-numeric predictors', () => {
    expect(() => fit([[1, 2], [3, -1], [2, 2], [1, 1]], [[1], [2], [3], [4]])).toThrow(/non-negative/);
    expect(() => fit([[1, 2], [0, 0], [2, 2], [1, 1]], [[1], [2], [3], [4]])).toThrow(/sum to zero/);
    expect(() => fit([[1, 2], [3, 1], [2, 2], [1, 1]], [[1], [NaN], [3], [4]])).toThrow(/predictor/);
  });

  it('fits a table, with species and predictor names, as the matrix fit', () => {
    const est = new CCA().fit({ data: rows, response: r.species, predictors: r.predictors });
    const plain = fit(r.Y, r.X);
    expect(est.model.loadings[0].variable).toBe(r.species[0]);
    expect(est.model.constraintScores.map((d) => d.variable)).toEqual(r.predictors);
    expect(est.model.eigenvalues).toEqual(plain.eigenvalues);
    expect(est.summary().constrainedProportion).toBeCloseTo(r.constrained_chi / r.tot_chi, 12);
    expect(est.getScores('lc')).toEqual(est.model.lcScores);
    expect(est.anova({ permutations: 49, seed: 3 }).pseudoF).toBeCloseTo(r.F, 9);
  });

  it('is drawn by ordiplot as a triplot with CCA axes', () => {
    const est = new CCA().fit({ data: rows, response: r.species, predictors: r.predictors });
    const spec = ordiplot(est.model);
    expect(spec.axes.x.label).toBe('CCA1');
    expect(spec.data.scores[0].x).toBeCloseTo(est.model.scores[0].cca1, 12);
    // species are points at their own scale, predictors are arrows
    expect(spec.data.loadings[0].x2).toBeCloseTo(est.model.loadings[0].cca1, 12);
    expect(spec.marks.filter((m) => m.type === 'arrow').length).toBeGreaterThan(0);
    expect(spec.data.predictors.length).toBe(r.predictors.length);
  });

  it('round-trips through JSON', () => {
    const est = new CCA({ scaling: 1 }).fit({ data: rows, response: r.species, predictors: r.predictors });
    const back = CCA.fromJSON(JSON.parse(JSON.stringify(est.toJSON())));
    expect(back.model.scores).toEqual(est.model.scores);
    expect(back.params.scaling).toBe(1);
  });
});
