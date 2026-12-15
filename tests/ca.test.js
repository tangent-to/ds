/**
 * Correspondence analysis against vegan's unconstrained cca() on dune and
 * varespec (tests_compare-to-R/ca_reference.R writes the fixture). The site
 * and species scores of scaling 1 and 2 in the fixture are computed in R from
 * vegan's CA$u, CA$v and eigenvalues with Legendre and Legendre's formulas.
 */
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { fit, transform } from '../src/mva/ca.js';
import { CA } from '../src/mva/estimators/CA.js';

const fixture = JSON.parse(
  readFileSync(new URL('./fixtures/ca-vegan.json', import.meta.url), 'utf8'),
);

const axes = (objects, k) => objects.map((o) => Array.from({ length: k }, (_, a) => o[`ca${a + 1}`]));

/** Largest absolute difference, each column compared up to its sign. */
function maxDiffUpToSign(mine, theirs) {
  const k = theirs[0].length;
  let max = 0;
  for (let a = 0; a < k; a++) {
    const dot = mine.reduce((sum, row, i) => sum + row[a] * theirs[i][a], 0);
    const sign = dot < 0 ? -1 : 1;
    for (let i = 0; i < theirs.length; i++) {
      max = Math.max(max, Math.abs(sign * mine[i][a] - theirs[i][a]));
    }
  }
  return max;
}

describe.each(['dune', 'varespec'])('CA against vegan cca(): %s', (name) => {
  const ref = fixture[name];
  const k = ref.eigenvalues.length;

  it('has vegan\'s eigenvalues and total inertia', () => {
    const model = fit(ref.data);
    expect(model.eigenvalues).toHaveLength(k);
    model.eigenvalues.forEach((e, i) => expect(e).toBeCloseTo(ref.eigenvalues[i], 10));
    expect(model.totalInertia).toBeCloseTo(ref.totalInertia, 10);
    const shares = model.varianceExplained.reduce((a, b) => a + b, 0);
    expect(shares).toBeCloseTo(1, 10);
  });

  it('has vegan\'s raw site and species scores (CA$u, CA$v)', () => {
    const model = fit(ref.data);
    expect(maxDiffUpToSign(model.rawScores, ref.u)).toBeLessThan(1e-8);
    expect(maxDiffUpToSign(model.rawLoadings, ref.v)).toBeLessThan(1e-8);
  });

  it.each([1, 2])('gives Legendre and Legendre\'s scores in scaling %i', (scaling) => {
    const model = fit(ref.data, { scaling });
    const expected = ref[`scaling${scaling}`];
    expect(maxDiffUpToSign(axes(model.scores, k), expected.sites)).toBeLessThan(1e-8);
    expect(maxDiffUpToSign(axes(model.loadings, k), expected.species)).toBeLessThan(1e-8);
  });

  it.each([1, 2])('places training rows back on their scores with transform (scaling %i)', (scaling) => {
    const model = fit(ref.data, { scaling });
    const back = axes(transform(model, ref.data), k);
    const scores = axes(model.scores, k);
    back.forEach((row, i) => row.forEach((v, a) => expect(v).toBeCloseTo(scores[i][a], 9)));
  });
});

describe('CA input checks', () => {
  it('refuses negative values', () => {
    expect(() => fit([[1, 2], [3, -1], [0, 4]])).toThrow(/non-negative/);
  });

  it('refuses empty rows and columns', () => {
    expect(() => fit([[1, 2, 0], [0, 0, 0], [3, 1, 0]])).toThrow(/row\(s\) 2 sum to zero/);
    expect(() => fit([[1, 2, 0], [2, 1, 0], [3, 1, 0]])).toThrow(/column\(s\) 3 sum to zero/);
  });

  it('keeps at most min(n, p) - 1 axes', () => {
    expect(fit([[10, 0, 5], [2, 8, 1], [0, 3, 9]]).eigenvalues).toHaveLength(2);
    expect(fit([[10, 1], [2, 8], [3, 3], [5, 0]]).eigenvalues).toHaveLength(1);
  });
});

describe('CA estimator', () => {
  const ref = fixture.dune;
  const rows = ref.data.map((values, i) => {
    const row = { site: ref.sites[i] };
    ref.species.forEach((sp, j) => { row[sp] = values[j]; });
    return row;
  });

  it('fits a table, names the species and keeps the scaling', () => {
    const ca = new CA({ scaling: 1 }).fit({ data: rows, columns: ref.species });
    expect(ca.model.featureNames).toEqual(ref.species);
    expect(ca.model.loadings[0].variable).toBe(ref.species[0]);
    expect(ca.model.scaling).toBe(1);
    const k = ref.eigenvalues.length;
    expect(maxDiffUpToSign(axes(ca.model.scores, k), ref.scaling1.sites)).toBeLessThan(1e-8);
    expect(ca.summary().nAxes).toBe(k);
    expect(ca.summary().cumulativeVariance.at(-1)).toBeCloseTo(1, 10);
  });

  it('transforms new rows given as a table', () => {
    const ca = new CA().fit({ data: rows, columns: ref.species });
    const back = ca.transform({ data: rows.slice(0, 2) });
    expect(back[0].ca1).toBeCloseTo(ca.model.scores[0].ca1, 9);
    expect(back[1].ca2).toBeCloseTo(ca.model.scores[1].ca2, 9);
  });

  it('round-trips through JSON', () => {
    const ca = new CA({ scaling: 1 }).fit(ref.data);
    const restored = CA.fromJSON(JSON.parse(JSON.stringify(ca.toJSON())));
    expect(restored.model.eigenvalues).toEqual(ca.model.eigenvalues);
    expect(restored.transform(ref.data.slice(0, 1))[0].ca1).toBeCloseTo(ca.model.scores[0].ca1, 9);
  });
});
