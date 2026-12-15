/**
 * Non-metric multidimensional scaling, against vegan's metaMDS
 * (tests_compare-to-R/nmds_reference.R writes tests/fixtures/nmds-vegan.json).
 */
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { fit, isotonic, wascores } from '../src/mva/nmds.js';
import { NMDS } from '../src/mva/estimators/NMDS.js';

const F = JSON.parse(readFileSync(new URL('./fixtures/nmds-vegan.json', import.meta.url), 'utf8'));

/**
 * Procrustes correlation: sqrt(1 - m2), where m2 is vegan's symmetric
 * Procrustes sum of squares after centring, unit scaling and the best
 * rotation (with reflection). Equals the sum of the singular values of A'B.
 */
function procrustesCorrelation(A, B) {
  const n = A.length;
  const k = A[0].length;
  const centre = (M) => {
    const m = new Array(k).fill(0);
    for (const row of M) row.forEach((v, j) => { m[j] += v / n; });
    return M.map((row) => row.map((v, j) => v - m[j]));
  };
  const unit = (M) => {
    const s = Math.sqrt(M.reduce((t, row) => t + row.reduce((u, v) => u + v * v, 0), 0));
    return M.map((row) => row.map((v) => v / s));
  };
  const a = unit(centre(A));
  const b = unit(centre(B));
  // 2 x 2 cross-product and its singular values
  const C = [[0, 0], [0, 0]];
  for (let i = 0; i < n; i++) {
    for (let p = 0; p < k; p++) for (let q = 0; q < k; q++) C[p][q] += a[i][p] * b[i][q];
  }
  const [[w, x], [y, z]] = C;
  // singular values are (h1 + h2) / 2 and |h1 - h2| / 2, so their sum is max(h1, h2)
  return Math.max(Math.hypot(w + z, y - x), Math.hypot(w - z, y + x));
}

describe('NMDS against vegan metaMDS', () => {
  for (const name of ['dune', 'varespec']) {
    describe(name, () => {
      const R = F[name];
      const ours = fit(R.data, { seed: 1 });

      it('reaches vegan\'s stress', () => {
        // metaMDS's best of up to 50 random starts. NMDS has local minima, so
        // the comparison allows 0.005: a different local minimum would differ
        // by 0.01 or more (on dune, the next minima sit at 0.119 and 0.236).
        expect(Math.abs(ours.stress - R.stress)).toBeLessThan(0.005);
      });

      it('finds vegan\'s configuration, up to rotation, reflection and scale', () => {
        expect(procrustesCorrelation(ours.points, R.points)).toBeGreaterThan(0.99);
      });

      it('gives the same solution from precomputed Bray-Curtis dissimilarities', () => {
        const fromD = fit({ dissimilarity: R.bray }, { seed: 1 });
        expect(fromD.stress).toBeCloseTo(ours.stress, 10);
      });

      it('computes the species scores as vegan\'s wascores(expand = TRUE)', () => {
        const wa = wascores(R.points, R.data, { expand: true });
        wa.forEach((row, j) => row.forEach((v, c) => expect(v).toBeCloseTo(R.wascores[j][c], 10)));
      });
    });
  }
});

describe('isotonic regression (pool-adjacent-violators)', () => {
  it('pools adjacent violators into their mean', () => {
    // 1, 3, 2, 4, 3, 5 -> 1, 2.5, 2.5, 3.5, 3.5, 5
    expect(Array.from(isotonic([1, 3, 2, 4, 3, 5]))).toEqual([1, 2.5, 2.5, 3.5, 3.5, 5]);
    // a long decreasing run becomes its mean
    expect(Array.from(isotonic([4, 3, 2, 1]))).toEqual([2.5, 2.5, 2.5, 2.5]);
    // a non-decreasing input is left unchanged
    expect(Array.from(isotonic([0, 0, 1, 2]))).toEqual([0, 0, 1, 2]);
  });

  it('weights the pooled means', () => {
    expect(Array.from(isotonic([3, 1], [3, 1]))).toEqual([2.5, 2.5]);
  });
});

describe('NMDS behaviour', () => {
  const R = F.dune;

  it('is reproducible with a seed', () => {
    const a = fit(R.data, { seed: 7, tries: 5 });
    const b = fit(R.data, { seed: 7, tries: 5 });
    expect(a.points).toEqual(b.points);
    expect(a.stresses).toEqual(b.stresses);
  });

  it('centres the solution and orders the axes by variance', () => {
    const { points } = fit(R.data, { seed: 1 });
    const mean = [0, 1].map((c) => points.reduce((s, r) => s + r[c], 0) / points.length);
    mean.forEach((m) => expect(Math.abs(m)).toBeLessThan(1e-10));
    const v = [0, 1].map((c) => points.reduce((s, r) => s + r[c] ** 2, 0));
    expect(v[0]).toBeGreaterThanOrEqual(v[1]);
    const cross = points.reduce((s, r) => s + r[0] * r[1], 0);
    expect(Math.abs(cross)).toBeLessThan(1e-8);
  });

  it('returns a Shepard diagram whose fit is non-decreasing', () => {
    const { shepard } = fit(R.data, { seed: 1, tries: 3 });
    const m = R.data.length * (R.data.length - 1) / 2;
    expect(shepard.dissimilarity).toHaveLength(m);
    for (let q = 1; q < m; q++) {
      expect(shepard.dissimilarity[q]).toBeGreaterThanOrEqual(shepard.dissimilarity[q - 1]);
    }
    // disparities follow the order of the dissimilarities, except within ties
    for (let q = 1; q < m; q++) {
      if (shepard.dissimilarity[q] > shepard.dissimilarity[q - 1]) {
        expect(shepard.fitted[q]).toBeGreaterThanOrEqual(shepard.fitted[q - 1] - 1e-12);
      }
    }
  });

  it('rejects rows that make NaN dissimilarities', () => {
    // two empty sites: their Bray-Curtis dissimilarity is 0 / 0
    expect(() => fit([[0, 0], [0, 0], [1, 2]])).toThrow(/NaN|remove/);
  });

  it('fits a table, with species scores for ordiplot, and survives JSON', () => {
    const species = R.species;
    const rows = R.data.map((row, i) => Object.fromEntries([['site', R.sites[i]], ...species.map((s, j) => [s, row[j]])]));
    const nmds = new NMDS({ seed: 1 }).fit({ data: rows, columns: species });
    expect(nmds.model.scores).toHaveLength(R.data.length);
    expect(Object.keys(nmds.model.scores[0])).toEqual(['nmds1', 'nmds2']);
    expect(nmds.model.loadings).toHaveLength(species.length);
    expect(nmds.model.loadings[0].variable).toBe(species[0]);
    expect(nmds.model.stress).toBeCloseTo(R.stress, 2);
    const back = NMDS.fromJSON(JSON.parse(JSON.stringify(nmds)));
    expect(back.model.scores).toEqual(nmds.model.scores);
    expect(back.summary().stress).toBe(nmds.model.stress);
  });

  it('fits a dissimilarity matrix, without species scores', () => {
    const nmds = new NMDS({ seed: 1, tries: 3 }).fit({ dissimilarity: R.bray });
    expect(nmds.model.loadings).toBeNull();
    expect(() => nmds.getScores('species')).toThrow(/species scores/);
  });
});
