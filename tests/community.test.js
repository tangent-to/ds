/**
 * Community ecology tools against vegan (tests_compare-to-R/pcoa_reference.R):
 * Bray-Curtis and Jaccard dissimilarities, the decostand transformations,
 * and principal coordinates analysis (cmdscale).
 */
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { braycurtis, jaccard, distanceMatrix } from '../src/ml/distances.js';
import { hellinger, total, presenceAbsence, chiSquare } from '../src/mva/decostand.js';
import { fit as pcoaFit } from '../src/mva/pcoa.js';

const ref = JSON.parse(readFileSync(new URL('./fixtures/pcoa-vegan.json', import.meta.url)));
const maxDiff = (A, B) => Math.max(...A.flatMap((row, i) => row.map((v, j) => Math.abs(v - B[i][j]))));
/** Largest difference between two coordinate matrices, each column matched up to its sign. */
const maxDiffUpToSign = (A, B, k) => {
  let worst = 0;
  for (let a = 0; a < k; a++) {
    const same = Math.max(...A.map((row, i) => Math.abs(row[a] - B[i][a])));
    const flipped = Math.max(...A.map((row, i) => Math.abs(row[a] + B[i][a])));
    worst = Math.max(worst, Math.min(same, flipped));
  }
  return worst;
};

for (const name of ['dune', 'varespec']) {
  const r = ref[name];
  describe(`${name}: dissimilarities and transformations`, () => {
    it('Bray-Curtis matches vegdist(x, "bray")', () => {
      expect(maxDiff(distanceMatrix(r.data, 'braycurtis'), r.bray)).toBeLessThan(1e-12);
    });
    it('Jaccard matches vegdist(x, "jaccard", binary = TRUE) by default, binary = FALSE on request', () => {
      expect(maxDiff(distanceMatrix(r.data, 'jaccard'), r.jaccard_binary)).toBeLessThan(1e-12);
      const quantitative = distanceMatrix(r.data, (a, b) => jaccard(a, b, { binary: false }));
      expect(maxDiff(quantitative, r.jaccard_quantitative)).toBeLessThan(1e-12);
    });
    it('hellinger, total, presenceAbsence and chiSquare match decostand', () => {
      expect(maxDiff(hellinger(r.data), r.hellinger)).toBeLessThan(1e-12);
      expect(maxDiff(total(r.data), r.total)).toBeLessThan(1e-12);
      expect(maxDiff(presenceAbsence(r.data), r.pa)).toBeLessThan(1e-12);
      expect(maxDiff(chiSquare(r.data), r.chi_square)).toBeLessThan(1e-12);
    });
  });

  describe(`${name}: principal coordinates analysis`, () => {
    it('reproduces cmdscale on Bray-Curtis: eigenvalues, including the negative ones, and points', () => {
      const model = pcoaFit(r.data, { metric: 'braycurtis' });
      const eig = [...model.eigenvalues];
      eig.forEach((v, i) => expect(v).toBeCloseTo(r.pcoa_bray.eig[i], 9));
      const k = r.pcoa_bray.points[0].length;
      expect(model.points[0].length).toBe(k);
      expect(maxDiffUpToSign(model.points, r.pcoa_bray.points, k)).toBeLessThan(1e-8);
      expect(model.negativeEigenvalues.length).toBeGreaterThan(0);
    });
    it('on Euclidean distances, gives the PCA scores (cmdscale with k = 3)', () => {
      const model = pcoaFit(r.data, { k: 3 });
      expect(maxDiffUpToSign(model.points, r.pcoa_euclidean.points, 3)).toBeLessThan(1e-8);
      expect(model.negativeEigenvalues.length).toBe(0);
    });
    it('accepts a precomputed dissimilarity matrix', () => {
      const a = pcoaFit({ dissimilarity: r.bray }, { k: 2 });
      const b = pcoaFit(r.data, { metric: 'braycurtis', k: 2 });
      expect(maxDiff(a.points, b.points)).toBeLessThan(1e-12);
    });
  });
}

describe('checks', () => {
  it('Bray-Curtis on two empty rows is NaN, and PCoA refuses it', () => {
    expect(braycurtis([0, 0], [0, 0])).toBeNaN();
    expect(() => pcoaFit([[0, 0], [1, 2], [0, 0]], { metric: 'braycurtis' })).toThrow(/NaN/);
  });
  it('transformations refuse negative values', () => {
    expect(() => hellinger([[1, -2]])).toThrow(/non-negative/);
  });
  it('transform a table, keeping the other fields', () => {
    const rows = hellinger({ data: [{ site: 'a', x: 1, y: 3 }], columns: ['x', 'y'] });
    expect(rows[0].site).toBe('a');
    expect(rows[0].x).toBeCloseTo(0.5, 12);
  });
});

describe('PCoA estimator', async () => {
  const { mva, plot, ml } = await import('../src/index.js');
  const r = ref.dune;
  const rows = r.data.map((v) => Object.fromEntries(r.columns.map((c, j) => [c, v[j]])));

  it('fits a table, names the axes pcoa1.., and reports the negative eigenvalues', () => {
    const pcoa = new mva.PCoA({ metric: 'braycurtis' }).fit({ data: rows, columns: r.columns });
    expect(Object.keys(pcoa.model.scores[0])[0]).toBe('pcoa1');
    expect(pcoa.model.loadings[0].variable).toBe(r.columns[0]);
    expect(pcoa.summary().negativeEigenvalues).toBe(r.pcoa_bray.eig.filter((v) => v < -1e-10).length);
    const share = pcoa.model.varianceExplained.reduce((a, b) => a + b, 0);
    expect(share).toBeCloseTo(1, 12);
  });

  it('is drawn by ordiplot as a PCoA', () => {
    const pcoa = new mva.PCoA({ metric: 'jaccard' }).fit({ data: rows, columns: r.columns });
    const spec = plot.ordiplot(pcoa.model);
    expect(spec.ordinationType).toBe('pcoa');
    expect(spec.axes.x.label).toBe('PCoA1');
  });

  it('round-trips through JSON', () => {
    const pcoa = new mva.PCoA({ metric: 'braycurtis', k: 2 }).fit({ data: rows, columns: r.columns });
    const back = mva.PCoA.fromJSON(JSON.parse(JSON.stringify(pcoa.toJSON())));
    expect(back.model.scores).toEqual(pcoa.model.scores);
  });

  it('rejects an unknown option and an unknown metric', () => {
    expect(() => new mva.PCoA({ distance: 'bray' })).toThrow(/unknown option "distance"/);
    expect(() => new mva.PCoA({ metric: 'bray' }).fit(r.data)).toThrow(/Unknown distance metric/);
    expect(ml.distances.getDistanceFunction('braycurtis')).toBe(ml.distances.braycurtis);
  });
});
