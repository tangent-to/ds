/**
 * Options an estimator does not read are rejected, not dropped: a misspelt or
 * outdated name used to run a different analysis without a word.
 */
import { describe, it, expect } from 'vitest';
import { ml, mva, stats } from '../src/index.js';

const rows = [
  { a: 1, b: 2 }, { a: 1.2, b: 1.9 }, { a: 0.9, b: 2.1 },
  { a: 5, b: 6 }, { a: 5.2, b: 6.1 }, { a: 4.9, b: 5.8 },
];

describe('unknown options', () => {
  it('KMeans rejects an option in its fit object (the standardize trap)', () => {
    const km = new ml.KMeans({ k: 2, seed: 1 });
    expect(() => km.fit({ data: rows, columns: ['a', 'b'], standardize: true }))
      .toThrow(/KMeans\.fit: unknown option "standardize"/);
    expect(km.fit({ data: rows, columns: ['a', 'b'] }).labels).toHaveLength(6);
  });

  it('names the closest accepted option', () => {
    expect(() => new ml.KNNClassifier({ weight: 'distance' }))
      .toThrow(/unknown option "weight" \(did you mean "weights"\?\)/);
    expect(() => new ml.KMeans({ max_iter: 10 }))
      .toThrow(/did you mean "maxIter"/);
  });

  it('lists every accepted option', () => {
    expect(() => new ml.DBSCAN({ radius: 1 })).toThrow(/DBSCAN accepts: eps, minSamples\./);
  });

  it('accepts every documented option', () => {
    expect(() => new ml.KMeans({ k: 2, maxIter: 10, tol: 1e-3, seed: 1 })).not.toThrow();
    expect(() => new mva.PCA({ center: true, scale: true, scaling: 2 })).not.toThrow();
    expect(() => new stats.GLM({ family: 'binomial', link: 'logit', maxIter: 50 })).not.toThrow();
    expect(() => new ml.GAMRegressor({ nSplines: 6, smoothMethod: 'REML' })).not.toThrow();
  });

  it('checks the fit objects of DBSCAN and HCA too', () => {
    expect(() => new ml.DBSCAN({ eps: 1 }).fit({ data: rows, columns: ['a', 'b'], scale: true }))
      .toThrow(/DBSCAN\.fit: unknown option "scale"/);
    expect(() => new ml.HCA().fit({ data: rows, columns: ['a', 'b'], method: 'ward' }))
      .toThrow(/HCA\.fit: unknown option "method"/);
  });

  it('restores a saved model whatever its saved parameters hold', () => {
    const km = new ml.KMeans({ k: 2, seed: 1 }).fit({ data: rows, columns: ['a', 'b'] });
    const saved = km.toJSON();
    saved.params = { ...saved.params, removedLongAgo: true };
    expect(() => ml.KMeans.fromJSON(saved)).not.toThrow();
  });
});

describe('recipe imputeKNN', () => {
  it('passes k on to the imputer', () => {
    const data = [
      { x: 0, y: 0 }, { x: 1, y: 10 }, { x: 2, y: 20 }, { x: 3, y: 30 }, { x: 0.1, y: null },
    ];
    const one = ml.recipe({ data, X: ['x', 'y'] }).imputeKNN(['x', 'y'], { k: 1 }).prep();
    const all = ml.recipe({ data, X: ['x', 'y'] }).imputeKNN(['x', 'y'], { k: 4 }).prep();
    const filled = (p) => (p.train ?? p).data.at(-1).y;
    expect(filled(one)).toBeCloseTo(0, 10);
    expect(filled(all)).toBeCloseTo(15, 10);
  });
});

describe('IsolationForest random_state', () => {
  it('flags the same rows on every run with the same seed', () => {
    const rand = (() => { let s = 7; return () => ((s = (s * 16807) % 2147483647) / 2147483647); })();
    const data = Array.from({ length: 200 }, () => ({ a: rand(), b: rand() }));
    data.push({ a: 5, b: 5 });
    const flagged = () => new ml.IsolationForest({ contamination: 0.05, random_state: 3 })
      .fit_transform({ data, columns: ['a', 'b'] })
      .map((d, i) => (d.outlier === -1 ? i : null)).filter((i) => i !== null);
    const first = flagged();
    expect(flagged()).toEqual(first);
    expect(flagged()).toEqual(first);
    expect(first).toContain(200);
  });
});

describe('crossValidate seed', () => {
  it('gives the same folds, so the same scores, on every call with the same seed', () => {
    const rows = Array.from({ length: 60 }, (_, i) => ({ x: i, y: (i * 7) % 11 + (i % 3) }));
    const fit = (X, y) => new ml.KNNRegressor({ k: 3 }).fit(X, y);
    const score = (m, X, y) => ml.metrics.mae(y, m.predict(X));
    const run = (seed) => ml.validation.crossValidate(fit, score,
      { data: rows, X: ['x'], y: 'y' }, { k: 5, shuffle: true, seed }).scores;
    expect(run(1)).toEqual(run(1));
    expect(run(1)).not.toEqual(run(2));
  });
});
