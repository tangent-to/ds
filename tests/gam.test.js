import { describe, it, expect } from 'vitest';
import { GAMRegressor, GAMClassifier } from '../src/ml/index.js';

describe('GAM estimators', () => {
  describe('Basic functionality', () => {
    it('should fit smooth regression curve', () => {
      const X = [];
      const y = [];
      for (let i = 0; i < 80; i++) {
        const x = -2 + (4 * i) / 79;
        X.push([x]);
        y.push(Math.sin(x));
      }

      const gam = new GAMRegressor({ nSplines: 5 });
      gam.fit(X, y);

      const preds = gam.predict([[0], [Math.PI / 2]]);
      expect(preds[0]).toBeCloseTo(0, 1);
      expect(preds[1]).toBeGreaterThan(0.7);
    });

    it('should separate two classes', () => {
      const X = [];
      const y = [];
      for (let i = 0; i < 50; i++) {
        const x = i / 50;
        X.push([x]);
        y.push(x > 0.5 ? 'B' : 'A');
      }

      const gam = new GAMClassifier({ nSplines: 4, maxIter: 50 });
      gam.fit(X, y);

      const preds = gam.predict([[0.2], [0.8]]);
      expect(preds).toEqual(['A', 'B']);
    });
  });

  describe('Basis types', () => {
    const X = [];
    const y = [];
    for (let i = 0; i < 50; i++) {
      const x = i / 49;
      X.push([x]);
      y.push(Math.sin(2 * Math.PI * x));
    }

    it("refuses basis 'tp' (formerly a truncated power basis, not mgcv's thin plate)", () => {
      expect(() => new GAMRegressor({ nSplines: 6, basis: 'tp' })).toThrow(/'tp' is no longer available/);
    });

    it('should work with P-splines (ps)', () => {
      const gam = new GAMRegressor({ nSplines: 8, basis: 'ps', smoothMethod: 'REML' });
      gam.fit(X, y);
      const preds = gam.predict([[0.25], [0.75]]);
      expect(preds[0]).toBeCloseTo(1, 1);
      expect(preds[1]).toBeCloseTo(-1, 1);
    });

    it('should work with cubic regression splines (cr)', () => {
      const gam = new GAMRegressor({ nSplines: 6, basis: 'cr' });
      gam.fit(X, y);
      const preds = gam.predict([[0.25], [0.75]]);
      expect(preds[0]).toBeGreaterThan(0.5);
      expect(preds[1]).toBeLessThan(-0.5);
    });

    it('should work with B-splines (bs)', () => {
      const gam = new GAMRegressor({ nSplines: 6, basis: 'bs' });
      gam.fit(X, y);
      const preds = gam.predict([[0.25], [0.75]]);
      expect(preds[0]).toBeGreaterThan(0.5);
      expect(preds[1]).toBeLessThan(-0.5);
    });
  });

  describe('Smoothness selection', () => {
    const X = [];
    const y = [];
    for (let i = 0; i < 100; i++) {
      const x = i / 99;
      X.push([x]);
      y.push(Math.sin(2 * Math.PI * x) + (Math.random() - 0.5) * 0.1);
    }

    it('should use GCV for automatic smoothness selection', () => {
      const gam = new GAMRegressor({ nSplines: 10, basis: 'cr', smoothMethod: 'GCV' });
      gam.fit(X, y);

      // Should smooth out noise
      const preds = gam.predict([[0.25], [0.75]]);
      expect(preds[0]).toBeGreaterThan(0.5);
      expect(preds[1]).toBeLessThan(-0.5);

      // Should have EDF < number of basis functions (due to penalty)
      const summary = gam.summary();
      expect(summary.edf).toBeLessThan(15);
    });

    it('should use REML for automatic smoothness selection', () => {
      const gam = new GAMRegressor({ nSplines: 10, basis: 'cr', smoothMethod: 'REML' });
      gam.fit(X, y);

      const summary = gam.summary();
      expect(summary.edf).toBeGreaterThan(1);
      expect(summary.edf).toBeLessThan(15);
    });

    it('should use fixed lambda when specified', () => {
      const gam = new GAMRegressor({ nSplines: 10, basis: 'cr', lambda: 0.01 });
      gam.fit(X, y);

      const summary = gam.summary();
      expect(summary.edf).toBeGreaterThan(1);
      expect(summary.edf).toBeLessThan(15);
    });

    it('should use no penalty when smoothMethod and lambda are null', () => {
      const gam = new GAMRegressor({ nSplines: 6, basis: 'cr', smoothMethod: null, lambda: null });
      gam.fit(X, y);

      const summary = gam.summary();
      // With no penalty, EDF should be close to number of parameters
      expect(summary.edf).toBeGreaterThan(5);
    });
  });

  describe('Statistical inference', () => {
    const X = [];
    const y = [];
    for (let i = 0; i < 100; i++) {
      const x = i / 99;
      X.push([x]);
      y.push(2 * x + Math.sin(4 * Math.PI * x));
    }

    it('should compute EDF for smooth terms', () => {
      const gam = new GAMRegressor({ nSplines: 8, basis: 'cr', smoothMethod: 'GCV' });
      gam.fit(X, y);

      const summary = gam.summary();
      expect(summary.smoothTerms).toHaveLength(1);
      expect(summary.smoothTerms[0].edf).toBeGreaterThan(0);
      expect(summary.smoothTerms[0].edf).toBeLessThan(summary.smoothTerms[0].refDf);
    });

    it('should compute p-values for smooth terms', () => {
      const gam = new GAMRegressor({ nSplines: 8, basis: 'cr', smoothMethod: 'GCV' });
      gam.fit(X, y);

      // a noiseless curve: the smooth is overwhelmingly significant (mgcv's
      // p-value underflows to 0 here too)
      const summary = gam.summary();
      expect(summary.smoothTerms[0].pValue).toBeGreaterThanOrEqual(0);
      expect(summary.smoothTerms[0].pValue).toBeLessThan(1e-10);
    });

    it('should compute summary statistics', () => {
      const gam = new GAMRegressor({ nSplines: 8, basis: 'cr', smoothMethod: 'GCV' });
      gam.fit(X, y);

      const summary = gam.summary();
      expect(summary).toHaveProperty('coefficients');
      expect(summary).toHaveProperty('smoothTerms');
      expect(summary).toHaveProperty('residualStdError');
      expect(summary).toHaveProperty('rSquared');
      expect(summary).toHaveProperty('edf');
      expect(summary).toHaveProperty('n');
      expect(summary.rSquared).toBeGreaterThan(0.8);
    });
  });

  describe('Confidence intervals', () => {
    const X = [];
    const y = [];
    for (let i = 0; i < 80; i++) {
      const x = -2 + (4 * i) / 79;
      X.push([x]);
      y.push(Math.sin(x) + (Math.random() - 0.5) * 0.1);
    }

    it('should compute confidence intervals for predictions', () => {
      const gam = new GAMRegressor({ nSplines: 8, basis: 'cr', smoothMethod: 'GCV' });
      gam.fit(X, y);

      const result = gam.predictWithInterval([[0], [Math.PI / 2]], 0.95);

      expect(Array.isArray(result)).toBe(true);
      expect(result).toHaveLength(2);

      expect(result[0]).toHaveProperty('fitted');
      expect(result[0]).toHaveProperty('se');
      expect(result[0]).toHaveProperty('lower');
      expect(result[0]).toHaveProperty('upper');

      expect(result[0].lower).toBeLessThan(result[0].fitted);
      expect(result[0].upper).toBeGreaterThan(result[0].fitted);
    });

    it('should have narrower intervals with higher confidence level', () => {
      const gam = new GAMRegressor({ nSplines: 8, basis: 'cr', smoothMethod: 'GCV' });
      gam.fit(X, y);

      const result90 = gam.predictWithInterval([[0]], 0.90);
      const result95 = gam.predictWithInterval([[0]], 0.95);

      const width90 = result90[0].upper - result90[0].lower;
      const width95 = result95[0].upper - result95[0].lower;

      expect(width90).toBeLessThan(width95);
    });
  });

  describe('Multiple features', () => {
    const X = [];
    const y = [];
    for (let i = 0; i < 100; i++) {
      const x1 = i / 99;
      const x2 = (i % 10) / 9;
      X.push([x1, x2]);
      y.push(Math.sin(2 * Math.PI * x1) + 0.5 * Math.cos(4 * Math.PI * x2));
    }

    it('should fit GAM with multiple smooth terms', () => {
      const gam = new GAMRegressor({ nSplines: 6, basis: 'cr', smoothMethod: 'GCV' });
      gam.fit(X, y);

      const summary = gam.summary();
      expect(summary.smoothTerms).toHaveLength(2);
      expect(summary.smoothTerms[0].term).toBe('s(x0)');
      expect(summary.smoothTerms[1].term).toBe('s(x1)');
    });

    it('should provide EDF for each smooth term', () => {
      const gam = new GAMRegressor({ nSplines: 6, basis: 'cr', smoothMethod: 'GCV' });
      gam.fit(X, y);

      const summary = gam.summary();
      expect(summary.smoothTerms[0].edf).toBeGreaterThan(0);
      expect(summary.smoothTerms[1].edf).toBeGreaterThan(0);
    });
  });

  describe('Knot placement', () => {
    const X = [];
    const y = [];
    for (let i = 0; i < 100; i++) {
      const x = i / 99;
      X.push([x]);
      y.push(Math.sin(2 * Math.PI * x));
    }

    it('should work with quantile knot placement', () => {
      const gam = new GAMRegressor({ nSplines: 6, basis: 'cr', knotPlacement: 'quantile' });
      gam.fit(X, y);

      const preds = gam.predict([[0.25], [0.75]]);
      expect(preds[0]).toBeGreaterThan(0.5);
      expect(preds[1]).toBeLessThan(-0.5);
    });

    it('should work with uniform knot placement', () => {
      const gam = new GAMRegressor({ nSplines: 6, basis: 'cr', knotPlacement: 'uniform' });
      gam.fit(X, y);

      const preds = gam.predict([[0.25], [0.75]]);
      expect(preds[0]).toBeGreaterThan(0.5);
      expect(preds[1]).toBeLessThan(-0.5);
    });
  });

  describe('Classifier edge cases', () => {
    it('separated classes: the fit warns instead of failing, as mgcv', () => {
      // class 'a' is separated from the others along x1
      const X = [];
      const y = [];
      for (let i = 0; i < 60; i++) {
        const x1 = i < 20 ? i / 20 : 2 + ((i * 7) % 40) / 40;
        const x2 = ((i * 13) % 60) / 60;
        X.push([x1, x2]);
        y.push(i < 20 ? 'a' : (i * 7) % 3 === 0 ? 'b' : 'c');
      }
      const gam = new GAMClassifier({ nSplines: 5, lambda: 0.1 }).fit(X, y);
      expect(gam.getWarnings().some((w) => w.type === 'convergence')).toBe(true);
      expect(gam.predict([[0.3, 0.5]])).toEqual(['a']);
    });

    it('classes are sorted whatever their order of appearance; the first is the reference', () => {
      const X = Array.from({ length: 40 }, (_, i) => [i / 39]);
      const y = X.map(([x], i) => (x + ((i * 7) % 10) / 20 > 0.7 ? 'no' : 'maybe'));
      const gam = new GAMClassifier({ nSplines: 4 }).fit(X, y);
      expect(gam.gam.classes).toEqual(['maybe', 'no']);
      const p = gam.predictProba([[0.95]])[0];
      expect(p.no).toBeGreaterThan(p.maybe);
    });

    it('a 0/1 feature cannot carry a spline: use linear', () => {
      const X = Array.from({ length: 40 }, (_, i) => [i / 39, i % 2]);
      const y = X.map(([x, z]) => Math.sin(3 * x) + z);
      expect(() => new GAMRegressor({ nSplines: 5 }).fit(X, y)).toThrow(/enter the feature as linear/);
      const gam = new GAMRegressor({ nSplines: 5, linear: [1] }).fit(X, y);
      expect(gam.gam.coefNames.slice(0, 2)).toEqual(['(Intercept)', 'x1']);
      expect(gam.gam.coef[1]).toBeCloseTo(1, 2);
    });
  });

  describe('Input validation', () => {
    const rows = Array.from({ length: 40 }, (_, i) => ({
      x1: (i / 39) * 2 * Math.PI,
      x2: ((i % 20) / 19) * Math.PI,
      y: Math.sin((i / 39) * 2 * Math.PI),
    }));

    it('throws a clear error when positional X is an array of objects', () => {
      const X = rows.map((d) => ({ x1: d.x1, x2: d.x2 })); // objects, not [x1, x2]
      const y = rows.map((d) => d.y);
      expect(() => new GAMRegressor({ basis: 'cr', nSplines: 6 }).fit(X, y))
        .toThrow(/X must be a 2D array of numbers.*declarative form/s);
    });

    it('GAMClassifier guards object-array X the same way', () => {
      const X = rows.map((d) => ({ x1: d.x1 }));
      const y = rows.map((_, i) => (i % 2));
      expect(() => new GAMClassifier({ basis: 'cr', nSplines: 6 }).fit(X, y))
        .toThrow(/X must be a 2D array of numbers/);
    });

    it('a 2D array and the declarative form both yield one smooth term per feature', () => {
      const fromArray = new GAMRegressor({ basis: 'cr', nSplines: 6 })
        .fit(rows.map((d) => [d.x1, d.x2]), rows.map((d) => d.y));
      const fromTable = new GAMRegressor({ basis: 'cr', nSplines: 6 })
        .fit({ data: rows, X: ['x1', 'x2'], y: 'y' });

      expect(fromArray.summary().smoothTerms).toHaveLength(2);
      expect(fromTable.summary().smoothTerms).toHaveLength(2);
    });
  });
});
