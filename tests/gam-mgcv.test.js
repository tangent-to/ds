// GAMRegressor and GAMClassifier against R's mgcv: gaussian, binomial and
// multinom gam() fits with "cr", "ps" and "bs" smooths, at fixed sp, with
// GCV.Cp (GCV / UBRE) and with REML. The fixture comes from
// tests_compare-to-R/gam_reference.R; each case has mgcv with its default
// controls ("default") and converged to the optimum of its own criterion
// ("tight", what ds is compared with).
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { GAMClassifier, GAMRegressor } from '../src/ml/index.js';
import { buildSmooth } from '../src/ml/splines.js';

const r = JSON.parse(readFileSync(new URL('./fixtures/gam-mgcv.json', import.meta.url), 'utf8'));
const rowsOf = (d) => {
  const keys = Object.keys(d);
  return d[keys[0]].map((_, i) => Object.fromEntries(keys.map((k) => [k, d[k][i]])));
};
const data = Object.fromEntries(Object.entries(r.data).map(([k, d]) => [k, rowsOf(d)]));
const newPoints = Object.fromEntries(Object.entries(r.newPoints).map(([k, d]) => [k, rowsOf(d)]));
const list = (v) => (v === null || v === undefined ? [] : Array.isArray(v) ? v : [v]);

function fitCase(spec) {
  const opts = { ...spec.ds };
  delete opts.X;
  delete opts.y;
  if (opts.linear) opts.linear = list(opts.linear);
  const Model = spec.family === 'gaussian' ? GAMRegressor : GAMClassifier;
  return new Model(opts).fit({ data: data[spec.data], X: list(spec.ds.X), y: spec.ds.y });
}

// |a - b| <= tol * max(|b|, floor) elementwise
const near = (actual, expected, tol, floor, label) => {
  const a = list(actual);
  const e = list(expected);
  expect(a.length, label).toBe(e.length);
  a.forEach((v, i) => {
    const bound = tol * Math.max(Math.abs(e[i]), typeof floor === 'function' ? floor(i) : floor);
    expect(Math.abs(v - e[i]), `${label}[${i}]: ${v} vs ${e[i]}`).toBeLessThanOrEqual(bound);
  });
};

// Linear predictors (and standard errors) at new points, from the design
function predictLink(model, spec) {
  const g = model.gam;
  const X = newPoints[spec.data].map((row) => list(spec.ds.X).map((c) => row[c]));
  const D = g._designMatrix(X);
  const p = D[0].length;
  const betas = spec.family === 'gaussian' ? [g.coef] : g.coef;
  const fit = [];
  const se = [];
  D.forEach((row) => {
    betas.forEach((b, k) => {
      fit.push(row.reduce((s, v, j) => s + v * b[j], 0));
      let v2 = 0;
      for (let i = 0; i < p; i++) for (let j = 0; j < p; j++) v2 += row[i] * g.covMatrix[k * p + i][k * p + j] * row[j];
      se.push(Math.sqrt(v2));
    });
  });
  return { fit, se };
}

// mgcv's multinom log-likelihood counts eta = 1 instead of 0 for the
// reference class, so its REML score is ds's minus the number of
// reference-class observations; nothing else depends on it.
const referenceCount = (spec) => data[spec.data].filter((row) => {
  const v = row[spec.ds.y];
  const classes = [...new Set(data[spec.data].map((d) => d[spec.ds.y]))].sort();
  return v === classes[0];
}).length;

// A smoothing parameter mgcv sends to its upper boundary (the smooth is
// penalized to its null space): ds stops at a large value too, and the
// fitted model agrees, but the value itself is not identified.
const BOUNDARY_SP = 1e8;

// Tolerances, relative: fixed (or no) smoothing parameters are a direct
// solve; estimated ones also carry the optimizers' tolerance.
const TOL = {
  fixed: { coef: 1e-8, fit: 1e-8, edf: 1e-8, stat: 1e-8, p: 1e-7, Vp: 1e-8, sp: 0, score: 1e-10 },
  estimated: { coef: 1e-6, fit: 1e-6, edf: 1e-6, stat: 1e-6, p: 1e-5, Vp: 1e-5, sp: 1e-6, score: 1e-9 },
};
// mgcv's edf1 of an unpenalized (fx = TRUE) smooth comes out a few ulp
// below the integer k - 1, so its testStat takes the fractional-rank branch
// (statistic off by ~1e-8) and Davies' integration (accuracy 2e-5); ds's is
// exact and takes the F (or chi-squared) test. The p-values agree to Davies'
// accuracy.
const DAVIES_ACC = 2e-5;
const UNPENALIZED_STAT = 1e-7;

describe('GAM matches mgcv at the optimum of its criterion', () => {
  for (const [name, spec] of Object.entries(r.fits)) {
    it(name, () => {
      const model = fitCase(spec);
      const g = model.gam;
      const R = spec.tight;
      const estimated = list(R.sp).length > 0 && !spec.ds.lambda;
      const tol = estimated ? TOL.estimated : TOL.fixed;
      const unpenalized = !spec.ds.lambda && !spec.ds.smoothMethod;
      const multi = spec.family === 'multinom';
      const coef = spec.family === 'gaussian' ? g.coef : g.coef.flat();
      const se = g.covMatrix.map((row, i) => Math.sqrt(row[i]));
      const seR = R.Vp.map((row, i) => Math.sqrt(row[i]));

      expect(g.coefNames).toEqual(R.coefNames);
      near(coef, R.coefficients, tol.coef, (i) => seR[i], 'coefficients');
      near(se, seR, tol.Vp, 0, 'se');
      R.Vp.forEach((row, i) => near(g.covMatrix[i], row, tol.Vp, (j) => seR[i] * seR[j], `Vp[${i}]`));
      near(g.inference.edf, R.edf, tol.edf, 1, 'edf');
      near(g.inference.edf1, R.edf1, tol.edf, 1, 'edf1');

      // fitted values: the linear predictor (mgcv's fitted() for multinom)
      const eta = multi ? g.linearPredictors.flat() : g.linearPredictors;
      const etaR = multi ? R.linearPredictors.flat() : R.linearPredictors;
      const etaScale = Math.sqrt(etaR.reduce((s, v) => s + v * v, 0) / etaR.length);
      near(eta, etaR, tol.fit, etaScale, 'linear predictors');
      if (!multi) near(g.fittedValues, R.fitted, tol.fit, etaScale, 'fitted');

      // smoothing parameters
      if (estimated) {
        list(R.sp).forEach((sp, i) => {
          if (sp > BOUNDARY_SP) expect(g.sp[i], `sp[${i}] at the boundary`).toBeGreaterThan(1e6);
          else expect(Math.abs(Math.log(g.sp[i] / sp)), `log sp[${i}]: ${g.sp[i]} vs ${sp}`).toBeLessThanOrEqual(tol.sp);
        });
        const score = multi ? g.criterion.score - referenceCount(spec) : g.criterion.score;
        near([score], [R.score], tol.score, 1, 'score');
      }

      // summary: smooth terms
      const st = g.inference.smooths;
      expect(st.map((s) => s.term)).toEqual(list(R.sTable.names));
      near(st.map((s) => s.edf), R.sTable.edf, tol.edf, 1, 'smooth edf');
      near(st.map((s) => s.refDf), R.sTable.refDf, tol.edf, 1, 'Ref.df');
      near(st.map((s) => s.statistic), R.sTable.stat, unpenalized ? UNPENALIZED_STAT : tol.stat, 0, 'F / Chi.sq');
      st.forEach((s, i) => {
        const pR = list(R.sTable.p)[i];
        const bound = unpenalized ? DAVIES_ACC : Math.max(tol.p * pR, 1e-14);
        expect(Math.abs(s.pValue - pR), `p-value ${s.term}: ${s.pValue} vs ${pR}`).toBeLessThanOrEqual(bound);
      });
      // summary: parametric terms
      const pt = g.inference.parametric;
      expect(pt.map((t) => t.term)).toEqual(list(R.pTable.names));
      near(pt.map((t) => t.estimate), R.pTable.estimate, tol.coef, (i) => list(R.pTable.se)[i], 'parametric estimates');
      near(pt.map((t) => t.se), R.pTable.se, tol.Vp, 0, 'parametric se');
      near(pt.map((t) => t.statistic), R.pTable.stat, tol.stat, 1, 'parametric t / z');
      near(pt.map((t) => t.pValue), R.pTable.p, tol.p, 1e-12, 'parametric p');

      // fit statistics
      if (spec.family === 'gaussian') near([g.scale], [R.scale], tol.fit, 0, 'scale');
      if (!multi) near([g.inference.rSqAdj], [R.rSqAdj], tol.fit, 1, 'R-sq.(adj)');
      near([g.inference.devExplained], [R.devExplained], tol.fit, 1, 'deviance explained');
      near([g.inference.deviance, g.inference.nullDeviance], [R.deviance, R.nullDeviance], tol.fit, 0, 'deviances');
      near([g.inference.residualDf], [R.residualDf], tol.edf, 1, 'residual df');

      // predictions at new points (some outside the data), with Vp standard errors
      const pr = predictLink(model, spec);
      const newFit = multi ? R.newFit.flat() : R.newFit;
      const newSe = multi ? R.newSe.flat() : R.newSe;
      near(pr.fit, newFit, tol.fit, (i) => newSe[i], 'predicted');
      near(pr.se, newSe, tol.Vp, 0, 'predicted se');
      if (spec.family === 'gaussian') {
        const band = model.predictWithInterval({ data: newPoints[spec.data], X: list(spec.ds.X) });
        near(band.map((b) => b.fitted), newFit, tol.fit, (i) => newSe[i], 'predictWithInterval fitted');
        near(band.map((b) => b.se), newSe, tol.Vp, 0, 'predictWithInterval se');
        band.forEach((b, i) => near([b.upper - b.fitted], [1.959963984540054 * newSe[i]], tol.Vp, 0, 'band'));
      }
    });
  }
});

describe('GAM is near mgcv with its default controls', () => {
  for (const [name, spec] of Object.entries(r.fits)) {
    if (!list(spec.default.sp).length || spec.ds.lambda) continue;
    it(name, () => {
      const g = fitCase(spec).gam;
      const R = spec.default;
      const coef = spec.family === 'gaussian' ? g.coef : g.coef.flat();
      const seR = R.Vp.map((row, i) => Math.sqrt(row[i]));
      near(coef, R.coefficients, 2e-3, (i) => seR[i], 'coefficients');
      near(g.inference.smooths.map((s) => s.edf), R.sTable.edf, 1e-3, 1, 'smooth edf');
      near(g.inference.smooths.map((s) => s.pValue), R.sTable.p, 1e-3, 1e-6, 'smooth p');
      list(R.sp).forEach((sp, i) => {
        if (list(spec.tight.sp)[i] < BOUNDARY_SP) {
          expect(Math.abs(Math.log(g.sp[i] / sp)), `sp[${i}]`).toBeLessThanOrEqual(1e-3);
        }
      });
    });
  }
});

describe('smooth bases match mgcv smoothCon (constraint absorbed, penalty scaled)', () => {
  const specs = {
    cr: { basis: 'cr', k: 9 },
    cr_penguins: { basis: 'cr', k: 10 },
    ps: { basis: 'ps', k: 9 },
    ps_m3: { basis: 'ps', k: 11, penaltyOrder: 3 },
    bs: { basis: 'bs', k: 9 },
    bs_m1: { basis: 'bs', k: 7, penaltyOrder: 1 },
  };
  const maxAbs = (A) => Math.max(...A.flat().map(Math.abs));
  for (const [name, b] of Object.entries(r.bases)) {
    it(name, () => {
      const x = data[b.data].map((row) => row[b.term]);
      const sm = buildSmooth(x, { ...specs[name], name: b.term });
      const check = (A, B, label) => {
        const scale = maxAbs(B);
        A.forEach((row, i) => row.forEach((v, j) => {
          expect(Math.abs(v - B[i][j]), `${label}[${i}][${j}]`).toBeLessThanOrEqual(1e-12 * scale);
        }));
      };
      check(sm.X, b.X, 'X');
      check(sm.S, b.S, 'S');
      check(sm.design(b.newX), b.P, 'predict');
      expect(sm.rank).toBe(b.rank);
    });
  }
});

describe('GAM inference on the reported example', () => {
  // x = i/10, y = sin(x) + noise: an unpenalized 4-function smooth has edf 3
  // (k minus the centring constraint), and its p-value depends on the data
  const fitSine = (sd, opts) => {
    const X = [];
    const y = [];
    let s = 1;
    const noise = () => {
      // Box-Muller on a small LCG, deterministic
      s = (s * 16807) % 2147483647;
      const u1 = s / 2147483647;
      s = (s * 16807) % 2147483647;
      const u2 = s / 2147483647;
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };
    for (let i = 0; i < 100; i++) {
      X.push([i / 10]);
      y.push(Math.sin(i / 10) + sd * noise());
    }
    return new GAMRegressor(opts).fit(X, y).gam;
  };

  it('unpenalized smooth: edf k - 1, p-value falls with the signal', () => {
    const a = fitSine(0.3, {});
    const b = fitSine(3, {});
    expect(a.smoothEDFs[0]).toBeCloseTo(3, 10);
    expect(b.smoothEDFs[0]).toBeCloseTo(3, 10);
    expect(a.smoothPValues[0]).toBeLessThan(1e-4);
    expect(b.smoothPValues[0]).toBeGreaterThan(a.smoothPValues[0] * 100);
  });

  it('GCV adapts edf to the noise', () => {
    const a = fitSine(0.3, { nSplines: 10, smoothMethod: 'GCV' });
    const b = fitSine(3, { nSplines: 10, smoothMethod: 'GCV' });
    expect(a.smoothEDFs[0]).toBeGreaterThan(4);
    expect(b.smoothEDFs[0]).toBeLessThan(a.smoothEDFs[0]);
    expect(a.smoothPValues[0]).toBeLessThan(1e-10);
  });
});
