/**
 * Linear and generalized linear mixed models, as lme4's lmer and glmer.
 *
 * The model is y ~ X beta + Z b (+ offset), b = Lambda(theta) u, u ~ N(0, s^2 I),
 * where Lambda is block diagonal with one lower-triangular block per level of
 * each random-effects term (Bates, Maechler, Bolker & Walker 2015, "Fitting
 * linear mixed-effects models using lme4", J. Stat. Softw. 67(1)).
 *
 * - gaussian, identity link (lmer): theta minimizes the profiled deviance, or
 *   the profiled REML criterion; beta, s and u follow from the penalized
 *   least-squares solution at theta.
 * - binomial and poisson (glmer, Laplace approximation, nAGQ = 1): as glmer,
 *   a first stage optimizes theta with beta inside the penalized iteratively
 *   reweighted least squares (PIRLS); the second optimizes the Laplace
 *   deviance over (theta, beta) with u at its conditional mode. Standard errors
 *   come from the Hessian of that deviance, as lme4's vcov for GLMMs.
 *
 * Matrices are dense (Float64Array); the Cholesky factor of the random-effects
 * system works within its envelope, so a single grouping factor costs O(q k^2).
 * Terms are ordered by decreasing number of levels, as lme4 orders them.
 */

import { nelderMead } from '@tangent.to/opt';
import { createFamily } from './families.js';

const INTERCEPT = '(Intercept)';

// ============================================================================
// Random-effects terms
// ============================================================================

function isMissing(v) {
  return v === null || v === undefined || (typeof v === 'number' && Number.isNaN(v));
}

/**
 * Normalize a random-effects specification to lme4-style terms.
 *
 * Accepts the formula form `{ bars: [{ group, groups, names, columns }] }`
 * (one bar per `(terms | group)`, `columns[c][i]` the value of term c on row
 * i), or the older `{ intercept: groups, slopes: { name: { groups, values } } }`,
 * read as independent terms `(1 | g)` and `(0 + name | g)`.
 *
 * @param {number} n - Number of rows
 * @param {Object} randomEffects - Specification
 * @returns {Array<Object>} Terms `{ group, names, groups }` with per-row
 *   `groups` and `columns`
 */
export function normalizeRandomEffects(n, randomEffects) {
  if (!randomEffects) throw new Error('No random effects specified');
  if (Array.isArray(randomEffects.bars) && randomEffects.bars.length > 0) {
    return randomEffects.bars.map((bar) => ({
      group: bar.group,
      names: [...bar.names],
      groups: bar.groups,
      columns: bar.columns,
    }));
  }
  const bars = [];
  const label = randomEffects.group || 'group';
  if (randomEffects.intercept) {
    bars.push({
      group: label,
      names: [INTERCEPT],
      groups: randomEffects.intercept,
      columns: [new Array(n).fill(1)],
    });
  }
  for (const [name, spec] of Object.entries(randomEffects.slopes || {})) {
    bars.push({ group: label, names: [name], groups: spec.groups, columns: [spec.values] });
  }
  if (bars.length === 0) {
    throw new Error(
      'No random effects specified. randomEffects must have either ' +
        '{ intercept: [...groups] } or { slopes: {...} }',
    );
  }
  return bars;
}

/** Levels in order of first appearance, and each row's level index */
function factorize(groups, n, label) {
  const levels = [];
  const map = new Map();
  const index = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const g = groups[i];
    if (isMissing(g)) throw new Error(`Grouping factor ${label} has a missing value on row ${i}`);
    const key = String(g);
    let j = map.get(key);
    if (j === undefined) {
      j = levels.length;
      levels.push(key);
      map.set(key, j);
    }
    index[i] = j;
  }
  return { levels, index };
}

/**
 * Build the random-effects structure: terms ordered as lme4 orders them
 * (decreasing number of levels), Z's column layout, and the envelope of
 * Z'WZ's Cholesky factor.
 */
function buildStructure(n, bars, family) {
  const terms = bars.map((bar, original) => {
    const k = bar.names.length;
    if (bar.columns.length !== k) throw new Error(`Random-effects term for ${bar.group} has ${k} names but ${bar.columns.length} columns`);
    const { levels, index } = factorize(bar.groups, n, bar.group);
    const columns = bar.columns.map((col, c) => {
      const out = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const v = col[i];
        if (typeof v !== 'number' || !Number.isFinite(v)) {
          throw new Error(
            `Random-effects term ${bar.names[c]} | ${bar.group} needs finite numeric values; row ${i} has ${v}`,
          );
        }
        out[i] = v;
      }
      return out;
    });
    const label = `(${bar.names.join(' + ')} | ${bar.group})`;
    // lme4's checks (lmerControl/glmerControl defaults that stop the fit)
    if (levels.length < 2) {
      throw new Error(`Grouping factor ${bar.group} has ${levels.length} level; lme4 needs more than one sampled level`);
    }
    if (family === 'gaussian') {
      if (levels.length >= n) {
        throw new Error(
          `Grouping factor ${bar.group} has ${levels.length} levels for ${n} observations; ` +
            'a gaussian mixed model needs fewer levels than observations (as lmer)',
        );
      }
      if (levels.length * k >= n) {
        throw new Error(
          `Term ${label} has ${levels.length * k} random effects for ${n} observations; ` +
            'the random effects and the residual variance would not be identifiable (as lmer)',
        );
      }
    }
    return { group: bar.group, names: bar.names, k, levels, index, columns, original, label };
  });
  // Stable sort by decreasing number of levels
  terms.sort((a, b) => b.levels.length - a.levels.length || a.original - b.original);

  let offset = 0;
  let thetaOffset = 0;
  for (const t of terms) {
    t.offset = offset;
    t.thetaOffset = thetaOffset;
    t.nTheta = (t.k * (t.k + 1)) / 2;
    offset += t.levels.length * t.k;
    thetaOffset += t.nTheta;
  }
  const q = offset;
  const nTheta = thetaOffset;
  const m = terms.reduce((s, t) => s + t.k, 0); // nonzeros per row of Z

  // Column index of each nonzero of Z, row by row
  const zCol = new Int32Array(n * m);
  for (let i = 0; i < n; i++) {
    let pos = i * m;
    for (const t of terms) {
      const base = t.offset + t.index[i] * t.k;
      for (let c = 0; c < t.k; c++) zCol[pos++] = base + c;
    }
  }

  // Envelope: first structurally nonzero column of each row of Z'WZ + I
  const first = new Int32Array(q);
  for (let j = 0; j < q; j++) first[j] = j;
  for (let i = 0; i < n; i++) {
    const row = i * m;
    for (let a = 0; a < m; a++) {
      for (let b = 0; b < m; b++) {
        const ca = zCol[row + a];
        const cb = zCol[row + b];
        if (cb < ca && cb < first[ca]) first[ca] = cb;
      }
    }
  }

  return { terms, q, nTheta, m, zCol, first };
}

/** Lower-triangular block of one term from theta (column-major, as lme4) */
function termBlock(theta, t) {
  const T = new Float64Array(t.k * t.k);
  let pos = t.thetaOffset;
  for (let c = 0; c < t.k; c++) {
    for (let r = c; r < t.k; r++) T[r * t.k + c] = theta[pos++];
  }
  return T;
}

/** Nonzero values of Z Lambda(theta), row by row (same pattern as Z) */
function zLambda(theta, S, n) {
  const vals = new Float64Array(n * S.m);
  const blocks = S.terms.map((t) => termBlock(theta, t));
  for (let i = 0; i < n; i++) {
    let pos = i * S.m;
    S.terms.forEach((t, ti) => {
      const T = blocks[ti];
      const k = t.k;
      for (let c = 0; c < k; c++) {
        let s = 0;
        for (let r = c; r < k; r++) s += t.columns[r][i] * T[r * k + c];
        vals[pos + c] = s;
      }
      pos += k;
    });
  }
  return vals;
}

// ============================================================================
// Dense linear algebra on Float64Array
// ============================================================================

/** In-place envelope Cholesky of the lower triangle of A (q x q). Returns false if not PD. */
function choleskyEnvelope(A, q, first) {
  for (let i = 0; i < q; i++) {
    const fi = first[i];
    const ri = i * q;
    for (let j = fi; j <= i; j++) {
      const rj = j * q;
      let s = A[ri + j];
      const k0 = Math.max(fi, first[j]);
      for (let k = k0; k < j; k++) s -= A[ri + k] * A[rj + k];
      if (j < i) {
        A[ri + j] = s / A[rj + j];
      } else {
        if (!(s > 0)) return false;
        A[ri + i] = Math.sqrt(s);
      }
    }
  }
  return true;
}

/** Solve L x = b in place (L from choleskyEnvelope) */
function forwardSolve(L, q, first, b) {
  for (let i = 0; i < q; i++) {
    const ri = i * q;
    let s = b[i];
    for (let k = first[i]; k < i; k++) s -= L[ri + k] * b[k];
    b[i] = s / L[ri + i];
  }
  return b;
}

/** Solve L' x = b in place */
function backSolve(L, q, first, b) {
  for (let i = q - 1; i >= 0; i--) {
    const ri = i * q;
    const xi = b[i] / L[ri + i];
    b[i] = xi;
    for (let k = first[i]; k < i; k++) b[k] -= L[ri + k] * xi;
  }
  return b;
}

function denseFirst(p) {
  return new Int32Array(p); // all zeros: full lower triangle
}

/** Inverse of L L' from a dense lower Cholesky factor (p x p) */
function cholInverse(L, p) {
  const first = denseFirst(p);
  const inv = Array.from({ length: p }, () => new Array(p).fill(0));
  for (let j = 0; j < p; j++) {
    const e = new Float64Array(p);
    e[j] = 1;
    forwardSolve(L, p, first, e);
    backSolve(L, p, first, e);
    for (let i = 0; i < p; i++) inv[i][j] = e[i];
  }
  return inv;
}

/** Inverse of a symmetric matrix by Gauss-Jordan with partial pivoting; null if singular */
function invertSymmetric(H) {
  const d = H.length;
  const a = H.map((row, i) => [...row, ...Array.from({ length: d }, (_, j) => (i === j ? 1 : 0))]);
  for (let c = 0; c < d; c++) {
    let piv = c;
    for (let r = c + 1; r < d; r++) if (Math.abs(a[r][c]) > Math.abs(a[piv][c])) piv = r;
    if (!(Math.abs(a[piv][c]) > 0)) return null;
    [a[c], a[piv]] = [a[piv], a[c]];
    const pv = a[c][c];
    for (let j = 0; j < 2 * d; j++) a[c][j] /= pv;
    for (let r = 0; r < d; r++) {
      if (r === c) continue;
      const f = a[r][c];
      if (f === 0) continue;
      for (let j = 0; j < 2 * d; j++) a[r][j] -= f * a[c][j];
    }
  }
  return a.map((row) => row.slice(d));
}

// ============================================================================
// Penalized least squares at theta
// ============================================================================

/**
 * Solve the penalized weighted least-squares problem
 *   min ||W^1/2 (r - X beta - Z Lambda u)||^2 + ||u||^2
 * for beta and u (fixedBeta given: u only).
 */
function pls(ctx, zl, w, r, fixedBeta = null) {
  const { n, p, X, S } = ctx;
  const { q, m, zCol, first } = S;
  const A = new Float64Array(q * q);
  for (let j = 0; j < q; j++) A[j * q + j] = 1;
  const ZWr = new Float64Array(q);
  const ZWX = fixedBeta ? null : new Float64Array(q * p);
  const XWX = fixedBeta ? null : new Float64Array(p * p);
  const XWr = fixedBeta ? null : new Float64Array(p);
  for (let i = 0; i < n; i++) {
    const wi = w[i];
    if (wi === 0) continue;
    const row = i * m;
    const xi = X[i];
    for (let a = 0; a < m; a++) {
      const ca = zCol[row + a];
      const va = wi * zl[row + a];
      if (va === 0) continue;
      ZWr[ca] += va * r[i];
      for (let b = 0; b < m; b++) {
        const cb = zCol[row + b];
        if (cb <= ca) A[ca * q + cb] += va * zl[row + b];
      }
      if (!fixedBeta) for (let j = 0; j < p; j++) ZWX[ca * p + j] += va * xi[j];
    }
    if (!fixedBeta) {
      for (let j = 0; j < p; j++) {
        const wx = wi * xi[j];
        XWr[j] += wx * r[i];
        for (let l = 0; l <= j; l++) XWX[j * p + l] += wx * xi[l];
      }
    }
  }
  if (!choleskyEnvelope(A, q, first)) return null;
  let ldL2 = 0;
  for (let j = 0; j < q; j++) ldL2 += 2 * Math.log(A[j * q + j]);

  const cu = forwardSolve(A, q, first, ZWr);
  if (fixedBeta) {
    const u = backSolve(A, q, first, cu);
    return { u, beta: fixedBeta, ldL2, L: A };
  }

  // RZX = L^-1 Lambda'Z'WX, column by column
  const RZX = new Float64Array(q * p);
  const col = new Float64Array(q);
  for (let j = 0; j < p; j++) {
    for (let a = 0; a < q; a++) col[a] = ZWX[a * p + j];
    forwardSolve(A, q, first, col);
    for (let a = 0; a < q; a++) RZX[a * p + j] = col[a];
  }
  // RX'RX = X'WX - RZX'RZX (lower Cholesky LX)
  const LX = new Float64Array(p * p);
  for (let j = 0; j < p; j++) {
    for (let l = 0; l <= j; l++) {
      let s = XWX[j * p + l];
      for (let a = 0; a < q; a++) s -= RZX[a * p + j] * RZX[a * p + l];
      LX[j * p + l] = s;
    }
  }
  const pFirst = denseFirst(p);
  if (!choleskyEnvelope(LX, p, pFirst)) return null;
  let ldRX2 = 0;
  for (let j = 0; j < p; j++) ldRX2 += 2 * Math.log(LX[j * p + j]);

  const beta = new Float64Array(p);
  for (let j = 0; j < p; j++) {
    let s = XWr[j];
    for (let a = 0; a < q; a++) s -= RZX[a * p + j] * cu[a];
    beta[j] = s;
  }
  forwardSolve(LX, p, pFirst, beta);
  backSolve(LX, p, pFirst, beta);

  const u = new Float64Array(q);
  for (let a = 0; a < q; a++) {
    let s = cu[a];
    for (let j = 0; j < p; j++) s -= RZX[a * p + j] * beta[j];
    u[a] = s;
  }
  backSolve(A, q, first, u);
  return { u, beta, ldL2, ldRX2, LX, L: A };
}

/** Z Lambda u, per row */
function zlTimes(zl, S, n, u) {
  const out = new Float64Array(n);
  const { m, zCol } = S;
  for (let i = 0; i < n; i++) {
    let s = 0;
    const row = i * m;
    for (let a = 0; a < m; a++) s += zl[row + a] * u[zCol[row + a]];
    out[i] = s;
  }
  return out;
}

function xTimes(X, beta) {
  return X.map((row) => {
    let s = 0;
    for (let j = 0; j < row.length; j++) s += row[j] * beta[j];
    return s;
  });
}

function sumSquares(u) {
  let s = 0;
  for (let i = 0; i < u.length; i++) s += u[i] * u[i];
  return s;
}

// ============================================================================
// Objectives
// ============================================================================

/** Profiled deviance (ML) or REML criterion of a gaussian mixed model at theta */
function lmmObjective(ctx, theta, REML) {
  const { n, p, y, w, offset, ldW, X, S } = ctx;
  const zl = zLambda(theta, S, n);
  const r = new Float64Array(n);
  for (let i = 0; i < n; i++) r[i] = y[i] - offset[i];
  const sol = pls(ctx, zl, w, r);
  if (!sol) return { value: Infinity };
  const xb = xTimes(X, sol.beta);
  const zu = zlTimes(zl, S, n, sol.u);
  let wrss = 0;
  for (let i = 0; i < n; i++) {
    const e = r[i] - xb[i] - zu[i];
    wrss += w[i] * e * e;
  }
  const ussq = sumSquares(sol.u);
  const pwrss = wrss + ussq;
  const df = REML ? n - p : n;
  const value = sol.ldL2 - ldW + (REML ? sol.ldRX2 : 0) + df * (1 + Math.log((2 * Math.PI * pwrss) / df));
  return { value, sol, zl, pwrss, wrss, ussq, xb, zu };
}

/** Working weights and response at eta */
function working(ctx, eta, mu) {
  const { n, y, w, family } = ctx;
  const muEta = family.link.mu_eta(eta);
  const v = family.variance(mu);
  const W = new Float64Array(n);
  const resid = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const d = muEta[i];
    W[i] = (w[i] * d * d) / v[i];
    resid[i] = (y[i] - mu[i]) / d;
  }
  return { W, resid };
}

function devianceAt(ctx, eta) {
  const mu = ctx.family.link.linkinv(Array.from(eta));
  return { mu, dev: ctx.family.deviance(ctx.y, mu, ctx.w) };
}

const PIRLS_MAX = 200;

/**
 * PIRLS at theta. With beta given (Laplace stage), iterates on u; without
 * (first stage, nAGQ = 0), on beta and u together. Returns the Laplace
 * deviance sum(devResid) + ||u||^2 + log|L|^2 at the conditional mode.
 */
function pirls(ctx, theta, beta, start) {
  const { n, X, S, offset } = ctx;
  const zl = zLambda(theta, S, n);
  let b = beta ? Float64Array.from(beta) : Float64Array.from(start.beta);
  let u = start.u ? Float64Array.from(start.u) : new Float64Array(S.q);
  const etaOf = (bb, uu) => {
    const xb = xTimes(X, bb);
    const zu = zlTimes(zl, S, n, uu);
    const eta = new Float64Array(n);
    for (let i = 0; i < n; i++) eta[i] = offset[i] + xb[i] + zu[i];
    return eta;
  };
  let eta = etaOf(b, u);
  let { mu, dev } = devianceAt(ctx, eta);
  let pdev = dev + sumSquares(u);
  let converged = false;
  for (let it = 0; it < PIRLS_MAX; it++) {
    const { W, resid } = working(ctx, Array.from(eta), mu);
    const xb = xTimes(X, b);
    const zu = zlTimes(zl, S, n, u);
    const z = new Float64Array(n);
    for (let i = 0; i < n; i++) z[i] = (beta ? zu[i] : xb[i] + zu[i]) + resid[i];
    const sol = pls(ctx, zl, W, z, beta ? b : null);
    if (!sol) return { value: Infinity };
    const bNew = beta ? b : sol.beta;
    const uNew = sol.u;
    // Step halving on the penalized deviance
    let t = 1;
    let bTry = bNew;
    let uTry = uNew;
    let etaTry;
    let evalTry;
    let pdevTry;
    for (let h = 0; h < 40; h++) {
      if (t < 1) {
        bTry = beta ? b : b.map((v, j) => v + t * (bNew[j] - v));
        uTry = u.map((v, j) => v + t * (uNew[j] - v));
      }
      etaTry = etaOf(bTry, uTry);
      evalTry = devianceAt(ctx, etaTry);
      pdevTry = evalTry.dev + sumSquares(uTry);
      if (Number.isFinite(pdevTry) && pdevTry <= pdev + 1e-10 * (1 + Math.abs(pdev))) break;
      t /= 2;
    }
    const change = pdev - pdevTry;
    b = Float64Array.from(bTry);
    u = Float64Array.from(uTry);
    eta = etaTry;
    mu = evalTry.mu;
    dev = evalTry.dev;
    pdev = pdevTry;
    if (Math.abs(change) < 1e-13 * (1 + Math.abs(pdev))) {
      converged = true;
      break;
    }
  }
  // log|L|^2 with the weights at the mode
  const { W } = working(ctx, Array.from(eta), mu);
  const sol = pls(ctx, zl, W, new Float64Array(n), beta ? b : null);
  if (!sol) return { value: Infinity };
  return {
    value: pdev + sol.ldL2,
    beta: b,
    u,
    mu,
    eta,
    dev,
    ussq: sumSquares(u),
    ldL2: sol.ldL2,
    zl,
    W,
    converged,
  };
}

// ============================================================================
// Optimization
// ============================================================================

/**
 * Step sizes from each parameter's curvature: a second difference over
 * 1e-3 max(1, |x|) gives the scale sqrt(2 / f''), about the parameter's
 * conditional standard error when f is a deviance.
 */
function curvatureScales(f, x, fx) {
  return x.map((v, i) => {
    const h = 1e-3 * Math.max(1, Math.abs(v));
    const z = x.slice();
    z[i] = v + h;
    const fp = f(z);
    z[i] = v - h;
    const fm = f(z);
    const d2 = (fp - 2 * fx + fm) / (h * h);
    return d2 > 0 && Number.isFinite(d2) ? Math.sqrt(2 / d2) : Math.max(1, Math.abs(v));
  });
}

/** Gradient and Hessian by central differences with steps h */
function centralDerivatives(f, x, fx, h) {
  const d = x.length;
  const g = new Array(d);
  const H = Array.from({ length: d }, () => new Array(d).fill(0));
  const at = (changes) => {
    const z = x.slice();
    for (const [i, v] of changes) z[i] += v;
    return f(z);
  };
  for (let j = 0; j < d; j++) {
    const fp = at([[j, h[j]]]);
    const fm = at([[j, -h[j]]]);
    g[j] = (fp - fm) / (2 * h[j]);
    H[j][j] = (fp - 2 * fx + fm) / (h[j] * h[j]);
  }
  for (let j = 0; j < d; j++) {
    for (let i = 0; i < j; i++) {
      const v = (at([[i, h[i]], [j, h[j]]]) - at([[i, h[i]], [j, -h[j]]]) -
        at([[i, -h[i]], [j, h[j]]]) + at([[i, -h[i]], [j, -h[j]]])) / (4 * h[i] * h[j]);
      H[i][j] = v;
      H[j][i] = v;
    }
  }
  return { g, H };
}

/**
 * Hessian by central differences with Richardson extrapolation (steps h and
 * 2h, error O(h^4)); steps are 1% of each parameter's curvature scale, which
 * keeps rounding error near 1e-8 relative where lme4's fixed step of 1e-4
 * can lose three or four digits.
 */
function accurateHessian(f, x, fx) {
  const h = curvatureScales(f, x, fx).map((s) => 0.01 * s);
  const H1 = centralDerivatives(f, x, fx, h).H;
  const H2 = centralDerivatives(f, x, fx, h.map((v) => 2 * v)).H;
  return H1.map((row, i) => row.map((v, j) => (4 * v - H2[i][j]) / 3));
}

/** Solve (H + lambda I) d = -g by Cholesky; null if not positive definite */
function newtonStep(H, g, lambda) {
  const d = g.length;
  const L = new Float64Array(d * d);
  for (let i = 0; i < d; i++) {
    for (let j = 0; j <= i; j++) L[i * d + j] = H[i][j] + (i === j ? lambda : 0);
  }
  const first = denseFirst(d);
  if (!choleskyEnvelope(L, d, first)) return null;
  const step = Float64Array.from(g, (v) => -v);
  forwardSolve(L, d, first, step);
  backSolve(L, d, first, step);
  return Array.from(step);
}

/**
 * Minimize a smooth function: Nelder-Mead from x0, then damped Newton steps
 * on finite-difference derivatives until the predicted decrease is below
 * `fTol`.
 */
function minimizeSmooth(f, x0, { maxNewton = 100, fTol = 1e-8 } = {}) {
  const nm = nelderMead(f, x0, {
    maxIter: 2000 * x0.length,
    fTol: 1e-10,
    xTol: 1e-9,
    nonZeroDelta: 1.2,
    zeroDelta: 0.1,
  });
  let x = Array.from(nm.x);
  let fx = f(x);
  let converged = false;
  let iterations = 0;
  const steps = curvatureScales(f, x, fx).map((s) => 0.01 * s);
  for (; iterations < maxNewton; iterations++) {
    const { g, H } = centralDerivatives(f, x, fx, steps);
    let lambda = 0;
    let step = null;
    for (let tries = 0; tries < 30 && !step; tries++) {
      step = newtonStep(H, g, lambda);
      if (!step) lambda = lambda === 0 ? 1e-8 * (1 + Math.max(...H.map((r, i) => Math.abs(r[i])))) : lambda * 10;
    }
    if (!step) break;
    const predicted = -g.reduce((s, gi, i) => s + gi * step[i], 0);
    if (predicted < fTol) {
      converged = true;
      break;
    }
    let t = 1;
    let accepted = false;
    for (let h = 0; h < 40; h++) {
      const xt = x.map((v, i) => v + t * step[i]);
      const ft = f(xt);
      if (Number.isFinite(ft) && ft <= fx - 1e-4 * t * predicted) {
        accepted = ft < fx;
        x = xt;
        fx = ft;
        break;
      }
      t /= 2;
    }
    if (!accepted) {
      // No decrease beyond rounding: x is at the optimum to working precision
      // (the remaining predicted decrease is finite-difference error)
      converged = predicted < 1e-6 * (1 + Math.abs(fx));
      break;
    }
  }
  return { x, fx, converged, iterations, nmIterations: nm.iterations };
}

/** Flip columns of each term's block so its diagonal is non-negative */
function canonicalTheta(theta, S) {
  const out = theta.slice();
  for (const t of S.terms) {
    let pos = t.thetaOffset;
    for (let c = 0; c < t.k; c++) {
      const len = t.k - c;
      if (out[pos] < 0) for (let r = 0; r < len; r++) out[pos + r] = -out[pos + r];
      pos += len;
    }
  }
  return out;
}

function initialTheta(S) {
  const theta = [];
  for (const t of S.terms) {
    for (let c = 0; c < t.k; c++) for (let r = c; r < t.k; r++) theta.push(r === c ? 1 : 0);
  }
  return theta;
}

// ============================================================================
// Fit
// ============================================================================

const SUPPORTED = new Set(['gaussian', 'binomial', 'poisson']);

/**
 * Fit a linear or generalized linear mixed model, as lme4's lmer (gaussian,
 * identity link; REML by default) and glmer (binomial and poisson; Laplace
 * approximation).
 *
 * @param {Array<Array<number>>} X - Fixed-effects design (n x p), without intercept column if `intercept`
 * @param {Array<number>} y - Response (proportions for binomial with `weights` as trials)
 * @param {Object} randomEffects - Random-effects specification (see normalizeRandomEffects)
 * @param {Object} [options]
 * @param {string} [options.family='gaussian'] - 'gaussian', 'binomial' or 'poisson'
 * @param {string} [options.link] - Link (gaussian: identity only)
 * @param {boolean} [options.REML] - gaussian only; default true, as lmer
 * @param {Array<number>} [options.weights] - Prior weights (precision for gaussian, trials for binomial)
 * @param {Array<number>} [options.offset] - Offset on the linear predictor
 * @param {boolean} [options.intercept=true] - Add an intercept column
 * @param {number} [options.maxIter=100] - Maximum Newton iterations of the final optimization
 * @returns {Object} Fitted model
 */
export function fitMixed(X, y, randomEffects, options = {}) {
  const {
    family: familyName = 'gaussian',
    link = null,
    weights = null,
    offset = null,
    intercept = true,
    maxIter = 100,
    REML: REMLopt = null,
    regularization = null,
  } = options;

  const fam = String(familyName).toLowerCase();
  if (!SUPPORTED.has(fam)) {
    throw new Error(
      `Random effects are fitted for the gaussian, binomial and poisson families (as lme4's lmer and glmer); ` +
        `family '${familyName}' is not supported`,
    );
  }
  const family = createFamily({ family: fam, link });
  if (fam === 'gaussian' && family.link.name !== 'identity') {
    throw new Error(`A gaussian mixed model needs the identity link (as lmer); link '${family.link.name}' is not supported`);
  }
  if (regularization) throw new Error('Regularization is not supported with random effects');
  if (REMLopt && fam !== 'gaussian') {
    throw new Error('REML is defined for gaussian mixed models only; glmer fits binomial and poisson models by maximum likelihood');
  }
  const REML = fam === 'gaussian' ? REMLopt !== false : false;

  const n = X.length;
  const Xmat = X.map((row) => {
    const r = Array.isArray(row) ? row : [row];
    return intercept ? [1, ...r] : [...r];
  });
  const p = Xmat[0].length;
  for (let i = 0; i < n; i++) {
    if (!Xmat[i].every((v) => typeof v === 'number' && Number.isFinite(v))) {
      throw new Error(`Fixed-effects design has a non-numeric or missing value on row ${i}`);
    }
    if (typeof y[i] !== 'number' || !Number.isFinite(y[i])) throw new Error(`Response is missing or non-numeric on row ${i}`);
  }
  const w = Float64Array.from(weights || new Array(n).fill(1));
  const off = Float64Array.from(offset || new Array(n).fill(0));
  if (w.some((v) => !(v >= 0) || !Number.isFinite(v))) throw new Error('Weights must be finite and non-negative');

  const bars = normalizeRandomEffects(n, randomEffects);
  const S = buildStructure(n, bars, fam);
  let ldW = 0;
  for (let i = 0; i < n; i++) if (w[i] > 0) ldW += Math.log(w[i]);
  const ctx = { n, p, X: Xmat, y: Float64Array.from(y), w, offset: off, ldW, S, family };

  const result = fam === 'gaussian'
    ? fitLMM(ctx, REML, maxIter)
    : fitGLMMLaplace(ctx, maxIter);
  return assemble(ctx, result, { REML, intercept, family });
}

function fitLMM(ctx, REML, maxIter) {
  const { p, n } = ctx;
  // Rank check on X (lme4 drops columns; ds refuses)
  const probe = lmmObjective(ctx, initialTheta(ctx.S), REML);
  if (!probe.sol) throw new Error('The fixed-effects design is rank deficient');
  const f = (theta) => lmmObjective(ctx, theta, REML).value;
  const opt = minimizeSmooth(f, initialTheta(ctx.S), { maxNewton: maxIter });
  const theta = canonicalTheta(opt.x, ctx.S);
  const fit = lmmObjective(ctx, theta, REML);
  const sigma2 = fit.pwrss / (REML ? n - p : n);
  const unsc = cholInverse(fit.sol.LX, p);
  const vcov = unsc.map((row) => row.map((v) => sigma2 * v));
  const fitted = new Array(n);
  for (let i = 0; i < n; i++) fitted[i] = ctx.offset[i] + fit.xb[i] + fit.zu[i];
  return {
    theta,
    beta: Array.from(fit.sol.beta),
    u: fit.sol.u,
    sigma: Math.sqrt(sigma2),
    vcov,
    criterion: fit.value,
    logLik: -fit.value / 2,
    fitted,
    eta: fitted,
    converged: opt.converged,
    iterations: opt.iterations,
    nmIterations: opt.nmIterations,
  };
}

function fitGLMMLaplace(ctx, maxIter) {
  const { S, p, n, family } = ctx;
  const nTheta = S.nTheta;

  // Starting beta: the GLM fit, by IRLS with the same family
  let beta = glmStart(ctx);
  let state = { beta, u: new Float64Array(S.q) };

  // Stage 1 (nAGQ = 0): theta, with beta inside PIRLS
  const stage1 = (theta) => {
    const r = pirls(ctx, theta, null, state);
    if (Number.isFinite(r.value)) state = { beta: r.beta, u: r.u };
    return r.value;
  };
  const s1 = nelderMead(stage1, initialTheta(S), {
    maxIter: 1000 * nTheta,
    fTol: 1e-8,
    xTol: 1e-7,
    nonZeroDelta: 1.2,
    zeroDelta: 0.1,
  });
  const theta1 = Array.from(s1.x);
  const r1 = pirls(ctx, theta1, null, state);
  if (!Number.isFinite(r1.value)) throw new Error('PIRLS failed at the first-stage estimates');
  beta = Array.from(r1.beta);
  let uStart = r1.u;

  // Stage 2 (Laplace): (theta, beta) with u at its conditional mode
  const laplace = (par) => {
    const r = pirls(ctx, par.slice(0, nTheta), par.slice(nTheta), { u: uStart });
    return r.value;
  };
  const opt = minimizeSmooth(laplace, [...theta1, ...beta], { maxNewton: maxIter });
  const par = [...canonicalTheta(opt.x.slice(0, nTheta), S), ...opt.x.slice(nTheta)];
  const fit = pirls(ctx, par.slice(0, nTheta), par.slice(nTheta), { u: uStart });
  uStart = fit.u;

  // Covariance of beta as lme4's vcov for GLMMs: the beta block of 2 H^-1,
  // H the Hessian of the Laplace deviance in (theta, beta)
  const H = accurateHessian(laplace, par, fit.value);
  let vcov = null;
  const Hinv = invertSymmetric(H);
  const messages = [];
  if (Hinv) {
    vcov = Array.from({ length: p }, (_, i) =>
      Array.from({ length: p }, (_, j) => Hinv[nTheta + i][nTheta + j] + Hinv[nTheta + j][nTheta + i])
    );
    if (!positiveDefinite(vcov)) vcov = null;
  }
  if (!vcov) {
    messages.push(
      'variance-covariance matrix computed from finite-difference Hessian is not positive definite: falling back to var-cov estimated from RX',
    );
    const sol = pls(ctx, fit.zl, fit.W, new Float64Array(n));
    vcov = cholInverse(sol.LX, p);
  }
  const logLik = family.logLikelihood(Array.from(ctx.y), fit.mu, Array.from(ctx.w)) - 0.5 * (fit.ussq + fit.ldL2);
  return {
    theta: par.slice(0, nTheta),
    beta: par.slice(nTheta),
    u: fit.u,
    sigma: 1,
    vcov,
    criterion: fit.value,
    logLik,
    devResid: fit.dev,
    fitted: Array.from(fit.mu),
    eta: Array.from(fit.eta),
    converged: opt.converged && fit.converged,
    iterations: opt.iterations,
    nmIterations: opt.nmIterations,
    messages,
  };
}

function positiveDefinite(M) {
  const d = M.length;
  const L = new Float64Array(d * d);
  for (let i = 0; i < d; i++) for (let j = 0; j <= i; j++) L[i * d + j] = (M[i][j] + M[j][i]) / 2;
  return choleskyEnvelope(L, d, denseFirst(d));
}

/** GLM starting values by IRLS (fixed effects only) */
function glmStart(ctx) {
  const { n, p, X, y, w, offset, family } = ctx;
  const init = family.initialize(Array.from(y), Array.from(w));
  let eta = Float64Array.from(init.eta);
  let mu = family.link.linkinv(Array.from(eta));
  let beta = new Float64Array(p);
  for (let it = 0; it < 50; it++) {
    const { W, resid } = working(ctx, Array.from(eta), mu);
    const XWX = new Float64Array(p * p);
    const XWz = new Float64Array(p);
    for (let i = 0; i < n; i++) {
      const zi = eta[i] - offset[i] + resid[i];
      for (let j = 0; j < p; j++) {
        const wx = W[i] * X[i][j];
        XWz[j] += wx * zi;
        for (let l = 0; l <= j; l++) XWX[j * p + l] += wx * X[i][l];
      }
    }
    const first = denseFirst(p);
    if (!choleskyEnvelope(XWX, p, first)) throw new Error('The fixed-effects design is rank deficient');
    forwardSolve(XWX, p, first, XWz);
    backSolve(XWX, p, first, XWz);
    const change = XWz.reduce((s, v, j) => Math.max(s, Math.abs(v - beta[j])), 0);
    beta = XWz;
    const xb = xTimes(X, beta);
    eta = Float64Array.from(xb, (v, i) => v + offset[i]);
    mu = family.link.linkinv(Array.from(eta));
    if (change < 1e-10) break;
  }
  return Array.from(beta);
}

// ============================================================================
// Output
// ============================================================================

function assemble(ctx, r, { REML, intercept, family }) {
  const { n, p, S, y } = ctx;
  const { terms } = S;
  const sigma2 = r.sigma * r.sigma;

  // Conditional modes b = Lambda u, per term and level
  const b = new Array(S.q).fill(0);
  const ranef = [];
  const varianceComponents = [];
  const correlations = [];
  const groupInfo = [];
  for (const t of terms) {
    const T = termBlock(r.theta, t);
    const k = t.k;
    const values = t.levels.map((_, l) => {
      const base = t.offset + l * k;
      const out = new Array(k).fill(0);
      for (let rr = 0; rr < k; rr++) {
        let s = 0;
        for (let c = 0; c <= rr; c++) s += T[rr * k + c] * r.u[base + c];
        out[rr] = s;
        b[base + rr] = s;
      }
      return out;
    });
    ranef.push({ group: t.group, names: [...t.names], levels: [...t.levels], values });
    // Covariance sigma^2 T T'
    const cov = Array.from({ length: k }, (_, i) =>
      Array.from({ length: k }, (_, j) => {
        let s = 0;
        for (let c = 0; c <= Math.min(i, j); c++) s += T[i * k + c] * T[j * k + c];
        return sigma2 * s;
      })
    );
    t.names.forEach((name, c) => {
      varianceComponents.push({
        group: t.group,
        name,
        type: name === INTERCEPT ? 'intercept' : 'slope',
        variable: name === INTERCEPT ? undefined : name,
        variance: cov[c][c],
        sd: Math.sqrt(cov[c][c]),
      });
    });
    for (let i = 0; i < k; i++) {
      for (let j = 0; j < i; j++) {
        const den = Math.sqrt(cov[i][i] * cov[j][j]);
        correlations.push({ group: t.group, names: [t.names[j], t.names[i]], correlation: den > 0 ? cov[i][j] / den : NaN });
      }
    }
    groupInfo.push({
      group: t.group,
      names: [...t.names],
      type: k === 1 && t.names[0] !== INTERCEPT ? 'slope' : 'intercept',
      variable: k === 1 && t.names[0] !== INTERCEPT ? t.names[0] : undefined,
      groups: [...t.levels],
      groupMap: Object.fromEntries(t.levels.map((l, i) => [l, i])),
      nGroups: t.levels.length,
      startIdx: t.offset,
      k,
    });
  }

  const nTheta = S.nTheta;
  const df = p + nTheta + (family.family === 'gaussian' ? 1 : 0);
  const aic = -2 * r.logLik + 2 * df;
  const bic = -2 * r.logLik + Math.log(n) * df;
  const standardErrors = r.vcov.map((row, i) => Math.sqrt(Math.max(row[i], 0)));

  // Singular fit as lme4's isSingular: a diagonal theta element near zero
  let singular = false;
  for (const t of terms) {
    let pos = t.thetaOffset;
    for (let c = 0; c < t.k; c++) {
      if (Math.abs(r.theta[pos]) < 1e-4) singular = true;
      pos += t.k - c;
    }
  }
  const messages = [...(r.messages || [])];
  if (singular) messages.push("boundary (singular) fit: see help('isSingular')");

  const fitted = r.fitted;
  return {
    fixedEffects: r.beta,
    standardErrors,
    covarianceMatrix: r.vcov,
    confidenceIntervals: r.beta.map((coef, i) => ({
      lower: coef - 1.959963984540054 * standardErrors[i],
      upper: coef + 1.959963984540054 * standardErrors[i],
    })),
    theta: r.theta,
    sigma: r.sigma,
    REML,
    randomEffects: b,
    ranef,
    varianceComponents,
    correlations,
    groupInfo,
    logLikelihood: r.logLik,
    REMLcriterion: REML ? r.criterion : null,
    deviance: family.family === 'gaussian' ? (REML ? r.criterion : -2 * r.logLik) : r.devResid,
    aic,
    bic,
    df,
    fitted,
    residuals: Array.from(y, (yi, i) => yi - fitted[i]),
    mu: fitted,
    eta: r.eta,
    converged: r.converged,
    iterations: r.iterations,
    singular,
    messages,
    n,
    nFixedEffects: p,
    nRandomEffects: S.q,
    dfResidual: n - df,
    family: family.family,
    link: family.link.name,
    intercept,
  };
}

// ============================================================================
// Prediction
// ============================================================================

/**
 * Predict from a fitted mixed model: fixed effects plus the conditional modes
 * of the levels seen in the fit (a new level contributes zero when
 * `allowNewGroups`, as lme4's `allow.new.levels`).
 *
 * @param {Object} model - Model from fitMixed
 * @param {Array<Array<number>>} X - Fixed-effects design (without intercept column)
 * @param {Object|null} randomEffectsData - Random-effects data for the new rows (same form as for fitting);
 *   null predicts at the population level
 * @param {Object} [options]
 * @param {'link'|'response'} [options.type='response'] - Scale
 * @param {boolean} [options.allowNewGroups=true] - Unseen levels get a zero effect instead of an error
 * @param {Array<number>} [options.offset] - Offset
 * @returns {Array<number>} Predictions
 */
export function predictMixed(model, X, randomEffectsData, options = {}) {
  const { type = 'response', allowNewGroups = true, offset = null } = options;
  const n = X.length;
  const eta = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = Array.isArray(X[i]) ? X[i] : [X[i]];
    const x = model.intercept ? [1, ...row] : row;
    let s = offset ? offset[i] : 0;
    for (let j = 0; j < x.length; j++) s += x[j] * model.fixedEffects[j];
    eta[i] = s;
  }
  if (randomEffectsData) {
    const bars = normalizeRandomEffects(n, randomEffectsData);
    const byKey = new Map(bars.map((bar) => [`${bar.group}|${bar.names.join('+')}`, bar]));
    for (const info of model.groupInfo) {
      const bar = byKey.get(`${info.group}|${info.names.join('+')}`);
      if (!bar) continue;
      for (let i = 0; i < n; i++) {
        const level = bar.groups[i];
        const l = info.groupMap[String(level)];
        if (l === undefined) {
          if (!allowNewGroups) {
            throw new Error(`Unknown group: ${level}. Set allowNewGroups=true to predict with zero random effect.`);
          }
          continue;
        }
        for (let c = 0; c < info.k; c++) {
          eta[i] += bar.columns[c][i] * model.randomEffects[info.startIdx + l * info.k + c];
        }
      }
    }
  }
  if (type === 'link') return eta;
  return createFamily({ family: model.family, link: model.link }).link.linkinv(eta);
}
