/**
 * GAM engine, after R's mgcv (1.9): penalized fits for the Gaussian
 * (identity link), binomial (logit) and multinomial (mgcv's multinom)
 * families, smoothing-parameter selection by GCV/UBRE ("GCV.Cp") or REML,
 * and mgcv's inference: effective degrees of freedom from
 * F = (X'WX + S)^-1 X'WX, the Bayesian covariance Vp, and the smooth-term
 * tests of Wood (2013), "On p-values for smooth components of an extended
 * generalized additive model", as mgcv's summary.gam/testStat.
 *
 * Smoothing parameters are on mgcv's scale (penalties rescaled as in
 * smoothCon), so `sp` values are comparable with `gam(..., sp = )`.
 */

import { special } from '@tangent.to/proba';
import { eig } from '../core/linalg.js';
import { davies } from './davies.js';

const EPS = 2.220446049250313e-16;

// ---------------------------------------------------------------------------
// Dense linear algebra on nested arrays

function zeros(r, c) {
  return Array.from({ length: r }, () => new Array(c).fill(0));
}

/** Lower Cholesky factor of a symmetric positive definite matrix, or null */
export function cholesky(A) {
  const n = A.length;
  const L = zeros(n, n);
  for (let j = 0; j < n; j++) {
    let s = A[j][j];
    const Lj = L[j];
    for (let k = 0; k < j; k++) s -= Lj[k] * Lj[k];
    if (!(s > 0)) return null;
    const d = Math.sqrt(s);
    Lj[j] = d;
    for (let i = j + 1; i < n; i++) {
      const Li = L[i];
      let t = A[i][j];
      for (let k = 0; k < j; k++) t -= Li[k] * Lj[k];
      Li[j] = t / d;
    }
  }
  return L;
}

function cholSolveVec(L, b) {
  const n = L.length;
  const y = b.slice();
  for (let i = 0; i < n; i++) {
    let s = y[i];
    for (let k = 0; k < i; k++) s -= L[i][k] * y[k];
    y[i] = s / L[i][i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i];
    for (let k = i + 1; k < n; k++) s -= L[k][i] * y[k];
    y[i] = s / L[i][i];
  }
  return y;
}

function cholInverse(L) {
  const n = L.length;
  const inv = zeros(n, n);
  for (let j = 0; j < n; j++) {
    const e = new Array(n).fill(0);
    e[j] = 1;
    const col = cholSolveVec(L, e);
    for (let i = 0; i < n; i++) inv[i][j] = col[i];
  }
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < i; j++) {
      const m = (inv[i][j] + inv[j][i]) / 2;
      inv[i][j] = m;
      inv[j][i] = m;
    }
  }
  return inv;
}

function cholLogDet(L) {
  let s = 0;
  for (let i = 0; i < L.length; i++) s += Math.log(L[i][i]);
  return 2 * s;
}

function matMul(A, B) {
  const n = A.length;
  const m = B[0].length;
  const q = B.length;
  const out = zeros(n, m);
  for (let i = 0; i < n; i++) {
    const Ai = A[i];
    const Oi = out[i];
    for (let k = 0; k < q; k++) {
      const a = Ai[k];
      if (a === 0) continue;
      const Bk = B[k];
      for (let j = 0; j < m; j++) Oi[j] += a * Bk[j];
    }
  }
  return out;
}

function matVec(A, v) {
  return A.map((row) => {
    let s = 0;
    for (let j = 0; j < v.length; j++) s += row[j] * v[j];
    return s;
  });
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** X'WX for rows X and weights w (null = 1) */
function crossprodW(X, w) {
  const p = X[0].length;
  const out = zeros(p, p);
  for (let r = 0; r < X.length; r++) {
    const row = X[r];
    const wr = w ? w[r] : 1;
    for (let i = 0; i < p; i++) {
      const a = row[i] * wr;
      if (a === 0) continue;
      const Oi = out[i];
      for (let j = i; j < p; j++) Oi[j] += a * row[j];
    }
  }
  for (let i = 0; i < p; i++) for (let j = 0; j < i; j++) out[i][j] = out[j][i];
  return out;
}

function crossprodWVec(X, w, z) {
  const p = X[0].length;
  const out = new Array(p).fill(0);
  for (let r = 0; r < X.length; r++) {
    const a = (w ? w[r] : 1) * z[r];
    const row = X[r];
    for (let i = 0; i < p; i++) out[i] += row[i] * a;
  }
  return out;
}

/** Symmetric eigendecomposition, scaled for a relative convergence test */
function eigSym(A) {
  let m = 0;
  for (const row of A) for (const v of row) m = Math.max(m, Math.abs(v));
  if (m === 0) {
    return { values: A.map(() => 0), vectors: A.map((_, i) => A.map((__, j) => (i === j ? 1 : 0))) };
  }
  const { values, vectors } = eig(A.map((row) => row.map((v) => v / m)));
  return { values: values.map((v) => v * m), vectors: vectors.data };
}

/** R factor (q x q, upper) of the Householder QR of an n x q matrix */
function qrR(X) {
  const n = X.length;
  const q = X[0].length;
  const A = X.map((row) => row.slice());
  for (let j = 0; j < q; j++) {
    let nrm = 0;
    for (let i = j; i < n; i++) nrm = Math.hypot(nrm, A[i][j]);
    if (nrm === 0) continue;
    if (A[j][j] < 0) nrm = -nrm;
    for (let i = j; i < n; i++) A[i][j] /= nrm;
    A[j][j] += 1;
    for (let c = j + 1; c < q; c++) {
      let s = 0;
      for (let i = j; i < n; i++) s += A[i][j] * A[i][c];
      s = -s / A[j][j];
      for (let i = j; i < n; i++) A[i][c] += s * A[i][j];
    }
    A[j][j] = -nrm;
  }
  const R = zeros(q, q);
  for (let i = 0; i < q; i++) for (let j = i; j < q; j++) R[i][j] = A[i][j];
  return R;
}

// ---------------------------------------------------------------------------
// Distributions (upper tails)

function pchisqUpper(x, df) {
  if (!(x > 0)) return 1;
  return special.gammaincc(df / 2, x / 2);
}

function pfUpper(x, d1, d2) {
  if (!(x > 0)) return 1;
  return special.betainc(d2 / 2, d1 / 2, d2 / (d2 + d1 * x));
}

/** Two-sided t p-value */
export function ptTwoSided(t, df) {
  return special.betainc(df / 2, 0.5, df / (df + t * t));
}

/** Two-sided normal p-value */
export function pnormTwoSided(z) {
  return special.erfc(Math.abs(z) / Math.SQRT2);
}

function rround(x) {
  // R's round(): half to even
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

/** Noncentral chi-squared upper tail, Poisson mixture */
function pnchisqUpper(x, df, ncp) {
  if (ncp === 0) return pchisqUpper(x, df);
  const lam = ncp / 2;
  let total = 0;
  const kMax = Math.ceil(lam + 40 * Math.sqrt(lam + 1) + 100);
  for (let k = 0; k <= kMax; k++) {
    const logw = -lam + k * Math.log(lam) - special.lgamma(k + 1);
    total += Math.exp(logw) * pchisqUpper(x, df + 2 * k);
  }
  return total;
}

// mgcv's liu2: Liu et al. (2009) approximation, upper tail
function liu2(x, lambda, h) {
  const lh0 = lambda.map((l, i) => l * h[i]);
  const muQ = lh0.reduce((a, b) => a + b, 0);
  let lh = lh0.map((v, i) => v * lambda[i]);
  const c2 = lh.reduce((a, b) => a + b, 0);
  lh = lh.map((v, i) => v * lambda[i]);
  const c3 = lh.reduce((a, b) => a + b, 0);
  if (!(x > 0) || c2 <= 0) return 1;
  const s1 = c3 / c2 ** 1.5;
  const s2 = lh.reduce((a, v, i) => a + v * lambda[i], 0) / c2 ** 2;
  const sigQ = Math.sqrt(2 * c2);
  const t = (x - muQ) / sigQ;
  let a;
  let delta;
  let l;
  if (s1 ** 2 > s2) {
    a = 1 / (s1 - Math.sqrt(s1 ** 2 - s2));
    delta = s1 * a ** 3 - a ** 2;
    l = a ** 2 - 2 * delta;
  } else {
    a = 1 / s1;
    delta = 0;
    if (c3 === 0) return 1;
    l = c2 ** 3 / c3 ** 2;
  }
  const muX = l + delta;
  const sigX = Math.SQRT2 * a;
  return pnchisqUpper(t * sigX + muX, l, delta);
}

/** mgcv's psum.chisq, upper tail: Pr(sum lb_j chi^2_{df_j} > q) */
export function psumChisq(q, lb, df = lb.map(() => 1)) {
  const n = df.map((d) => rround(d));
  const nc = lb.map(() => 0);
  const res = davies(lb, nc, n, 0, q, 1e5, 2e-5);
  if (res.ifault === 0 || res.ifault === 2) return 1 - res.p;
  return liu2(q, lb, n);
}

// ---------------------------------------------------------------------------
// Wood (2013) test for a smooth term, as mgcv's testStat (type = 0)

/**
 * @param {number[]} p - Coefficients of the term
 * @param {number[][]} X - The term's columns of sqrt(W) X (n x q)
 * @param {number[][]} V - The term's block of Vp
 * @param {number} rank - min(q, edf1)
 * @param {number} resDf - Residual df when the scale is estimated, else -1
 * @returns {{stat: number, pval: number, rank: number}}
 */
export function testStat(p, X, V, rank, resDf = -1) {
  const R = qrR(X);
  const q = R.length;
  let Vr = matMul(matMul(R, V), R.map((_, i) => R.map((row) => row[i])));
  Vr = Vr.map((row, i) => row.map((v, j) => (v + Vr[j][i]) / 2));
  const ed = eigSym(Vr);
  const values = ed.values;
  // eigenvectors with a non-negative first element, as mgcv
  const vecs = ed.vectors.map((row) => row.slice());
  for (let c = 0; c < q; c++) {
    const s = vecs[0][c] < 0 ? -1 : 1;
    if (s < 0) for (let r = 0; r < q; r++) vecs[r][c] = -vecs[r][c];
  }
  let k = Math.max(0, Math.floor(rank));
  let nu = Math.abs(rank - k);
  let k1 = nu > 0 ? k + 1 : k;
  const vmax = Math.max(...values);
  const rEst = values.filter((v) => v > vmax * EPS ** 0.9).length;
  if (rEst < k1) {
    k1 = k = rEst;
    nu = 0;
    rank = rEst;
  }
  // vec: q x k1
  let vec = vecs.map((row) => row.slice(0, Math.min(k1, q)));
  let vec1;
  if (nu > 0 && k > 0) {
    for (let c = 0; c < k - 1; c++) {
      const s = Math.sqrt(values[c]);
      for (let r = 0; r < q; r++) vec[r][c] /= s;
    }
    let b12 = 0.5 * nu * (1 - nu);
    if (b12 < 0) b12 = 0;
    b12 = Math.sqrt(b12);
    const e0 = values[k - 1] ** -0.5;
    const e1 = values[k1 - 1] ** -0.5;
    const B = [
      [e0 * e0, e0 * b12 * e1],
      [e1 * b12 * e0, e1 * nu * e1],
    ];
    const eb = eigSym(B);
    const sq = eb.values.map((v) => Math.sqrt(v));
    const ev = eb.vectors;
    const rB = [0, 1].map((i) => [0, 1].map((j) => ev[i][0] * sq[0] * ev[j][0] + ev[i][1] * sq[1] * ev[j][1]));
    vec1 = vec.map((row) => row.slice());
    for (let r = 0; r < q; r++) {
      const a = vec[r][k - 1];
      const b = vec[r][k1 - 1];
      // vec[, k:k1] %*% rB, and with diag(-1, 1) first for vec1
      vec[r][k - 1] = a * rB[0][0] + b * rB[1][0];
      vec[r][k1 - 1] = a * rB[0][1] + b * rB[1][1];
      vec1[r][k - 1] = -a * rB[0][0] + b * rB[1][0];
      vec1[r][k1 - 1] = -a * rB[0][1] + b * rB[1][1];
    }
  } else {
    if (k === 0) {
      const s = Math.sqrt(1 / values[0]);
      vec = vec.map((row) => row.map((v) => v * s));
    } else {
      for (let c = 0; c < k; c++) {
        const s = Math.sqrt(values[c]);
        for (let r = 0; r < q; r++) vec[r][c] /= s;
      }
    }
    vec1 = vec;
    if (k === 1) rank = 1;
  }
  const Rp = matVec(R, p);
  const proj = (M) => {
    let s = 0;
    for (let c = 0; c < M[0].length; c++) {
      let t = 0;
      for (let r = 0; r < q; r++) t += M[r][c] * Rp[r];
      s += t * t;
    }
    return s;
  };
  const d = proj(vec);
  const d1 = proj(vec1);
  let rank1 = rank;
  let pval;
  if (nu > 0) {
    let val;
    if (k1 === 1) {
      rank1 = 1;
      val = [1];
    } else {
      val = new Array(k1).fill(1);
      const rp = nu + 1;
      val[k - 1] = (rp + Math.sqrt(rp * (2 - rp))) / 2;
      val[k1 - 1] = rp - val[k - 1];
    }
    if (resDf <= 0) {
      pval = (psumChisq(d, val) + psumChisq(d1, val)) / 2;
    } else {
      const k0 = Math.max(1, rround(resDf));
      const df = [...val.map(() => 1), k0];
      pval = (psumChisq(0, [...val, -d / k0], df) + psumChisq(0, [...val, -d1 / k0], df)) / 2;
    }
  } else {
    pval = 2;
  }
  if (pval > 1) {
    if (resDf <= 0) pval = (pchisqUpper(d, rank1) + pchisqUpper(d1, rank1)) / 2;
    else pval = (pfUpper(d / rank1, rank1, resDf) + pfUpper(d1 / rank1, rank1, resDf)) / 2;
  }
  return { stat: d, pval: Math.min(1, pval), rank };
}

// ---------------------------------------------------------------------------
// Families

const THRESH = 30;
const MTHRESH = -30;

function logistic(eta) {
  if (eta < MTHRESH) return EPS;
  if (eta > THRESH) return 1 - EPS;
  return 1 / (1 + Math.exp(-eta));
}

function binomialDev(y, mu) {
  let d = 0;
  for (let i = 0; i < y.length; i++) {
    const yi = y[i];
    const m = mu[i];
    if (yi > 0) d += yi * Math.log(yi / m);
    if (yi < 1) d += (1 - yi) * Math.log((1 - yi) / (1 - m));
  }
  return 2 * d;
}

// ---------------------------------------------------------------------------
// Penalties

/**
 * Prepare the penalty list: each { start, S, rank } gets its log
 * pseudo-determinant (sum of the logs of its `rank` largest eigenvalues).
 */
export function preparePenalties(penalties) {
  return penalties.map((pen) => {
    const ev = eigSym(pen.S).values.slice().sort((a, b) => b - a);
    let logDet = 0;
    for (let i = 0; i < pen.rank; i++) logDet += Math.log(ev[i]);
    return { ...pen, size: pen.S.length, logDet };
  });
}

function totalPenalty(p, penalties, sp) {
  const S = zeros(p, p);
  penalties.forEach((pen, j) => {
    const l = sp[j];
    for (let a = 0; a < pen.size; a++) {
      for (let b = 0; b < pen.size; b++) S[pen.start + a][pen.start + b] += l * pen.S[a][b];
    }
  });
  return S;
}

function blockQuad(pen, beta, betaRight = beta) {
  let s = 0;
  for (let a = 0; a < pen.size; a++) {
    let t = 0;
    for (let b = 0; b < pen.size; b++) t += pen.S[a][b] * betaRight[pen.start + b];
    s += beta[pen.start + a] * t;
  }
  return s;
}

/** tr(M_block S) for the penalty block of M (symmetric) */
function blockTrace(pen, M) {
  let s = 0;
  for (let a = 0; a < pen.size; a++) {
    for (let b = 0; b < pen.size; b++) s += M[pen.start + b][pen.start + a] * pen.S[a][b];
  }
  return s;
}

/** S_j v for the embedded penalty block */
function blockApply(pen, v, p) {
  const out = new Array(p).fill(0);
  for (let a = 0; a < pen.size; a++) {
    let t = 0;
    for (let b = 0; b < pen.size; b++) t += pen.S[a][b] * v[pen.start + b];
    out[pen.start + a] = t;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Fits at fixed smoothing parameters

function addPenalty(A, S) {
  return A.map((row, i) => row.map((v, j) => v + S[i][j]));
}

function cholOrThrow(A, classifier = false) {
  const L = cholesky(A);
  if (!L) {
    const e = new Error(classifier
      ? 'GAMClassifier: the penalized Hessian is singular: the fitted probabilities reach 0 or 1, ' +
        'so the classes look (quasi-)separated by the features (mgcv fails on such data too); ' +
        'use fewer or other features'
      : 'GAM: the penalized model matrix is not of full rank; reduce nSplines, ' +
        'remove collinear linear terms, or penalize the smooths (smoothMethod or lambda)');
    e.gamRankDeficient = true;
    throw e;
  }
  return L;
}

/**
 * Penalized least squares (Gaussian, identity link) at smoothing parameters sp.
 * @param {Object} model - { X, y, XtX, Xty, penalties, p, n }
 */
export function fitGaussian(model, sp) {
  const { X, y, XtX, Xty, penalties, p, n } = model;
  const S = totalPenalty(p, penalties, sp);
  const A = addPenalty(XtX, S);
  const L = cholOrThrow(A);
  const beta = cholSolveVec(L, Xty);
  const eta = matVec(X, beta);
  let dev = 0;
  for (let i = 0; i < n; i++) dev += (y[i] - eta[i]) ** 2;
  return { beta, eta, mu: eta, w: null, XtWX: XtX, A, L, S, dev, pen: dot(beta, matVec(S, beta)) };
}

/**
 * Penalized IRLS for the binomial family (logit link) at sp.
 * @param {Object} model - { X, y, penalties, p, n }
 * @param {number[]} sp
 * @param {Object} [opts] - { start, maxIter, tol }
 */
export function fitBinomial(model, sp, opts = {}) {
  const { X, y, penalties, p, n } = model;
  const maxIter = opts.maxIter ?? 200;
  const S = totalPenalty(p, penalties, sp);
  let beta;
  let eta;
  if (opts.start) {
    beta = opts.start.slice();
    eta = matVec(X, beta);
  } else {
    eta = y.map((yi) => {
      const m = (yi + 0.5) / 2;
      return Math.log(m / (1 - m));
    });
  }
  let mu = eta.map(logistic);
  let pdevOld = beta ? binomialDev(y, mu) + dot(beta, matVec(S, beta)) : Infinity;
  let converged = false;
  let iter = 0;
  for (; iter < maxIter; iter++) {
    const w = new Array(n);
    const z = new Array(n);
    for (let i = 0; i < n; i++) {
      const muEta = Math.max(Math.exp(-Math.abs(eta[i])) / (1 + Math.exp(-Math.abs(eta[i]))) ** 2, EPS);
      const v = mu[i] * (1 - mu[i]);
      w[i] = (muEta * muEta) / v;
      z[i] = eta[i] + (y[i] - mu[i]) / muEta;
    }
    const A = addPenalty(crossprodW(X, w), S);
    const L = cholOrThrow(A, iter > 0);
    let betaNew = cholSolveVec(L, crossprodWVec(X, w, z));
    let etaNew = matVec(X, betaNew);
    let muNew = etaNew.map(logistic);
    let pdev = binomialDev(y, muNew) + dot(betaNew, matVec(S, betaNew));
    // step halving if the penalized deviance went up
    let halvings = 0;
    while (beta && pdev > pdevOld + 1e-12 * Math.abs(pdevOld) && halvings < 30) {
      betaNew = betaNew.map((b, j) => (b + beta[j]) / 2);
      etaNew = matVec(X, betaNew);
      muNew = etaNew.map(logistic);
      pdev = binomialDev(y, muNew) + dot(betaNew, matVec(S, betaNew));
      halvings++;
    }
    const change = beta ? Math.max(...betaNew.map((b, j) => Math.abs(b - beta[j]))) : Infinity;
    const scaleB = Math.max(1, ...betaNew.map(Math.abs));
    beta = betaNew;
    eta = etaNew;
    mu = muNew;
    const dPdev = Math.abs(pdev - pdevOld);
    pdevOld = pdev;
    // converged, or stalled at rounding level
    if (change <= (opts.tol ?? 1e-11) * scaleB || (change < 1e-6 * scaleB && dPdev <= 1e-15 * Math.abs(pdev))) {
      converged = true;
      break;
    }
  }
  // weights and penalized Hessian at the mode
  const w = mu.map((m) => m * (1 - m));
  const XtWX = crossprodW(X, w);
  const A = addPenalty(XtWX, S);
  const L = cholOrThrow(A, true);
  const dev = binomialDev(y, mu);
  return { beta, eta, mu, w, XtWX, A, L, S, dev, pen: dot(beta, matVec(S, beta)), converged, iter: iter + 1 };
}

// ---------------------------------------------------------------------------
// Smoothness criteria

function trace(M) {
  let s = 0;
  for (let i = 0; i < M.length; i++) s += M[i][i];
  return s;
}

function logDetS(penalties, rho) {
  let s = 0;
  penalties.forEach((pen, j) => {
    s += pen.rank * rho[j] + pen.logDet;
  });
  return s;
}

/**
 * Score (and, for the Gaussian family, its gradient in log sp) of a
 * criterion: 'GCV' (Gaussian GCV, binomial UBRE, as mgcv's "GCV.Cp") or
 * 'REML' (Laplace approximate REML for the binomial).
 */
function makeCriterion(model, method) {
  const { n, p, penalties, family } = model;
  const Mp = model.Mp;
  let warm = null;
  const fitAt = (rho) => {
    const sp = rho.map(Math.exp);
    if (family === 'gaussian') return fitGaussian(model, sp);
    const fit = fitBinomial(model, sp, { start: warm, maxIter: model.maxIter });
    warm = fit.beta;
    return fit;
  };
  const score = (rho) => {
    const fit = fitAt(rho);
    const Ainv = cholInverse(fit.L);
    const trA = trace(matMul(Ainv, fit.XtWX));
    if (family === 'gaussian') {
      if (method === 'GCV') return { value: (n * fit.dev) / (n - trA) ** 2, fit, Ainv, trA };
      const Dp = fit.dev + fit.pen;
      const value = ((n - Mp) / 2) * (1 + Math.log((2 * Math.PI * Dp) / (n - Mp))) +
        cholLogDet(fit.L) / 2 - logDetS(penalties, rho) / 2;
      return { value, fit, Ainv, trA };
    }
    if (method === 'GCV') return { value: fit.dev / n - 1 + (2 * trA) / n, fit, Ainv, trA };
    const value = (fit.dev + fit.pen) / 2 + cholLogDet(fit.L) / 2 - logDetS(penalties, rho) / 2 -
      (Mp / 2) * Math.log(2 * Math.PI);
    return { value, fit, Ainv, trA };
  };
  const gradient = family === 'gaussian'
    ? (rho, s) => {
      const { fit, Ainv, trA } = s;
      const beta = fit.beta;
      const m = penalties.length;
      const g = new Array(m);
      if (method === 'REML') {
        const Dp = fit.dev + fit.pen;
        const phi = Dp / (n - Mp);
        for (let j = 0; j < m; j++) {
          const lam = Math.exp(rho[j]);
          g[j] = (lam * blockQuad(penalties[j], beta)) / (2 * phi) + (lam * blockTrace(penalties[j], Ainv)) / 2 -
            penalties[j].rank / 2;
        }
        return g;
      }
      // GCV: dD = 2 lam beta' S_lam A^-1 S_j beta; dtrA = -lam tr(S_j A^-1 X'X A^-1)
      const SAinv = matMul(fit.S, Ainv);
      const M = matMul(matMul(Ainv, fit.XtWX), Ainv);
      const denom = n - trA;
      for (let j = 0; j < m; j++) {
        const lam = Math.exp(rho[j]);
        const Sjb = blockApply(penalties[j], beta, p);
        const dD = 2 * lam * dot(matVec(SAinv, Sjb), beta);
        const dTr = -lam * blockTrace(penalties[j], M);
        g[j] = (n * dD) / denom ** 2 + (2 * n * fit.dev * dTr) / denom ** 3;
      }
      return g;
    }
    : (rho, s) => binomialGradient(model, method, rho, s);
  return { score, gradient };
}

/**
 * Exact gradient in log sp of the binomial UBRE or Laplace REML at the
 * P-IRLS mode: dbeta/drho_j = -lam_j A^-1 S_j beta, and the weights move with
 * eta, dw/deta = w (1 - 2 mu).
 */
function binomialGradient(model, method, rho, s) {
  const { X, n, p, penalties } = model;
  const { fit, Ainv } = s;
  const beta = fit.beta;
  const m = penalties.length;
  // h_i = x_i' A^-1 x_i (REML) or x_i' A^-1 S A^-1 x_i (UBRE)
  const M = method === 'REML' ? Ainv : matMul(matMul(Ainv, fit.S), Ainv);
  const h = X.map((row) => dot(row, matVec(M, row)));
  const g = new Array(m);
  for (let j = 0; j < m; j++) {
    const lam = Math.exp(rho[j]);
    const pen = penalties[j];
    const dB = matVec(Ainv, blockApply(pen, beta, p)).map((v) => -lam * v);
    const dEta = matVec(X, dB);
    let vh = 0;
    for (let i = 0; i < n; i++) vh += fit.w[i] * (1 - 2 * fit.mu[i]) * dEta[i] * h[i];
    if (method === 'REML') {
      g[j] = (lam * blockQuad(pen, beta)) / 2 + (lam * blockTrace(pen, Ainv) + vh) / 2 - pen.rank / 2;
    } else {
      const dD = -2 * dot(matVec(fit.S, beta), dB);
      // d trA = lam tr(S_j A^-1 S A^-1) + tr(A^-1 X' dW X A^-1 S) - lam tr(A^-1 S_j)
      const dTr = lam * blockTrace(pen, M) + vh - lam * blockTrace(pen, Ainv);
      g[j] = dD / n + (2 * dTr) / n;
    }
  }
  return g;
}

/** mgcv's initial.sp (the cheap version) */
export function initialSp(X, penalties, w = null) {
  const p = X[0].length;
  const ldxx = new Array(p).fill(0);
  X.forEach((row, r) => {
    const wr = w ? w[r] : 1;
    for (let j = 0; j < p; j++) ldxx[j] += wr * row[j] * row[j];
  });
  const ldss = new Array(p).fill(0);
  const pen = new Array(p).fill(false);
  const sp = penalties.map((P) => {
    const k = P.size;
    let maS = 0;
    for (const row of P.S) for (const v of row) maS = Math.max(maS, Math.abs(v));
    const thresh = EPS ** 0.8 * maS;
    let sx = 0;
    let ss = 0;
    let cnt = 0;
    for (let i = 0; i < k; i++) {
      const rs = P.S[i].reduce((a, v) => a + Math.abs(v), 0) / k;
      const cs = P.S.reduce((a, row) => a + Math.abs(row[i]), 0) / k;
      const ds = Math.abs(P.S[i][i]);
      if (rs > thresh && cs > thresh && ds > thresh) {
        sx += ldxx[P.start + i];
        ss += P.S[i][i];
        cnt++;
        pen[P.start + i] = true;
      }
    }
    return sx / cnt / (ss / cnt);
  });
  penalties.forEach((P, j) => {
    for (let i = 0; i < P.size; i++) ldss[P.start + i] += sp[j] * P.S[i][i];
  });
  const idx = [];
  for (let j = 0; j < p; j++) if (ldss[j] > 0 && pen[j] && ldxx[j] > 0) idx.push(j);
  const ratio = () => idx.reduce((a, j) => a + ldxx[j] / (ldxx[j] + ldss[j]), 0) / idx.length;
  let guard = 0;
  while (ratio() > 0.4 && guard++ < 100) {
    for (let j = 0; j < sp.length; j++) sp[j] *= 10;
    for (const j of idx) ldss[j] *= 10;
  }
  guard = 0;
  while (ratio() < 0.4 && guard++ < 100) {
    for (let j = 0; j < sp.length; j++) sp[j] /= 10;
    for (const j of idx) ldss[j] /= 10;
  }
  return sp;
}

/**
 * Minimize a smoothness criterion over log smoothing parameters by Newton's
 * method with a finite-difference Hessian (eigenvalues made positive), step
 * length capped at 5 as mgcv's newton, and step halving.
 */
function newtonSp(crit, rho0, opts = {}) {
  const m = rho0.length;
  const maxIter = opts.maxIter ?? 200;
  const analytic = !!crit.gradient;
  const hG = 1e-4;
  const lo = rho0.map((r) => r - 30);
  const hi = rho0.map((r) => r + 30);
  const clamp = (rho) => rho.map((r, j) => Math.min(hi[j], Math.max(lo[j], r)));
  // a trial point where the fit fails (e.g. a classifier diverging at a
  // tiny sp) is rejected by the line search
  let first = true;
  const evalAt = (rho) => {
    if (first) {
      first = false;
      return crit.score(rho);
    }
    try {
      return crit.score(rho);
    } catch (e) {
      if (e && e.gamRankDeficient) return { value: Infinity };
      throw e;
    }
  };
  const grad = (rho, s) => {
    if (analytic) return crit.gradient(rho, s);
    return rho.map((_, j) => {
      const a = rho.slice();
      const b = rho.slice();
      a[j] += hG;
      b[j] -= hG;
      return (evalAt(a).value - evalAt(b).value) / (2 * hG);
    });
  };
  let rho = rho0.slice();
  let cur = evalAt(rho);
  let g = grad(rho, cur);
  let iter = 0;
  let converged = false;
  const tol = opts.tol ?? (analytic ? 1e-11 : 1e-8);
  for (; iter < maxIter; iter++) {
    const scale = Math.abs(cur.value) + (opts.scaleOf ? opts.scaleOf(cur) : 0);
    // a coordinate at its bound with the gradient pushing outwards is done
    const free = g.map((gj, j) => !((rho[j] >= hi[j] && gj < 0) || (rho[j] <= lo[j] && gj > 0)));
    const gmax = Math.max(0, ...g.map((gj, j) => (free[j] ? Math.abs(gj) : 0)));
    if (gmax <= tol * scale) {
      converged = true;
      break;
    }
    // Hessian by central differences of the gradient
    const hH = analytic ? 1e-5 : 1e-3;
    const H = zeros(m, m);
    for (let j = 0; j < m; j++) {
      const a = rho.slice();
      const b = rho.slice();
      a[j] += hH;
      b[j] -= hH;
      const ga = grad(a, analytic ? evalAt(a) : null);
      const gb = grad(b, analytic ? evalAt(b) : null);
      for (let i = 0; i < m; i++) H[i][j] = (ga[i] - gb[i]) / (2 * hH);
    }
    const Hs = H.map((row, i) => row.map((v, j) => (v + H[j][i]) / 2));
    const { values, vectors } = eigSym(Hs);
    const vmax = Math.max(...values.map(Math.abs), 1e-300);
    let step = new Array(m).fill(0);
    for (let c = 0; c < m; c++) {
      const lam = Math.max(Math.abs(values[c]), vmax * EPS ** 0.7);
      let t = 0;
      for (let r = 0; r < m; r++) t += vectors[r][c] * g[r];
      for (let r = 0; r < m; r++) step[r] -= (vectors[r][c] * t) / lam;
    }
    for (let j = 0; j < m; j++) if (!free[j]) step[j] = 0;
    const sn = Math.max(...step.map(Math.abs));
    if (sn > 5) step = step.map((s) => (s * 5) / sn);
    let accepted = false;
    for (let h = 0; h < 40; h++) {
      const trial = clamp(rho.map((r, j) => r + step[j]));
      const next = evalAt(trial);
      if (next.value <= cur.value) {
        const moved = Math.max(...trial.map((r, j) => Math.abs(r - rho[j])));
        const decrease = cur.value - next.value;
        rho = trial;
        cur = next;
        g = grad(rho, cur);
        accepted = true;
        if (moved < 1e-10 && h > 0) converged = true;
        // stalled on a flat criterion, e.g. an sp drifting to infinity
        // (its smooth penalized to the null space) with a vanishing gradient
        const gNow = Math.max(...g.map(Math.abs));
        if (decrease <= 1e-12 * scale && gNow <= 1e-8 * scale) converged = true;
        break;
      }
      step = step.map((s) => s / 2);
    }
    if (!accepted || converged) {
      converged = true;
      break;
    }
  }
  cur = evalAt(rho);
  return { rho, score: cur.value, gradient: g, iterations: iter, converged, state: cur };
}

/**
 * Fit a GAM: estimate the smoothing parameters if asked, then the model.
 *
 * @param {Object} model - { X, y, family, penalties, p, n, Mp, maxIter }
 * @param {Object} opts - { method: 'GCV'|'REML'|null, sp: number[]|null }
 */
/**
 * Reparameterize each smooth so that its penalty is diagonal (coefficients
 * in the eigenbasis of S_j, null space last), as mgcv does for stability:
 * Cholesky factors of X'WX + S stay accurate when some sp are huge. Returns
 * the transformed model and T (beta = T gamma, block-diagonal orthogonal).
 */
function diagonalize(model, P = model.p, blocks = 1) {
  const p = model.p;
  const T = zeros(P, P);
  for (let i = 0; i < P; i++) T[i][i] = 1;
  const penalties = model.penalties.map((pen) => {
    const { values, vectors } = eigSym(pen.S);
    const order = values.map((_v, i) => i).sort((a, b) => values[b] - values[a]);
    const d = order.map((i, r) => (r < pen.rank ? values[i] : 0));
    const U = vectors.map((row) => order.map((i) => row[i]));
    for (let b = 0; b < blocks; b++) {
      for (let a = 0; a < pen.size; a++) {
        for (let c = 0; c < pen.size; c++) T[b * p + pen.start + a][b * p + pen.start + c] = U[a][c];
      }
    }
    let logDet = 0;
    for (let r = 0; r < pen.rank; r++) logDet += Math.log(d[r]);
    return { ...pen, S: d.map((v, a) => d.map((_, c) => (a === c ? v : 0))), logDet };
  });
  const Tp = T.slice(0, p).map((row) => row.slice(0, p));
  const X = model.X.map((row) => {
    const out = row.slice();
    for (const pen of penalties) {
      for (let c = 0; c < pen.size; c++) {
        let s = 0;
        for (let a = 0; a < pen.size; a++) s += row[pen.start + a] * Tp[pen.start + a][pen.start + c];
        out[pen.start + c] = s;
      }
    }
    return out;
  });
  return { model: { ...model, X, penalties }, T };
}

/** Map a fit in the diagonal parameterization back: beta = T gamma, A^-1 = T A_g^-1 T' */
function undiagonalize(fit, T, Xorig) {
  const beta = matVec(T, fit.beta);
  const Tt = T.map((_, i) => T.map((row) => row[i]));
  const Ainv = matMul(matMul(T, cholInverse(fit.L)), Tt);
  const XtWX = fit.H ? matMul(matMul(T, fit.H), Tt) : crossprodW(Xorig, fit.w);
  return { ...fit, beta, Ainv, XtWX, S: matMul(matMul(T, fit.S), Tt) };
}

export function fitGAMModel(modelIn, { method = null, sp = null } = {}) {
  const Xorig = modelIn.X;
  const { model, T } = diagonalize(modelIn);
  if (model.family === 'gaussian') {
    model.XtX = crossprodW(model.X, null);
    model.Xty = crossprodWVec(model.X, null, model.y);
  }
  const m = model.penalties.length;
  let spHat = sp;
  let optim = null;
  if (m > 0 && !spHat) {
    const w0 = model.family === 'binomial' ? model.y.map(() => 0.1875) : null;
    const rho0 = initialSp(model.X, model.penalties, w0).map(Math.log);
    const crit = makeCriterion(model, method);
    optim = newtonSp(crit, rho0, {
      scaleOf: (s) => {
        if (model.family !== 'gaussian') return method === 'REML' ? 0 : 1;
        const scaleEst = s.fit.dev / (model.n - s.trA);
        return method === 'REML' ? Math.abs(Math.log(scaleEst)) : scaleEst;
      },
    });
    spHat = optim.rho.map(Math.exp);
  }
  const spUse = spHat ?? [];
  const fitG = model.family === 'gaussian'
    ? fitGaussian(model, spUse)
    : fitBinomial(model, spUse, { maxIter: model.maxIter, start: optim?.state?.fit?.beta });
  const fit = undiagonalize(fitG, T, Xorig);
  fit.eta = matVec(Xorig, fit.beta);
  if (model.family === 'gaussian') fit.mu = fit.eta;
  let score = null;
  if (method && m > 0) score = optim.score;
  return { fit, sp: spUse, optim, score, converged: (optim ? optim.converged : true) && fit.converged !== false };
}

/**
 * mgcv's inference for a fitted GAM: edf, edf1, Vp, the smooth-term tests,
 * the parametric-term tests, R-sq.(adj) and deviance explained.
 *
 * @param {Object} model - As fitGAMModel, plus terms: [{ type, name, start, size }]
 * @param {Object} fit - From fitGaussian / fitBinomial
 */
export function gamInference(model, fit) {
  const { X, y, n, p, family } = model;
  const Ainv = fit.Ainv ?? cholInverse(fit.L);
  const F = matMul(Ainv, fit.XtWX);
  const edf = F.map((row, i) => row[i]);
  const edf1 = edf.map((e, i) => {
    let s = 0;
    for (let j = 0; j < p; j++) s += F[i][j] * F[j][i];
    return 2 * e - s;
  });
  const trA = edf.reduce((a, b) => a + b, 0);
  const residualDf = n - trA;
  const scaleEstimated = family === 'gaussian';
  const scale = scaleEstimated ? fit.dev / residualDf : 1;
  const Vp = Ainv.map((row) => row.map((v) => v * scale));
  const se = Vp.map((row, i) => Math.sqrt(row[i]));
  const sqrtW = fit.w ? fit.w.map(Math.sqrt) : null;

  const parametric = [];
  const smooths = [];
  for (const term of model.terms) {
    const idx = Array.from({ length: term.size }, (_, i) => term.start + i);
    if (term.type !== 'smooth') {
      const est = fit.beta[term.start];
      const s = se[term.start];
      const stat = est / s;
      parametric.push({
        term: term.name,
        estimate: est,
        se: s,
        statistic: stat,
        pValue: scaleEstimated ? ptTwoSided(stat, residualDf) : pnormTwoSided(stat),
      });
      continue;
    }
    const b = idx.map((i) => fit.beta[i]);
    const V = idx.map((i) => idx.map((j) => Vp[i][j]));
    const Xt = X.map((row, r) => idx.map((i) => (sqrtW ? sqrtW[r] * row[i] : row[i])));
    const edfT = idx.reduce((a, i) => a + edf[i], 0);
    const edf1T = idx.reduce((a, i) => a + edf1[i], 0);
    const res = testStat(b, Xt, V, Math.min(term.size, edf1T), scaleEstimated ? residualDf : -1);
    smooths.push({
      term: term.name,
      edf: edfT,
      edf1: edf1T,
      refDf: res.rank,
      statistic: scaleEstimated ? res.stat / res.rank : res.stat,
      chiSq: res.stat,
      pValue: res.pval,
    });
  }

  // R-sq.(adj) and deviance explained, as summary.gam
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const yMean = mean(y);
  const resid = y.map((v, i) => v - fit.mu[i]);
  const rMean = mean(resid);
  const ssRes = resid.reduce((s, v) => s + (v - rMean) ** 2, 0);
  const ssTot = y.reduce((s, v) => s + (v - yMean) ** 2, 0);
  const rSqAdj = 1 - (ssRes * (n - 1)) / (ssTot * residualDf);
  const nullDeviance = family === 'gaussian' ? ssTot : binomialDev(y, y.map(() => yMean));
  const devExplained = (nullDeviance - fit.dev) / nullDeviance;
  return {
    edf,
    edf1,
    totalEdf: trA,
    residualDf,
    scale,
    scaleEstimated,
    Vp,
    se,
    parametric,
    smooths,
    rSqAdj,
    devExplained,
    deviance: fit.dev,
    nullDeviance,
  };
}

// ---------------------------------------------------------------------------
// Multinomial logit, as mgcv's multinom(K): K linear predictors (class 0 is
// the reference), each with the same model matrix and its own smoothing
// parameters; coefficients ordered by linear predictor.

function multinomProbs(etaRow) {
  let mx = 0;
  for (const e of etaRow) if (e > mx) mx = e;
  const ex = etaRow.map((e) => Math.exp(e - mx));
  const tot = Math.exp(-mx) + ex.reduce((a, b) => a + b, 0);
  return { pi: ex.map((e) => e / tot), logDen: mx + Math.log(tot) };
}

/** Penalties of every linear predictor, embedded in the K * p coefficients */
function expandPenalties(penalties, K, p) {
  const out = [];
  for (let k = 0; k < K; k++) {
    for (const pen of penalties) out.push({ ...pen, start: k * p + pen.start, lp: k });
  }
  return out;
}

function multinomState(model, beta) {
  const { X, y, n, p, K } = model;
  const eta = X.map((row) => {
    const e = new Array(K);
    for (let k = 0; k < K; k++) {
      let s = 0;
      for (let j = 0; j < p; j++) s += row[j] * beta[k * p + j];
      e[k] = s;
    }
    return e;
  });
  let ll = 0;
  const pi = new Array(n);
  for (let i = 0; i < n; i++) {
    const r = multinomProbs(eta[i]);
    pi[i] = r.pi;
    ll += (y[i] > 0 ? eta[i][y[i] - 1] : 0) - r.logDen;
  }
  return { eta, pi, ll };
}

/** Negative Hessian of the log-likelihood (K p x K p) */
function multinomHessian(model, pi) {
  const { X, n, p, K } = model;
  const P = K * p;
  const H = zeros(P, P);
  for (let i = 0; i < n; i++) {
    const row = X[i];
    const pr = pi[i];
    for (let k = 0; k < K; k++) {
      for (let l = k; l < K; l++) {
        const w = (k === l ? pr[k] : 0) - pr[k] * pr[l];
        if (w === 0) continue;
        for (let a = 0; a < p; a++) {
          const ra = row[a] * w;
          if (ra === 0) continue;
          const Ha = H[k * p + a];
          for (let b = 0; b < p; b++) Ha[l * p + b] += ra * row[b];
        }
      }
    }
  }
  for (let k = 0; k < K; k++) {
    for (let l = k + 1; l < K; l++) {
      for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) H[l * p + b][k * p + a] = H[k * p + a][l * p + b];
    }
  }
  return H;
}

/**
 * Penalized maximum likelihood for the multinomial logit at sp (one per
 * linear predictor and smooth, linear predictor by linear predictor).
 */
export function fitMultinomial(model, sp, opts = {}) {
  const { X, y, n, p, K } = model;
  const P = K * p;
  const pens = expandPenalties(model.penalties, K, p);
  const S = totalPenalty(P, pens, sp);
  let beta = opts.start ? opts.start.slice() : new Array(P).fill(0);
  let st = multinomState(model, beta);
  const objective = (b, s) => -s.ll + dot(b, matVec(S, b)) / 2;
  let obj = objective(beta, st);
  const maxIter = opts.maxIter ?? 200;
  let converged = false;
  let iter = 0;
  for (; iter < maxIter; iter++) {
    const grad = new Array(P).fill(0);
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < K; k++) {
        const r = (y[i] === k + 1 ? 1 : 0) - st.pi[i][k];
        for (let j = 0; j < p; j++) grad[k * p + j] += X[i][j] * r;
      }
    }
    const Sb = matVec(S, beta);
    const g = grad.map((v, j) => v - Sb[j]);
    const { L } = iter > 0 ? flooredFactor(multinomHessian(model, st.pi), S)
      : { L: cholOrThrow(addPenalty(multinomHessian(model, st.pi), S)) };
    let step = cholSolveVec(L, g);
    let next = beta.map((b, j) => b + step[j]);
    let nst = multinomState(model, next);
    let nobj = objective(next, nst);
    let halvings = 0;
    while (nobj > obj + 1e-12 * Math.abs(obj) && halvings < 40) {
      step = step.map((v) => v / 2);
      next = beta.map((b, j) => b + step[j]);
      nst = multinomState(model, next);
      nobj = objective(next, nst);
      halvings++;
    }
    const change = Math.max(...step.map(Math.abs));
    const scaleB = Math.max(1, ...next.map(Math.abs));
    const dObj = Math.abs(nobj - obj);
    beta = next;
    st = nst;
    obj = nobj;
    if (change <= 1e-11 * scaleB || (change < 1e-6 * scaleB && dObj <= 1e-15 * Math.abs(obj))) {
      converged = true;
      break;
    }
  }
  const { H, A, L, floored } = flooredFactor(multinomHessian(model, st.pi), S);
  if (floored) converged = false;
  return {
    beta,
    betas: Array.from({ length: K }, (_, k) => beta.slice(k * p, (k + 1) * p)),
    eta: st.eta,
    pi: st.pi,
    ll: st.ll,
    H,
    XtWX: H,
    A,
    L,
    S,
    dev: -2 * st.ll,
    pen: dot(beta, matVec(S, beta)),
    converged,
    iter: iter + 1,
    penalties: pens,
  };
}

/**
 * Cholesky factor of H + S. When it is singular (fitted probabilities at 0
 * or 1, separated classes) the eigenvalues of H are floored at tol * max,
 * tol = 0, 1e-7, 1e-6, ..., as mgcv's gam.fit5.post.proc does.
 */
function flooredFactor(H, S) {
  let A = addPenalty(H, S);
  let L = cholesky(A);
  if (L) return { H, A, L, floored: false };
  const { values, vectors } = eigSym(H);
  const mev = Math.max(...values);
  let tol = 0;
  let dtol = 1e-7;
  for (let attempt = 0; attempt < 12; attempt++) {
    const d = values.map((v) => Math.max(v, tol * mev));
    const Hf = vectors.map((ri) => vectors.map((rj) => ri.reduce((acc, v, c) => acc + v * d[c] * rj[c], 0)));
    A = addPenalty(Hf, S);
    L = cholesky(A);
    if (L) return { H: Hf, A, L, floored: true };
    tol += dtol;
    dtol *= 10;
  }
  return { H, A, L: cholOrThrow(A, true), floored: true };
}

/** Laplace approximate REML and its exact gradient for the multinomial */
function multinomCriterion(model) {
  const { X, n, p, K } = model;
  const P = K * p;
  const pens = expandPenalties(model.penalties, K, p);
  const Mp = P - pens.reduce((a, pen) => a + pen.rank, 0);
  let warm = null;
  const score = (rho) => {
    const fit = fitMultinomial(model, rho.map(Math.exp), { start: warm, maxIter: model.maxIter });
    warm = fit.beta;
    const Ainv = cholInverse(fit.L);
    const value = -fit.ll + fit.pen / 2 + cholLogDet(fit.L) / 2 - logDetS(pens, rho) / 2 -
      (Mp / 2) * Math.log(2 * Math.PI);
    return { value, fit, Ainv };
  };
  const gradient = (rho, s) => {
    const { fit, Ainv } = s;
    // h[i][k][l] = x_i' Ainv_{kl} x_i
    const h = X.map((row) => {
      const out = zeros(K, K);
      for (let k = 0; k < K; k++) {
        for (let l = 0; l < K; l++) {
          let t = 0;
          for (let a = 0; a < p; a++) {
            if (row[a] === 0) continue;
            const Aa = Ainv[k * p + a];
            let u = 0;
            for (let b = 0; b < p; b++) u += Aa[l * p + b] * row[b];
            t += row[a] * u;
          }
          out[k][l] = t;
        }
      }
      return out;
    });
    return pens.map((pen, j) => {
      const lam = Math.exp(rho[j]);
      const dB = matVec(Ainv, blockApply(pen, fit.beta, P)).map((v) => -lam * v);
      let tr = 0;
      for (let i = 0; i < n; i++) {
        const pr = fit.pi[i];
        const dEta = new Array(K);
        for (let m = 0; m < K; m++) {
          let t = 0;
          for (let a = 0; a < p; a++) t += X[i][a] * dB[m * p + a];
          dEta[m] = t;
        }
        // dpi_k = pi_k (dEta_k - sum_m pi_m dEta_m)
        let pd = 0;
        for (let m = 0; m < K; m++) pd += pr[m] * dEta[m];
        const dpi = pr.map((v, k) => v * (dEta[k] - pd));
        for (let k = 0; k < K; k++) {
          for (let l = 0; l < K; l++) {
            const dW = (k === l ? dpi[k] : 0) - dpi[k] * pr[l] - pr[k] * dpi[l];
            tr += h[i][k][l] * dW;
          }
        }
      }
      return (lam * blockQuad(pen, fit.beta)) / 2 + (lam * blockTrace(pen, Ainv) + tr) / 2 - pen.rank / 2;
    });
  };
  return { score, gradient, pens };
}

/**
 * Fit the multinomial GAM, estimating the smoothing parameters by REML when
 * a method is given (mgcv fits general families by REML only, so 'GCV'
 * falls back to it as gam() does).
 * @param {Object} model - { X, y (0..K), K, penalties, p, n, maxIter }
 */
export function fitMultinomialGAM(modelIn, { method = null, sp = null } = {}) {
  const { model, T } = diagonalize(modelIn, modelIn.p * modelIn.K, modelIn.K);
  const m = model.penalties.length * model.K;
  let spHat = sp && sp.length ? sp : null;
  let optim = null;
  if (m > 0 && !spHat) {
    const crit = multinomCriterion(model);
    const rho0 = new Array(model.K).fill(initialSp(model.X, model.penalties, model.y.map(() => 0.1875))).flat()
      .map(Math.log);
    optim = newtonSp(crit, rho0, { scaleOf: () => 0 });
    spHat = optim.rho.map(Math.exp);
  }
  void method;
  const spUse = spHat ?? [];
  const fitG = fitMultinomial(model, spUse, { maxIter: model.maxIter, start: optim?.state?.fit?.beta });
  const fit = undiagonalize(fitG, T, null);
  fit.H = fit.XtWX;
  fit.betas = Array.from({ length: model.K }, (_, k) => fit.beta.slice(k * model.p, (k + 1) * model.p));
  return {
    fit,
    sp: spUse,
    optim,
    score: optim ? optim.score : null,
    converged: (optim ? optim.converged : true) && fit.converged !== false,
  };
}

/** mgcv's summary quantities for a multinom fit */
export function multinomialInference(model, fit) {
  const { y, n, p, K } = model;
  const P = K * p;
  const Ainv = fit.Ainv ?? cholInverse(fit.L);
  const F = matMul(Ainv, fit.H);
  const edf = F.map((row, i) => row[i]);
  const edf1 = edf.map((e, i) => {
    let s = 0;
    for (let j = 0; j < P; j++) s += F[i][j] * F[j][i];
    return 2 * e - s;
  });
  const trA = edf.reduce((a, b) => a + b, 0);
  const Vp = Ainv;
  const se = Vp.map((row, i) => Math.sqrt(row[i]));
  const parametric = [];
  const smooths = [];
  for (let k = 0; k < K; k++) {
    const suffix = k === 0 ? '' : `.${k}`;
    let smoothIndex = 0;
    for (const term of model.terms) {
      const start = k * p + term.start;
      const idx = Array.from({ length: term.size }, (_, i) => start + i);
      if (term.type !== 'smooth') {
        const est = fit.beta[start];
        const stat = est / se[start];
        parametric.push({ term: term.name + suffix, estimate: est, se: se[start], statistic: stat,
          pValue: pnormTwoSided(stat), lp: k });
        continue;
      }
      const b = idx.map((i) => fit.beta[i]);
      const V = idx.map((i) => idx.map((j) => Vp[i][j]));
      const Hbb = idx.map((i) => idx.map((j) => fit.H[i][j]));
      const R = sqrtFactor(Hbb);
      const edfT = idx.reduce((a, i) => a + edf[i], 0);
      const edf1T = idx.reduce((a, i) => a + edf1[i], 0);
      const res = testStat(b, R, V, Math.min(term.size, edf1T), -1);
      const label = k === 0 ? term.name : term.name.replace(/^s\(/, `s${suffix}(`);
      smooths.push({ term: label, edf: edfT, edf1: edf1T, refDf: res.rank, statistic: res.stat, chiSq: res.stat,
        pValue: res.pval, lp: k, smoothIndex });
      smoothIndex++;
    }
  }
  const counts = new Array(K + 1).fill(0);
  for (const v of y) counts[v]++;
  // mgcv's multinom postproc: the intercept-only fit
  const nullDeviance = -2 * counts.reduce((a, c) => (c > 0 ? a + c * Math.log(c / n) : a), 0);
  return {
    edf,
    edf1,
    totalEdf: trA,
    residualDf: n - trA,
    scale: 1,
    scaleEstimated: false,
    Vp,
    se,
    parametric,
    smooths,
    rSqAdj: null,
    devExplained: (nullDeviance - fit.dev) / nullDeviance,
    deviance: fit.dev,
    nullDeviance,
  };
}

/** A matrix R with R'R = H (Cholesky, or from the eigendecomposition) */
function sqrtFactor(H) {
  const L = cholesky(H);
  if (L) return L.map((_, i) => L.map((row) => row[i]));
  const { values, vectors } = eigSym(H);
  return values.map((v, c) => vectors.map((row) => Math.sqrt(Math.max(v, 0)) * row[c]));
}
