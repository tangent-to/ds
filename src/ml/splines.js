/**
 * Penalized spline bases for generalized additive models, built as R's mgcv
 * (1.9) builds them, so that a ds GAM and `mgcv::gam()` share the same model
 * matrix, penalty and coefficients:
 *
 * - 'cr': cubic regression spline, `s(x, bs = "cr", k)`. Knots at quantiles
 *   of the unique values (or evenly spaced), parameterized by the function
 *   values at the knots, penalty the integrated squared second derivative.
 * - 'ps': P-spline, `s(x, bs = "ps", k, m = c(2, order))`. Cubic B-splines on
 *   evenly spaced knots with a difference penalty of the given order.
 * - 'bs': B-spline, `s(x, bs = "bs", k, m = c(3, order))`. Cubic B-splines on
 *   evenly spaced knots, penalty the integrated squared derivative of the
 *   given order.
 *
 * Every smooth then goes through mgcv's `smoothCon`: the penalty is rescaled
 * by `norm(X, "I")^2 / norm(S, "O")`, and the sum-to-zero constraint
 * `colMeans(X) %*% beta = 0` is absorbed with a Householder reflection
 * (LINPACK's, as R's `qr()`), dropping one column.
 */

// ---------------------------------------------------------------------------
// Small helpers reproducing R's arithmetic

/** R's seq(from, to, length.out = n) */
export function seqLength(from, to, n) {
  if (n === 1) return [from];
  const n1 = n - 1;
  const by = (to - from) / n1;
  const out = [from];
  for (let i = 1; i < n1; i++) out.push(from + i * by);
  out.push(to);
  return out;
}

/** R's quantile(x, probs, type = 7) */
export function quantile7(values, probs) {
  const x = Array.from(values).sort((a, b) => a - b);
  const n = x.length;
  return probs.map((p) => {
    const index = 1 + Math.max(n - 1, 0) * p;
    const lo = Math.floor(index);
    const hi = Math.ceil(index);
    const qs = x[lo - 1];
    if (index > lo && x[hi - 1] !== qs) {
      const h = index - lo;
      return (1 - h) * qs + h * x[hi - 1];
    }
    return qs;
  });
}

function uniqueValues(x) {
  return Array.from(new Set(x));
}

// ---------------------------------------------------------------------------
// Cubic regression spline (mgcv's crspl / getFS)

/**
 * F (maps values at the knots to second derivatives) and the penalty S for
 * a cubic regression spline with knots xk (ascending). As mgcv's getFS.
 * @param {number[]} xk - Knots
 * @returns {{F: number[][], S: number[][]}}
 */
export function crPenalty(xk) {
  const n = xk.length;
  const n2 = n - 2;
  const h = [];
  for (let i = 1; i < n; i++) h.push(xk[i] - xk[i - 1]);
  // D: (n-2) x n
  const D = Array.from({ length: n2 }, () => new Array(n).fill(0));
  for (let i = 0; i < n2; i++) {
    D[i][i] = 1 / h[i];
    D[i][i + 2] = 1 / h[i + 1];
    D[i][i + 1] = -D[i][i] - D[i][i + 2];
  }
  // B tridiagonal: diagonal (h[i] + h[i+1]) / 3, off-diagonal h[i+1] / 6
  const d = [];
  const e = [];
  for (let i = 0; i < n2; i++) d.push((h[i] + h[i + 1]) / 3);
  for (let i = 1; i < n2; i++) e.push(h[i] / 6);
  // B^{-1} D by an L D L' factorization (LAPACK's dpttrf / dpttrs)
  const dd = d.slice();
  const ee = e.slice();
  for (let i = 0; i < n2 - 1; i++) {
    const ei = ee[i];
    ee[i] = ei / dd[i];
    dd[i + 1] -= ee[i] * ei;
  }
  const BinvD = D.map((row) => row.slice());
  for (let c = 0; c < n; c++) {
    for (let i = 1; i < n2; i++) BinvD[i][c] -= BinvD[i - 1][c] * ee[i - 1];
    BinvD[n2 - 1][c] /= dd[n2 - 1];
    for (let i = n2 - 2; i >= 0; i--) BinvD[i][c] = BinvD[i][c] / dd[i] - BinvD[i + 1][c] * ee[i];
  }
  // F' (n x n): rows 0 and n-1 zero, rows 1..n-2 from B^{-1} D. F[i][j] is
  // the coefficient of beta_i in the second derivative at knot j.
  const F = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n2; j++) F[i][j + 1] = BinvD[j][i];
  }
  // S = D' B^{-1} D, symmetrized as mgcv does
  const S = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let r = 0; r < n2; r++) s += D[r][i] * BinvD[r][j];
      S[i][j] = s;
    }
  }
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < i; j++) {
      const m = (S[i][j] + S[j][i]) / 2;
      S[i][j] = m;
      S[j][i] = m;
    }
  }
  return { F, S };
}

/**
 * Model matrix rows of a cubic regression spline, as mgcv's crspl (linear
 * extrapolation outside the knots).
 * @param {number[]} x - Points
 * @param {number[]} xk - Knots
 * @param {number[][]} F - From crPenalty
 * @returns {number[][]}
 */
export function crDesign(x, xk, F) {
  const nk = xk.length;
  const kmin = xk[0];
  const kmax = xk[nk - 1];
  // Fcol(j)[k] = coefficient of beta_k in the second derivative at knot j
  const Fcol = (j) => F.map((row) => row[j]);
  return x.map((xi) => {
    const row = new Array(nk).fill(0);
    if (xi < kmin) {
      const h = xk[1] - kmin;
      const xik = xi - kmin;
      const cjm = (-xik * h) / 3;
      const cjp = (-xik * h) / 6;
      const f0 = Fcol(0);
      const f1 = Fcol(1);
      for (let k = 0; k < nk; k++) row[k] = cjm * f0[k] + cjp * f1[k];
      row[0] += 1 - xik / h;
      row[1] += xik / h;
    } else if (xi > kmax) {
      const j = nk - 1;
      const h = kmax - xk[j - 1];
      const xik = xi - kmax;
      const cjm = (xik * h) / 6;
      const cjp = (xik * h) / 3;
      const f0 = Fcol(j - 1);
      const f1 = Fcol(j);
      for (let k = 0; k < nk; k++) row[k] = cjm * f0[k] + cjp * f1[k];
      row[nk - 2] += -xik / h;
      row[nk - 1] += 1 + xik / h;
    } else {
      let j = 0;
      let jup = nk - 1;
      while (jup - j > 1) {
        const jmid = (jup + j) >> 1;
        if (xi > xk[jmid]) j = jmid;
        else jup = jmid;
      }
      const xj = xk[j];
      const xj1 = xk[j + 1];
      const h = xj1 - xj;
      let ajm = xj1 - xi;
      let ajp = xi - xj;
      const cjm = (ajm * ((ajm * ajm) / h - h)) / 6;
      const cjp = (ajp * ((ajp * ajp) / h - h)) / 6;
      ajm /= h;
      ajp /= h;
      const f0 = Fcol(j);
      const f1 = Fcol(j + 1);
      for (let k = 0; k < nk; k++) row[k] = cjm * f0[k] + cjp * f1[k];
      row[j] += ajm;
      row[j + 1] += ajp;
    }
    return row;
  });
}

// ---------------------------------------------------------------------------
// B-splines (R's splines::splineDesign)

/**
 * Values (or derivatives) of all B-splines of order `ord` on knots t at x,
 * x inside [t[ord-1], t[nb]].
 * @param {number} x
 * @param {number[]} t - Knot sequence
 * @param {number} ord - Order (4 = cubic)
 * @param {number} [deriv=0]
 * @returns {number[]} nb = t.length - ord values
 */
export function bsplineRow(x, t, ord, deriv = 0) {
  const nb = t.length - ord;
  // interval i with t[i] <= x < t[i+1], restricted to ord-1 <= i <= nb-1
  let i = ord - 1;
  while (i < nb - 1 && x >= t[i + 1]) i++;
  const r0 = ord - deriv;
  // order 1 on the full index range
  let B = new Array(t.length - 1).fill(0);
  B[i] = 1;
  for (let r = 2; r <= r0; r++) {
    const next = new Array(t.length - r).fill(0);
    for (let j = 0; j < next.length; j++) {
      let v = 0;
      const d1 = t[j + r - 1] - t[j];
      const d2 = t[j + r] - t[j + 1];
      if (d1 > 0 && B[j] !== 0) v += ((x - t[j]) / d1) * B[j];
      if (d2 > 0 && B[j + 1] !== 0) v += ((t[j + r] - x) / d2) * B[j + 1];
      next[j] = v;
    }
    B = next;
  }
  for (let r = r0 + 1; r <= ord; r++) {
    const next = new Array(t.length - r).fill(0);
    for (let j = 0; j < next.length; j++) {
      let v = 0;
      const d1 = t[j + r - 1] - t[j];
      const d2 = t[j + r] - t[j + 1];
      if (d1 > 0) v += B[j] / d1;
      if (d2 > 0) v -= B[j + 1] / d2;
      next[j] = (r - 1) * v;
    }
    B = next;
  }
  return B.slice(0, nb);
}

/**
 * Model matrix rows of a cubic B-spline smooth with knot sequence t, as
 * mgcv's Predict.matrix.pspline.smooth: linear extrapolation beyond the
 * inner knot range.
 */
function bsplineDesign(x, t, ord) {
  const m = ord - 1;
  const ll = t[m];
  const ul = t[t.length - m - 1];
  let ends = null;
  return x.map((xi) => {
    if (xi >= ll && xi <= ul) return bsplineRow(xi, t, ord, 0);
    if (!ends) {
      ends = {
        l0: bsplineRow(ll, t, ord, 0),
        l1: bsplineRow(ll, t, ord, 1),
        u0: bsplineRow(ul, t, ord, 0),
        u1: bsplineRow(ul, t, ord, 1),
      };
    }
    if (xi < ll) return ends.l0.map((v, j) => v + (xi - ll) * ends.l1[j]);
    return ends.u0.map((v, j) => v + (xi - ul) * ends.u1[j]);
  });
}

function differenceMatrix(k, order) {
  let D = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => (i === j ? 1 : 0)));
  for (let o = 0; o < order; o++) {
    D = D.slice(1).map((row, i) => row.map((v, j) => v - D[i][j]));
  }
  return D;
}

function crossprod(A) {
  const p = A[0].length;
  const out = Array.from({ length: p }, () => new Array(p).fill(0));
  for (const row of A) {
    for (let i = 0; i < p; i++) {
      if (row[i] === 0) continue;
      for (let j = 0; j < p; j++) out[i][j] += row[i] * row[j];
    }
  }
  return out;
}

// Gauss-Legendre nodes and weights on [-1, 1], exact to degree 7
const GL_NODES = [-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526];
const GL_WEIGHTS = [0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538];

// ---------------------------------------------------------------------------
// Smooth construction

function infNormSq(X) {
  let m = 0;
  for (const row of X) {
    let s = 0;
    for (const v of row) s += Math.abs(v);
    if (s > m) m = s;
  }
  return m * m;
}

function oneNorm(S) {
  let m = 0;
  for (let j = 0; j < S.length; j++) {
    let s = 0;
    for (let i = 0; i < S.length; i++) s += Math.abs(S[i][j]);
    if (s > m) m = s;
  }
  return m;
}

/**
 * Householder vector of LINPACK's dqrdc2 for the single column c, as used by
 * R's qr(t(C)) in mgcv's smoothCon.
 */
function householder(c) {
  let nrm = Math.hypot(...c);
  if (nrm === 0) throw new Error('GAM: a smooth has an all-zero model matrix');
  if (c[0] !== 0) nrm = Math.sign(c[0]) * nrm;
  const inv = 1 / nrm;
  const u = c.map((v) => v * inv);
  u[0] = 1 + u[0];
  return u;
}

/** Q'y for the reflection u, then drop the first element (Z'y). */
function applyZ(u, y) {
  let dot = 0;
  for (let i = 0; i < u.length; i++) dot += u[i] * y[i];
  const t = -dot / u[0];
  const out = new Array(u.length - 1);
  for (let i = 1; i < u.length; i++) out[i - 1] = y[i] + t * u[i];
  return out;
}

/**
 * The basis of a smooth on new values, from its `state` (basis and knots)
 * @private
 */
function rawSmoothDesign(state) {
  if (state.basis === 'cr') return (xs) => crDesign(xs, state.knots, state.F);
  // 'ps' and 'bs' are cubic B-splines (order 4) on the knots
  return (xs) => bsplineDesign(xs, state.knots, 4);
}

function constrainedDesign(raw, u) {
  return (xs) => raw(xs).map((row) => applyZ(u, row));
}

/**
 * Give a smooth restored from JSON (its `state` and `constraint`, without
 * functions) back its `design(x)` and `rawDesign(x)`.
 * @param {Object} smooth - A smooth from `buildSmooth`, its functions left out
 * @returns {Object} The same smooth
 */
export function restoreSmoothDesign(smooth) {
  smooth.rawDesign = rawSmoothDesign(smooth.state);
  smooth.design = constrainedDesign(smooth.rawDesign, smooth.constraint);
  return smooth;
}

/**
 * Build one smooth term on the training values x, as mgcv's smoothCon with
 * absorb.cons = TRUE and scale.penalty = TRUE.
 *
 * @param {number[]} x - Training values of the covariate
 * @param {Object} spec
 * @param {string} spec.basis - 'cr', 'ps' or 'bs'
 * @param {number} spec.k - Basis dimension (before the constraint)
 * @param {number} [spec.penaltyOrder=2] - Difference order ('ps') or derivative order ('bs')
 * @param {string} [spec.knotPlacement='quantile'] - 'quantile' (mgcv) or 'uniform' ('cr' only)
 * @param {number[]} [spec.knots] - Knots supplied as mgcv's `knots =` argument
 * @param {boolean} [spec.fixed=false] - Unpenalized (mgcv's fx = TRUE)
 * @returns {Object} Smooth: { X, S, rank, nullSpaceDim, design(x), state }
 */
export function buildSmooth(x, spec) {
  const { basis, k } = spec;
  const order = spec.penaltyOrder ?? 2;
  let raw;
  let S;
  let rank;
  let nullDim;
  let state;
  if (basis === 'cr') {
    if (order !== 2) throw new Error("GAM: basis 'cr' has a second-derivative penalty only (penaltyOrder 2)");
    if (k < 3) throw new Error("GAM: basis 'cr' needs nSplines >= 3");
    const xu = uniqueValues(x);
    if (xu.length < k) {
      throw new Error(`GAM: ${spec.name} has ${xu.length} unique values, too few for nSplines = ${k}; reduce nSplines or enter the feature as linear`);
    }
    let knots = spec.knots;
    if (!knots) {
      if ((spec.knotPlacement ?? 'quantile') === 'uniform') {
        knots = seqLength(Math.min(...x), Math.max(...x), k);
      } else {
        knots = quantile7(xu, seqLength(0, 1, k));
      }
    }
    if (knots.length !== k) throw new Error(`GAM: ${k} knots expected for a 'cr' smooth, got ${knots.length}`);
    const fs = crPenalty(knots);
    state = { basis, k, knots, F: fs.F };
    raw = rawSmoothDesign(state);
    S = fs.S;
    rank = k - 2;
    nullDim = 2;
  } else if (basis === 'ps' || basis === 'bs') {
    const m1 = basis === 'ps' ? 2 : 3;
    const ord = basis === 'ps' ? m1 + 2 : m1 + 1;
    const nk = basis === 'ps' ? k - m1 : k - m1 + 1;
    if (nk <= (basis === 'ps' ? 0 : 1)) throw new Error(`GAM: nSplines too small for basis '${basis}'`);
    if (basis === 'bs' && order > m1) throw new Error("GAM: basis 'bs' penalizes derivatives up to order 3");
    if (basis === 'ps' && order >= k) throw new Error("GAM: basis 'ps' penalty order must be below nSplines");
    let xl = Math.min(...x);
    let xu = Math.max(...x);
    const xr = xu - xl;
    xl -= xr * 0.001;
    xu += xr * 0.001;
    const dx = (xu - xl) / (nk - 1);
    const t = basis === 'ps'
      ? seqLength(xl - dx * (m1 + 1), xu + dx * (m1 + 1), nk + 2 * m1 + 2)
      : seqLength(xl - dx * m1, xu + dx * m1, nk + 2 * m1);
    state = { basis, k, knots: t, penaltyOrder: order };
    raw = rawSmoothDesign(state);
    if (basis === 'ps') {
      S = crossprod(differenceMatrix(k, order));
    } else {
      // Integrated squared derivative of order `order` over the inner knots,
      // by Gauss-Legendre quadrature, exact for these piecewise polynomials
      const k0 = t.slice(m1, m1 + nk);
      S = Array.from({ length: k }, () => new Array(k).fill(0));
      for (let iv = 0; iv < nk - 1; iv++) {
        const a = k0[iv];
        const b = k0[iv + 1];
        const half = (b - a) / 2;
        for (let g = 0; g < GL_NODES.length; g++) {
          const xg = a + half * (1 + GL_NODES[g]);
          const w = GL_WEIGHTS[g] * half;
          const d = bsplineRow(xg, t, ord, order);
          for (let i = 0; i < k; i++) {
            if (d[i] === 0) continue;
            for (let j = 0; j < k; j++) S[i][j] += w * d[i] * d[j];
          }
        }
      }
    }
    rank = k - order;
    nullDim = order;
  } else {
    throw new Error(`GAM: unknown basis '${basis}' (use 'cr', 'ps' or 'bs')`);
  }

  const X0 = raw(x);
  const n = X0.length;
  const colMeans = new Array(k).fill(0);
  for (const row of X0) for (let j = 0; j < k; j++) colMeans[j] += row[j];
  for (let j = 0; j < k; j++) colMeans[j] /= n;

  const u = householder(colMeans);
  let Sc = null;
  let sScale = 1;
  if (!spec.fixed) {
    sScale = oneNorm(S) / infNormSq(X0);
    const Ss = S.map((row) => row.map((v) => v / sScale));
    // Z' S Z
    const half = Ss.map((row) => applyZ(u, row));
    const cols = half[0].map((_, j) => half.map((row) => row[j]));
    Sc = cols.map((col) => applyZ(u, col));
    for (let i = 0; i < Sc.length; i++) {
      for (let j = 0; j < i; j++) {
        const m = (Sc[i][j] + Sc[j][i]) / 2;
        Sc[i][j] = m;
        Sc[j][i] = m;
      }
    }
  }
  const design = constrainedDesign(raw, u);
  return {
    name: spec.name,
    basis,
    k,
    X: X0.map((row) => applyZ(u, row)),
    S: Sc,
    sScale,
    rank: spec.fixed ? 0 : Math.min(rank, k - 1),
    nullSpaceDim: spec.fixed ? k - 1 : Math.max(0, nullDim - 1),
    fixed: !!spec.fixed,
    design,
    rawDesign: raw,
    constraint: u,
    state,
  };
}
