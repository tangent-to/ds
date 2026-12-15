/**
 * Non-metric multidimensional scaling (NMDS)
 *
 * Places n objects in k dimensions so that the order of their distances
 * matches, as well as possible, the order of their dissimilarities. Only the
 * ranks of the dissimilarities matter, which suits ecological dissimilarities
 * such as Bray-Curtis, whose values have no metric meaning.
 *
 * The fit minimizes Kruskal's stress-1,
 *
 *   stress = sqrt( sum (d_ij - dhat_ij)^2 / sum d_ij^2 ),
 *
 * where d_ij are the distances of the configuration and dhat_ij the
 * disparities: the monotone (isotonic) regression of the distances on the
 * order of the dissimilarities, with the primary approach to ties (tied
 * dissimilarities may get different disparities). Each iteration fits the
 * disparities by pool-adjacent-violators, then moves the configuration by a
 * Guttman transform (SMACOF), which never increases the stress.
 *
 * NMDS has local minima. The first try starts from classical scaling
 * (PCoA) of the dissimilarities, the others from random configurations, and
 * the solution with the lowest stress is kept, as vegan's `metaMDS` does.
 *
 * The kept configuration is then, as `metaMDS`'s default post-processing:
 * centred; rotated to its principal components, so that the first axis
 * carries the most variance; with each axis' sign set so that its largest
 * absolute coordinate is positive. Unlike `metaMDS`, it is not rescaled to
 * half-change units: it is scaled so that the sum of the squared distances
 * equals the sum of the squared dissimilarities, which puts the axes on the
 * scale of the dissimilarities. Stress, rotation and the order of the
 * distances don't depend on this scale.
 */

import { createRng } from '@tangent.to/proba';
import { eig } from '../core/linalg.js';
import { distanceMatrix } from '../ml/distances.js';

/**
 * Isotonic (non-decreasing) least-squares fit by pool-adjacent-violators.
 * @param {ArrayLike<number>} y - Values, in the order the fit must follow
 * @param {ArrayLike<number>} [w] - Weights (default 1)
 * @returns {Float64Array} Fitted values, non-decreasing
 */
export function isotonic(y, w = null) {
  const n = y.length;
  const value = new Float64Array(n);
  const weight = new Float64Array(n);
  const size = new Int32Array(n);
  let blocks = 0;
  for (let i = 0; i < n; i++) {
    value[blocks] = y[i];
    weight[blocks] = w ? w[i] : 1;
    size[blocks] = 1;
    blocks += 1;
    while (blocks > 1 && value[blocks - 2] > value[blocks - 1]) {
      const a = blocks - 2;
      const b = blocks - 1;
      const wsum = weight[a] + weight[b];
      value[a] = (value[a] * weight[a] + value[b] * weight[b]) / wsum;
      weight[a] = wsum;
      size[a] += size[b];
      blocks -= 1;
    }
  }
  const fit = new Float64Array(n);
  let k = 0;
  for (let b = 0; b < blocks; b++) {
    for (let s = 0; s < size[b]; s++) fit[k++] = value[b];
  }
  return fit;
}

/**
 * Classical scaling: the first k principal coordinates of a dissimilarity
 * matrix (Gower centring of -D^2 / 2). Axes with a non-positive eigenvalue
 * are left at zero.
 * @private
 */
function classicalScaling(D, k) {
  const n = D.length;
  const A = D.map((row) => row.map((d) => -0.5 * d * d));
  const rowMean = A.map((row) => row.reduce((s, v) => s + v, 0) / n);
  const grand = rowMean.reduce((s, v) => s + v, 0) / n;
  const B = A.map((row, i) => row.map((v, j) => v - rowMean[i] - rowMean[j] + grand));
  const { values, vectors } = eig(B);
  const V = vectors.to2DArray ? vectors.to2DArray() : vectors;
  const X = Array.from({ length: n }, () => new Float64Array(k));
  for (let a = 0; a < k; a++) {
    const lambda = values[a];
    if (!(lambda > 0)) continue;
    const s = Math.sqrt(lambda);
    for (let i = 0; i < n; i++) X[i][a] = V[i][a] * s;
  }
  return X;
}

/**
 * Pairs of objects ordered by dissimilarity, with the tie groups.
 * @private
 */
function pairOrder(D) {
  const n = D.length;
  const m = (n * (n - 1)) / 2;
  const I = new Int32Array(m);
  const J = new Int32Array(m);
  const delta = new Float64Array(m);
  let p = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      I[p] = i;
      J[p] = j;
      delta[p] = D[i][j];
      p += 1;
    }
  }
  const order = Array.from({ length: m }, (_, q) => q).sort((a, b) => delta[a] - delta[b]);
  // Tie groups: runs of equal dissimilarity in the sorted order
  const groupStart = [];
  for (let q = 0; q < m; q++) {
    if (q === 0 || delta[order[q]] !== delta[order[q - 1]]) groupStart.push(q);
  }
  groupStart.push(m);
  // Only the tie groups of two or more pairs need sorting at each iteration
  const ties = [];
  for (let g = 0; g < groupStart.length - 1; g++) {
    if (groupStart[g + 1] - groupStart[g] > 1) ties.push(groupStart[g], groupStart[g + 1]);
  }
  return {
    I, J, delta, order: Int32Array.from(order), groupStart, ties: Int32Array.from(ties), m,
    // Work buffers reused by every iteration
    seq: Int32Array.from(order),
    ySorted: new Float64Array(m),
    blockValue: new Float64Array(m),
    blockWeight: new Float64Array(m),
    blockSize: new Int32Array(m),
  };
}

function configurationDistances(X, pairs, k) {
  const { I, J, m } = pairs;
  const d = new Float64Array(m);
  for (let p = 0; p < m; p++) {
    const a = X[I[p]];
    const b = X[J[p]];
    let s = 0;
    for (let c = 0; c < k; c++) {
      const diff = a[c] - b[c];
      s += diff * diff;
    }
    d[p] = Math.sqrt(s);
  }
  return d;
}

/**
 * Disparities: isotonic regression of the distances on the order of the
 * dissimilarities, primary approach to ties (within a tie group, the
 * distances are sorted before the fit, so tied dissimilarities need not get
 * equal disparities).
 * @private
 */
function disparities(d, pairs) {
  const { order, ties, seq, ySorted, blockValue, blockWeight, blockSize, m } = pairs;
  seq.set(order);
  // Primary approach to ties: within a group of equal dissimilarities, order
  // the pairs by their current distance (insertion sort: the groups are short)
  for (let t = 0; t < ties.length; t += 2) {
    const start = ties[t];
    const end = ties[t + 1];
    for (let q = start + 1; q < end; q++) {
      const item = seq[q];
      const v = d[item];
      let r = q - 1;
      while (r >= start && d[seq[r]] > v) {
        seq[r + 1] = seq[r];
        r -= 1;
      }
      seq[r + 1] = item;
    }
  }
  for (let q = 0; q < m; q++) ySorted[q] = d[seq[q]];
  // Pool-adjacent-violators on the sorted distances
  let blocks = 0;
  for (let q = 0; q < m; q++) {
    blockValue[blocks] = ySorted[q];
    blockWeight[blocks] = 1;
    blockSize[blocks] = 1;
    blocks += 1;
    while (blocks > 1 && blockValue[blocks - 2] > blockValue[blocks - 1]) {
      const a = blocks - 2;
      const b = blocks - 1;
      const wsum = blockWeight[a] + blockWeight[b];
      blockValue[a] = (blockValue[a] * blockWeight[a] + blockValue[b] * blockWeight[b]) / wsum;
      blockWeight[a] = wsum;
      blockSize[a] += blockSize[b];
      blocks -= 1;
    }
  }
  const dhat = new Float64Array(m);
  let q = 0;
  for (let b = 0; b < blocks; b++) {
    const value = blockValue[b];
    for (let c = 0; c < blockSize[b]; c++) dhat[seq[q++]] = value;
  }
  return dhat;
}

function stress1(d, dhat) {
  let num = 0;
  let den = 0;
  for (let p = 0; p < d.length; p++) {
    const r = d[p] - dhat[p];
    num += r * r;
    den += d[p] * d[p];
  }
  return den > 0 ? Math.sqrt(num / den) : 0;
}

/**
 * Guttman transform: X <- (1/n) B(X) X, with unit weights.
 * @private
 */
function guttman(X, d, dhat, pairs, n, k) {
  const { I, J, m } = pairs;
  const next = Array.from({ length: n }, () => new Float64Array(k));
  // B_ij = -dhat_ij / d_ij for i != j; B_ii = -sum_j B_ij
  for (let p = 0; p < m; p++) {
    if (!(d[p] > 0)) continue;
    const b = dhat[p] / d[p];
    const i = I[p];
    const j = J[p];
    const xi = X[i];
    const xj = X[j];
    const ni = next[i];
    const nj = next[j];
    for (let c = 0; c < k; c++) {
      const diff = b * (xi[c] - xj[c]);
      ni[c] += diff;
      nj[c] -= diff;
    }
  }
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < k; c++) next[i][c] /= n;
  }
  return next;
}

/**
 * One SMACOF run from a starting configuration.
 * @private
 */
function smacof(X0, pairs, n, k, maxIter, tol) {
  let X = X0.map((row) => Float64Array.from(row));
  let d = configurationDistances(X, pairs, k);
  let dhat = disparities(d, pairs);
  let stress = stress1(d, dhat);
  let iterations = 0;
  let converged = false;
  for (let it = 0; it < maxIter; it++) {
    iterations = it + 1;
    // Normalize the disparities so that their squares sum to that of the distances
    let ss = 0;
    let sd = 0;
    for (let p = 0; p < pairs.m; p++) {
      ss += dhat[p] * dhat[p];
      sd += d[p] * d[p];
    }
    if (ss > 0) {
      const f = Math.sqrt(sd / ss);
      for (let p = 0; p < pairs.m; p++) dhat[p] *= f;
    }
    X = guttman(X, d, dhat, pairs, n, k);
    d = configurationDistances(X, pairs, k);
    dhat = disparities(d, pairs);
    const next = stress1(d, dhat);
    const change = stress - next;
    stress = next;
    if (stress < 1e-12 || Math.abs(change) < tol) {
      converged = true;
      break;
    }
  }
  return { X, d, dhat, stress, iterations, converged };
}

/**
 * Centre, rotate to principal components, fix the signs and scale the axes.
 * @private
 */
function postProcess(X, n, k, sumSqDelta) {
  const means = new Float64Array(k);
  for (const row of X) for (let c = 0; c < k; c++) means[c] += row[c] / n;
  const centred = X.map((row) => Array.from(row, (v, c) => v - means[c]));
  // Rotation: eigenvectors of the k x k cross-product matrix
  const C = Array.from({ length: k }, () => new Array(k).fill(0));
  for (const row of centred) {
    for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) C[a][b] += row[a] * row[b];
  }
  let R;
  if (k === 1) {
    R = [[1]];
  } else {
    const { vectors } = eig(C);
    R = vectors.to2DArray ? vectors.to2DArray() : vectors;
  }
  const rotated = centred.map((row) =>
    Array.from({ length: k }, (_, c) => row.reduce((s, v, a) => s + v * R[a][c], 0)));
  // Sign: the largest absolute coordinate of each axis is positive
  for (let c = 0; c < k; c++) {
    let best = 0;
    for (const row of rotated) if (Math.abs(row[c]) > Math.abs(best)) best = row[c];
    if (best < 0) for (const row of rotated) row[c] = -row[c];
  }
  // Scale: sum of squared distances = sum of squared dissimilarities
  let sumSqD = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      let s = 0;
      for (let c = 0; c < k; c++) s += (rotated[i][c] - rotated[j][c]) ** 2;
      sumSqD += s;
    }
  }
  const f = sumSqD > 0 ? Math.sqrt(sumSqDelta / sumSqD) : 1;
  return rotated.map((row) => row.map((v) => v * f));
}

function validateDissimilarity(D) {
  const n = D.length;
  if (n < 3) throw new Error('NMDS: needs at least 3 objects');
  for (let i = 0; i < n; i++) {
    if (!Array.isArray(D[i]) && !ArrayBuffer.isView(D[i])) throw new Error('NMDS: dissimilarity must be a square matrix');
    if (D[i].length !== n) throw new Error('NMDS: dissimilarity must be a square matrix');
    for (let j = 0; j < n; j++) {
      const v = D[i][j];
      if (!Number.isFinite(v)) {
        throw new Error(`NMDS: dissimilarity [${i}][${j}] is ${v}; rows with no species give NaN Bray-Curtis dissimilarities, remove them`);
      }
      if (v < 0) throw new Error('NMDS: dissimilarities must be non-negative');
      if (Math.abs(v - D[j][i]) > 1e-12 * Math.max(1, Math.abs(v))) throw new Error('NMDS: dissimilarity must be symmetric');
    }
  }
}

/**
 * Fit non-metric multidimensional scaling.
 *
 * @param {number[][]|{dissimilarity: number[][]}} input - Rows of non-negative values (abundances), whose
 *   dissimilarities are computed with `metric`, or `{ dissimilarity }`, a precomputed symmetric matrix
 * @param {Object} [options]
 * @param {number} [options.k=2] - Number of dimensions
 * @param {string|Function} [options.metric='braycurtis'] - Dissimilarity for rows (a name of
 *   `ml.distances.getDistanceFunction`, or a function)
 * @param {number} [options.tries=20] - Starts: classical scaling, then random configurations
 * @param {number} [options.maxIter=200] - SMACOF iterations per try
 * @param {number} [options.tol=1e-7] - Stop a try when the stress changes by less than this
 * @param {number|null} [options.seed=null] - Seed of the random starts; null uses Math.random
 * @returns {{points: number[][], stress: number, converged: boolean, tries: number, stresses: number[],
 *   iterations: number, k: number, dissimilarity: number[][],
 *   shepard: {dissimilarity: number[], distance: number[], fitted: number[]}}}
 *   `stresses` holds each try's final stress; `shepard` the pairs sorted by dissimilarity
 */
export function fit(input, {
  k = 2,
  metric = 'braycurtis',
  tries = 20,
  maxIter = 200,
  tol = 1e-7,
  seed = null,
} = {}) {
  let D;
  if (input && !Array.isArray(input) && typeof input === 'object' && input.dissimilarity) {
    D = input.dissimilarity.map((row) => Array.from(row));
  } else if (Array.isArray(input)) {
    D = distanceMatrix(input, metric);
  } else {
    throw new Error('NMDS: pass rows of values, or { dissimilarity }');
  }
  validateDissimilarity(D);
  const n = D.length;
  if (!Number.isInteger(k) || k < 1 || k >= n) throw new Error(`NMDS: k must be an integer between 1 and ${n - 1}`);
  if (!Number.isInteger(tries) || tries < 1) throw new Error('NMDS: tries must be a positive integer');

  const pairs = pairOrder(D);
  let sumSqDelta = 0;
  for (let p = 0; p < pairs.m; p++) sumSqDelta += pairs.delta[p] ** 2;
  const rand = seed === null || seed === undefined ? Math.random : createRng(seed).float;

  let best = null;
  const stresses = [];
  for (let t = 0; t < tries; t++) {
    let X0;
    if (t === 0) {
      X0 = classicalScaling(D, k);
      // A degenerate start (all zero) cannot move under the Guttman transform
      if (X0.every((row) => row.every((v) => v === 0))) X0 = null;
    }
    if (!X0) {
      X0 = Array.from({ length: n }, () => Float64Array.from({ length: k }, () => rand() * 2 - 1));
    }
    const run = smacof(X0, pairs, n, k, maxIter, tol);
    stresses.push(run.stress);
    if (!best || run.stress < best.stress) best = run;
  }

  const points = postProcess(best.X, n, k, sumSqDelta);

  // Shepard diagram of the kept solution, on the final scale, sorted by dissimilarity
  const scale = (() => {
    const d = configurationDistances(points.map((r) => Float64Array.from(r)), pairs, k);
    return d;
  })();
  const dhatFinal = disparities(scale, pairs);
  const shepard = { dissimilarity: [], distance: [], fitted: [] };
  for (const p of pairs.order) {
    shepard.dissimilarity.push(pairs.delta[p]);
    shepard.distance.push(scale[p]);
    shepard.fitted.push(dhatFinal[p]);
  }

  return {
    points,
    stress: stress1(scale, dhatFinal),
    converged: best.converged,
    iterations: best.iterations,
    tries,
    stresses,
    k,
    dissimilarity: D,
    shepard,
  };
}

/**
 * Species scores as weighted averages of the site scores, as vegan's
 * `wascores(points, x, expand)`. With `expand`, each axis is stretched about
 * its weighted mean so that the weighted variance of the species scores
 * equals that of the site scores (weighted averages shrink towards the
 * centre).
 * @param {number[][]} points - Site scores (n x k)
 * @param {number[][]} X - Abundances (n sites x p species), non-negative
 * @param {Object} [options]
 * @param {boolean} [options.expand=true]
 * @returns {number[][]} Species scores (p x k); NaN for a species absent from every site
 */
export function wascores(points, X, { expand = true } = {}) {
  const n = points.length;
  const k = points[0]?.length ?? 0;
  const p = X[0]?.length ?? 0;
  const colSums = new Float64Array(p);
  const rowSums = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < p; j++) {
      colSums[j] += X[i][j];
      rowSums[i] += X[i][j];
    }
  }
  const wa = Array.from({ length: p }, () => new Array(k).fill(0));
  for (let j = 0; j < p; j++) {
    for (let c = 0; c < k; c++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += X[i][j] * points[i][c];
      wa[j][c] = colSums[j] > 0 ? s / colSums[j] : NaN;
    }
  }
  if (!expand) return wa;
  // Weighted variance with normalized weights (vegan's cov.wt times 1 - sum w^2)
  const weightedVar = (values, weights) => {
    let wsum = 0;
    for (let i = 0; i < values.length; i++) if (weights[i] > 0 && Number.isFinite(values[i])) wsum += weights[i];
    let mean = 0;
    for (let i = 0; i < values.length; i++) if (weights[i] > 0 && Number.isFinite(values[i])) mean += (weights[i] / wsum) * values[i];
    let v = 0;
    for (let i = 0; i < values.length; i++) {
      if (weights[i] > 0 && Number.isFinite(values[i])) v += (weights[i] / wsum) * (values[i] - mean) ** 2;
    }
    return { mean, v };
  };
  for (let c = 0; c < k; c++) {
    const sites = weightedVar(points.map((r) => r[c]), rowSums);
    const species = weightedVar(wa.map((r) => r[c]), colSums);
    const mul = species.v > 0 ? Math.sqrt(sites.v / species.v) : 1;
    for (let j = 0; j < p; j++) {
      if (Number.isFinite(wa[j][c])) wa[j][c] = species.mean + (wa[j][c] - species.mean) * mul;
    }
  }
  return wa;
}

export default { fit, isotonic, wascores };
