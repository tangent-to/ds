/**
 * Principal coordinates analysis (PCoA), or classical metric
 * multidimensional scaling, as R's `cmdscale` and vegan's `wcmdscale`.
 *
 * PCA works on Euclidean distances between rows. PCoA accepts any
 * dissimilarity, such as Bray-Curtis between communities, and finds
 * coordinates whose Euclidean distances reproduce it as well as possible
 * (Gower, 1966; Legendre and Legendre, 2012, section 9.3).
 *
 * Steps: A = -D²/2; Gower-centre A so that its rows and columns sum to zero;
 * take the eigenvectors of the centred matrix, each scaled by the square root
 * of its eigenvalue. A non-Euclidean dissimilarity (Bray-Curtis among them)
 * gives negative eigenvalues: their axes are dropped, and the model reports
 * them so that the share of the variation shown can be judged.
 */

import { eig } from '../core/linalg.js';
import { asArray } from '../core/matrix.js';
import { prepareX } from '../core/table.js';
import { distanceMatrix } from '../ml/distances.js';

/** Relative tolerance below which an eigenvalue counts as zero. */
const ZERO = 1e-10;

function checkDissimilarity(D) {
  const n = D.length;
  if (n < 2) throw new Error('PCoA: needs at least two rows');
  for (let i = 0; i < n; i++) {
    if (!Array.isArray(D[i]) || D[i].length !== n) {
      throw new Error('PCoA: the dissimilarity must be a square matrix');
    }
    for (let j = 0; j < n; j++) {
      const d = D[i][j];
      if (!Number.isFinite(d)) {
        throw new Error(`PCoA: dissimilarity [${i}][${j}] is ${d}; empty rows give NaN with Bray-Curtis or Jaccard`);
      }
      if (Math.abs(d - D[j][i]) > 1e-9 * Math.max(1, Math.abs(d))) {
        throw new Error('PCoA: the dissimilarity matrix must be symmetric');
      }
    }
  }
}

/**
 * Pearson correlation of each column of Y with each axis: arrows for a biplot.
 * @private
 */
function correlations(Y, points) {
  const n = Y.length;
  const p = Y[0].length;
  const k = points[0]?.length ?? 0;
  const mean = (col) => col.reduce((a, b) => a + b, 0) / n;
  const out = [];
  for (let j = 0; j < p; j++) {
    const y = Y.map((row) => row[j]);
    const my = mean(y);
    const sy = Math.sqrt(y.reduce((s, v) => s + (v - my) ** 2, 0));
    const row = [];
    for (let a = 0; a < k; a++) {
      const x = points.map((pt) => pt[a]);
      const mx = mean(x);
      const sx = Math.sqrt(x.reduce((s, v) => s + (v - mx) ** 2, 0));
      let cov = 0;
      for (let i = 0; i < n; i++) cov += (y[i] - my) * (x[i] - mx);
      row.push(sy > 0 && sx > 0 ? cov / (sy * sx) : 0);
    }
    out.push(row);
  }
  return out;
}

/**
 * Fit a principal coordinates analysis.
 * @param {number[][]|{data: Array<Object>|Object, columns: string[], omit_missing?: boolean}|{dissimilarity: number[][]}} input -
 *   Rows (dissimilarities computed with `metric`), a table, or `{ dissimilarity }`, a symmetric matrix
 * @param {Object} [options]
 * @param {string|Function} [options.metric='euclidean'] - Dissimilarity between rows, a name of
 *   `ml.distances.getDistanceFunction` ('braycurtis', 'jaccard', 'gower'...) or a function (a, b) => number
 * @param {number|null} [options.k=null] - Axes to keep; null keeps every axis with a positive eigenvalue
 * @returns {Object} `{ points, eigenvalues, positiveEigenvalues, varianceExplained, negativeEigenvalues,
 *   negativeShare, correlations, featureNames, n, metric }`. `eigenvalues` are those of the
 *   Gower-centred matrix (R's `cmdscale(d, eig = TRUE)$eig`); `varianceExplained` is each kept
 *   eigenvalue over the sum of the positive ones; `negativeShare` is the sum of the negative eigenvalues
 *   over that of the positive ones, in absolute value; `correlations` (rows given) correlate each column
 *   with each axis.
 */
export function fit(input, { metric = 'euclidean', k = null } = {}) {
  let D;
  let Y = null;
  let featureNames = null;

  if (input && !Array.isArray(input) && typeof input === 'object' && input.dissimilarity) {
    D = input.dissimilarity.map((row) => [...row]);
  } else if (input && !Array.isArray(input) && typeof input === 'object' && (input.data || input.columns || input.X)) {
    const prepared = prepareX({
      data: input.data,
      columns: input.columns || input.X,
      omit_missing: input.omit_missing !== undefined ? input.omit_missing : true,
    });
    Y = prepared.X;
    featureNames = prepared.columns;
  } else if (Array.isArray(input)) {
    Y = input;
    featureNames = (Y[0] || []).map((_, j) => `var${j + 1}`);
  } else {
    throw new Error('PCoA: pass rows, { data, columns }, or { dissimilarity }');
  }
  if (Y) D = distanceMatrix(Y, metric);
  checkDissimilarity(D);

  const n = D.length;
  // A = -D²/2, then Gower centring: G = (I - 11'/n) A (I - 11'/n)
  const A = D.map((row) => row.map((d) => -0.5 * d * d));
  const rowMeans = A.map((row) => row.reduce((s, v) => s + v, 0) / n);
  const grand = rowMeans.reduce((s, v) => s + v, 0) / n;
  const G = A.map((row, i) => row.map((v, j) => v - rowMeans[i] - rowMeans[j] + grand));
  // Exact symmetry for the symmetric eigensolver
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const m = (G[i][j] + G[j][i]) / 2;
      G[i][j] = m;
      G[j][i] = m;
    }
  }

  const { values, vectors } = eig(G);
  const V = asArray(vectors);
  const largest = Math.max(...values.map(Math.abs), 0);
  const tol = ZERO * Math.max(1, largest);
  const eigenvalues = values.map((v) => (Math.abs(v) < tol ? 0 : v));
  const positive = eigenvalues.filter((v) => v > 0);
  const negative = eigenvalues.filter((v) => v < 0);
  const positiveSum = positive.reduce((s, v) => s + v, 0);
  const negativeSum = negative.reduce((s, v) => s + v, 0);

  // Axes with a negative eigenvalue would need imaginary coordinates: never kept
  const kept = k === null ? positive.length : Math.min(k, positive.length);
  const points = Array.from({ length: n }, (_, i) =>
    Array.from({ length: kept }, (_, a) => V[i][a] * Math.sqrt(eigenvalues[a])));
  // A sign convention, so that refits agree: the largest coordinate of each axis is positive
  for (let a = 0; a < kept; a++) {
    let at = 0;
    for (let i = 1; i < n; i++) if (Math.abs(points[i][a]) > Math.abs(points[at][a])) at = i;
    if (points[at][a] < 0) for (let i = 0; i < n; i++) points[i][a] = -points[i][a];
  }

  return {
    points,
    eigenvalues,
    positiveEigenvalues: positive.slice(0, kept),
    varianceExplained: positive.slice(0, kept).map((v) => v / positiveSum),
    negativeEigenvalues: negative,
    negativeShare: positiveSum > 0 ? Math.abs(negativeSum) / positiveSum : 0,
    correlations: Y ? correlations(Y, points) : null,
    featureNames,
    n,
    metric: typeof metric === 'function' ? 'custom' : metric,
  };
}

export default { fit };
