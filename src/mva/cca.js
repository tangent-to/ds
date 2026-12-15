/**
 * Canonical correspondence analysis (CCA; ter Braak, 1986), as vegan's
 * `cca(Y ~ X)`: correspondence analysis constrained by explanatory variables.
 *
 * Not canonical correlation analysis, which is `mva.cancor` / `mva.CanCor`.
 *
 * CCA is to correspondence analysis what RDA is to PCA. Following Legendre and
 * Legendre (2012, section 11.2), with P = Y / N, row weights r and column
 * weights c:
 *
 *   Qbar = D_r^(-1/2) (P - r c') D_c^(-1/2)                     (as in CA)
 *   Xw   = D_r^(1/2) (X - weighted means of X)                  (weighted, centred)
 *   Qhat = Xw (Xw' Xw)^-1 Xw' Qbar = U W U2'                     (weighted regression, SVD)
 *
 * The constrained eigenvalues are the squared singular values of Qhat; their
 * sum is the constrained inertia. The residuals Qbar - Qhat, ordinated as in
 * CA, give the unconstrained axes. Raw scores, vegan's `CCA$u`, `$v`, `$wa`,
 * `$biplot`:
 *
 * - species: v = D_c^(-1/2) U2
 * - sites as linear combinations of the predictors ("lc"): u = D_r^(-1/2) U
 * - sites as weighted averages of the species ("wa"): D_r^(-1/2) Qbar U2 W^(-1)
 * - predictors ("biplot"): weighted correlations (weights r) of each predictor with u
 *
 * Scaling 1 multiplies the site scores and the biplot scores by sqrt(eigenvalue)
 * and leaves the species; scaling 2 multiplies the species and leaves the
 * sites and the biplot, as vegan's `scores()` up to its constants.
 */

import { Matrix, solveLeastSquares, svd } from '../core/linalg.js';
import { prepareX, attachSourceRows } from '../core/table.js';
import { createRng } from '@tangent.to/proba';
import { normalizeScaling, toScoreObjects, toLoadingObjects } from './scaling.js';

/** Singular values below this share of the largest count as zero (dropped axes). */
const RANK_TOLERANCE = 1e-10;

/** True for a table `{ data, response, predictors }` (aliases `responses`, `Y`, `X`). */
function isTableSpec(Y) {
  return Y && typeof Y === 'object' && !Array.isArray(Y) &&
    (Y.data || Y.response || Y.responses || Y.predictors || Y.Y);
}

/**
 * Response and predictor matrices of a table; rows missing a value in either
 * dropped when `omit_missing`.
 * @private
 */
function tableMatrices(opts, omitMissing) {
  const data = opts.data;
  const responseCols = opts.response || opts.responses || opts.Y;
  const predictorCols = opts.predictors || opts.X;
  if (!data || !responseCols || !predictorCols) {
    throw new Error('CCA.fit requires data, response columns (the species), and predictor columns.');
  }
  const responseList = Array.isArray(responseCols) ? responseCols : [responseCols];
  const predictorList = Array.isArray(predictorCols) ? predictorCols : [predictorCols];
  const responsePrep = prepareX({ columns: responseList, data, naOmit: omitMissing });
  const predictorPrep = prepareX({ columns: predictorList, data: responsePrep.rows, naOmit: omitMissing });
  const responseAligned = prepareX({ columns: responseList, data: predictorPrep.rows, naOmit: false });
  return {
    Y: responseAligned.X,
    X: predictorPrep.X,
    prepared: predictorPrep,
    responseNames: responseAligned.columns.map(String),
    predictorNames: predictorPrep.columns.map(String),
  };
}

/**
 * Check the species table: finite, non-negative, no empty row or column.
 * @private
 */
function checkTable(Y) {
  const n = Y.length;
  if (n < 3) throw new Error('CCA: need at least 3 rows');
  const p = Y[0].length;
  if (p < 2) throw new Error('CCA: need at least 2 response columns (species)');
  const rowSums = new Array(n).fill(0);
  const colSums = new Array(p).fill(0);
  for (let i = 0; i < n; i++) {
    if (Y[i].length !== p) throw new Error('CCA: all rows must have the same number of columns');
    for (let j = 0; j < p; j++) {
      const v = Y[i][j];
      if (!Number.isFinite(v)) throw new Error(`CCA: response value at row ${i + 1}, column ${j + 1} is not a finite number`);
      if (v < 0) throw new Error(`CCA: the response table must be non-negative (counts or abundances); found ${v} at row ${i + 1}, column ${j + 1}`);
      rowSums[i] += v;
      colSums[j] += v;
    }
  }
  const emptyRows = rowSums.map((s, i) => (s > 0 ? null : i + 1)).filter((i) => i !== null);
  if (emptyRows.length) {
    throw new Error(`CCA: row(s) ${emptyRows.join(', ')} sum to zero; remove the empty rows (vegan refuses them too)`);
  }
  const emptyCols = colSums.map((s, j) => (s > 0 ? null : j + 1)).filter((j) => j !== null);
  if (emptyCols.length) {
    throw new Error(`CCA: column(s) ${emptyCols.join(', ')} sum to zero; remove the empty columns`);
  }
  return { n, p, rowSums, colSums };
}

/** Numerical rank of a matrix (singular values above a scaled tolerance). @private */
function numericRank(M) {
  const { s } = svd(M);
  const maxSv = s.reduce((a, b) => Math.max(a, b), 0);
  if (maxSv === 0) return 0;
  const tol = Math.max(M.length, M[0].length) * 2.220446049250313e-16 * maxSv;
  return s.filter((v) => v > tol).length;
}

/** Projection of the columns of Q on the column space of Xw. @private */
function project(Xw, Q) {
  const beta = solveLeastSquares(new Matrix(Xw), new Matrix(Q));
  return new Matrix(Xw).mmul(beta).to2DArray();
}

/** SVD of an n x p matrix, keeping the axes above the rank tolerance. @private */
function axes(M) {
  const { U, s, V } = svd(M);
  const maxSv = s.length ? s[0] : 0;
  const k = maxSv > 0 ? s.filter((sv) => sv > maxSv * RANK_TOLERANCE).length : 0;
  return { U, V, s: s.slice(0, k), k };
}

/**
 * Fit a canonical correspondence analysis.
 *
 * @param {number[][]|{data: Array<Object>|Object, response: string|string[], predictors: string|string[],
 *   scaling?: 1|2, omit_missing?: boolean}} Y - Non-negative species table (rows: sites), or
 *   `{ data, response, predictors }`
 * @param {number[][]|null} [X] - Numeric predictor matrix (rows: sites), with a species matrix
 * @param {Object} [options]
 * @param {1|2} [options.scaling=2] - 1 preserves the distances between sites, 2 between species
 * @param {boolean} [options.omit_missing=true] - Table fits: drop rows with a missing value
 * @param {string[]} [options.responseNames] - Species names, with matrices
 * @param {string[]} [options.predictorNames] - Predictor names, with matrices
 * @returns {Object} The model: `scores` (sites as weighted averages, `{ cca1, ... }`), `lcScores` (sites as
 *   linear combinations of the predictors), `loadings` (species, `{ variable, cca1, ... }`), `constraintScores`
 *   (predictor arrows, `{ variable, cca1, ... }`), `eigenvalues` (constrained), `unconstrainedEigenvalues`,
 *   `varianceExplained` (share of the constrained inertia per axis), `totalInertia`, `constrainedInertia`,
 *   `residualInertia`, `constrainedProportion`, `dfModel`, `dfResidual`, `pseudoF`, the raw matrices
 *   (`rawScores` = vegan's `CCA$wa`, `rawLcScores` = `$u`, `rawLoadings` = `$v`, `rawConstraintScores` =
 *   `$biplot`, `unconstrained.rawScores` / `rawLoadings` = `CA$u` / `CA$v`) and `scaling`
 *
 * @example
 * const model = mva.cca.fit({ data: sites, response: species, predictors: ['pH', 'N'] });
 * model.constrainedProportion;  // share of the total inertia the predictors explain
 * model.eigenvalues;            // one constrained axis per predictor (at most)
 */
export function fit(Y, X = null, options = {}) {
  let opts = options;
  let responseMatrix = Y;
  let predictorMatrix = X;
  let sourcePrepared = null;
  let responseNames = Array.isArray(options.responseNames) ? options.responseNames.map(String) : null;
  let predictorNames = Array.isArray(options.predictorNames) ? options.predictorNames.map(String) : null;

  if (isTableSpec(Y)) {
    opts = { ...options, ...Y };
    const omitMissing = opts.omit_missing !== undefined ? opts.omit_missing
      : (opts.naOmit !== undefined ? opts.naOmit : true);
    const table = tableMatrices(opts, omitMissing);
    responseMatrix = table.Y;
    predictorMatrix = table.X;
    sourcePrepared = table.prepared;
    responseNames = table.responseNames;
    predictorNames = table.predictorNames;
  }
  if (!responseMatrix || !predictorMatrix) {
    throw new Error('CCA.fit requires a species table and a predictor matrix.');
  }

  const scaling = normalizeScaling(opts.scaling ?? 2);
  const Ydata = responseMatrix.map((row) => (Array.isArray(row) ? row.map(Number) : [Number(row)]));
  const Xdata = predictorMatrix.map((row) => (Array.isArray(row) ? row.map(Number) : [Number(row)]));
  const { n, p, rowSums, colSums } = checkTable(Ydata);
  if (Xdata.length !== n) throw new Error('CCA: the species table and the predictors must have the same rows');
  const q = Xdata[0].length;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < q; j++) {
      if (!Number.isFinite(Xdata[i][j])) {
        throw new Error(`CCA: predictor value at row ${i + 1}, column ${j + 1} is not a finite number (factors must be coded as numbers or dummy columns)`);
      }
    }
  }

  const grand = rowSums.reduce((a, b) => a + b, 0);
  const r = rowSums.map((s) => s / grand);
  const c = colSums.map((s) => s / grand);
  const sqrtR = r.map(Math.sqrt);
  const sqrtC = c.map(Math.sqrt);

  // Qbar, as in CA
  const Q = Ydata.map((row, i) => row.map((v, j) => (v / grand - r[i] * c[j]) / (sqrtR[i] * sqrtC[j])));
  let totalInertia = 0;
  for (const row of Q) for (const v of row) totalInertia += v * v;

  // Weighted, centred predictors
  const xMeans = Array.from({ length: q }, (_, j) => Xdata.reduce((s, row, i) => s + r[i] * row[j], 0));
  const Xc = Xdata.map((row) => row.map((v, j) => v - xMeans[j]));
  const Xw = Xc.map((row, i) => row.map((v) => v * sqrtR[i]));
  const rank = numericRank(Xw);
  if (rank === 0) throw new Error('CCA: the predictors are constant');
  if (n < rank + 2) throw new Error('CCA: need more sites than independent predictors plus one');

  // Weighted regression of Qbar on the predictors; constrained and residual parts
  const fitted = project(Xw, Q);
  const residual = Q.map((row, i) => row.map((v, j) => v - fitted[i][j]));

  const con = axes(fitted);
  const k = Math.min(con.k, rank);
  const singularValues = con.s.slice(0, k);
  const eigenvalues = singularValues.map((sv) => sv * sv);
  const constrainedInertia = eigenvalues.reduce((a, b) => a + b, 0);
  const residualInertia = totalInertia - constrainedInertia;

  const lc = Array.from({ length: n }, (_, i) => Array.from({ length: k }, (_, a) => con.U.get(i, a) / sqrtR[i]));
  const species = Array.from({ length: p }, (_, j) => Array.from({ length: k }, (_, a) => con.V.get(j, a) / sqrtC[j]));
  // wa = D_r^-1/2 Qbar U2 W^-1
  const wa = Array.from({ length: n }, (_, i) => Array.from({ length: k }, (_, a) => {
    let sum = 0;
    for (let j = 0; j < p; j++) sum += Q[i][j] * con.V.get(j, a);
    return sum / (singularValues[a] * sqrtR[i]);
  }));
  // Predictor arrows: weighted correlations with the lc scores (weighted mean 0, weighted variance 1)
  const biplot = Array.from({ length: q }, (_, j) => {
    const ss = Xc.reduce((s, row, i) => s + r[i] * row[j] * row[j], 0);
    return Array.from({ length: k }, (_, a) => {
      if (ss === 0) return 0;
      let cov = 0;
      for (let i = 0; i < n; i++) cov += r[i] * Xc[i][j] * lc[i][a];
      return cov / Math.sqrt(ss);
    });
  });

  // Sign convention, as CA: the largest absolute species score of each axis is positive
  for (let a = 0; a < k; a++) {
    let maxAbs = 0;
    let sign = 1;
    for (let j = 0; j < p; j++) {
      if (Math.abs(species[j][a]) > maxAbs) {
        maxAbs = Math.abs(species[j][a]);
        sign = Math.sign(species[j][a]) || 1;
      }
    }
    if (sign < 0) {
      for (const M of [lc, wa, species, biplot]) for (const row of M) row[a] = -row[a];
    }
  }

  // Unconstrained axes, on the residuals, as in CA
  const res = axes(residual);
  const unconstrainedEigenvalues = res.s.map((sv) => sv * sv);
  const unconstrained = {
    eigenvalues: unconstrainedEigenvalues,
    rawScores: Array.from({ length: n }, (_, i) => Array.from({ length: res.k }, (_, a) => res.U.get(i, a) / sqrtR[i])),
    rawLoadings: Array.from({ length: p }, (_, j) => Array.from({ length: res.k }, (_, a) => res.V.get(j, a) / sqrtC[j])),
  };

  const half = singularValues;
  const siteFactors = scaling === 1 ? half.slice() : new Array(k).fill(1);
  const loadingFactors = scaling === 2 ? half.slice() : new Array(k).fill(1);
  const scale = (M, f) => M.map((row) => row.map((v, a) => v * f[a]));

  const speciesNames = responseNames && responseNames.length === p
    ? responseNames : Array.from({ length: p }, (_, j) => `sp${j + 1}`);
  const predictorNamesFinal = predictorNames && predictorNames.length === q
    ? predictorNames : Array.from({ length: q }, (_, j) => `x${j + 1}`);

  const scores = toScoreObjects(scale(wa, siteFactors), 'cca');
  const loadings = toLoadingObjects(scale(species, loadingFactors), speciesNames, 'cca');
  const constraintScores = toLoadingObjects(scale(biplot, siteFactors), predictorNamesFinal, 'cca');

  const dfModel = rank;
  const dfResidual = n - rank - 1;
  const pseudoF = residualInertia > 0 ? (constrainedInertia / dfModel) / (residualInertia / dfResidual) : NaN;

  const model = {
    ordination: 'cca',
    scores,
    lcScores: toScoreObjects(scale(lc, siteFactors), 'cca'),
    loadings,
    constraintScores,
    // RDA-compatible names, for plot.ordiplot's triplot
    canonicalScores: scores,
    canonicalLoadings: loadings,
    predictorCorrelations: constraintScores,
    eigenvalues,
    unconstrainedEigenvalues,
    varianceExplained: eigenvalues.map((e) => e / constrainedInertia),
    totalInertia,
    constrainedInertia,
    residualInertia,
    constrainedProportion: constrainedInertia / totalInertia,
    constrainedVariance: constrainedInertia / totalInertia,
    dfModel,
    dfResidual,
    pseudoF,
    scaling,
    siteFactors,
    loadingFactors,
    singularValues,
    rawScores: wa,
    rawLcScores: lc,
    rawLoadings: species,
    rawConstraintScores: biplot,
    unconstrained,
    rowWeights: r,
    columnWeights: c,
    predictorMeans: xMeans,
    responseNames: speciesNames,
    predictorNames: predictorNamesFinal,
    n,
    p: q,
    q: p,
  };

  // Kept for permutationTest(); non-enumerable so JSON skips it
  Object.defineProperty(model, '_work', { value: { Q, Xw }, enumerable: false });
  attachSourceRows(model, sourcePrepared);
  return model;
}

/**
 * Permutation test of the constrained inertia, as vegan's `anova.cca` on a
 * CCA: the rows of Qbar are permuted, the weighted predictors are kept, and
 * pseudo-F = (constrained inertia / dfModel) / (residual inertia /
 * dfResidual). The p-value is `(1 + #{F* >= F}) / (permutations + 1)`.
 *
 * @param {Object} model - A model from `fit()`
 * @param {Object} [options]
 * @param {number} [options.permutations=999]
 * @param {number} [options.seed=42]
 * @returns {Object} `{ pseudoF, pValue, permutations, dfModel, dfResidual, constrainedInertia,
 *   residualInertia, totalInertia, constrainedProportion, eigenvalues }`
 */
export function permutationTest(model, options = {}) {
  const permutations = options.permutations ?? 999;
  const seed = options.seed ?? 42;
  const work = model && model._work;
  if (!work) {
    throw new Error('CCA.permutationTest requires a model from cca.fit() (the working matrices are missing).');
  }
  const { Q, Xw } = work;
  const n = Q.length;
  const { dfModel, dfResidual, totalInertia } = model;
  const XwM = new Matrix(Xw);
  const B = solveLeastSquares(XwM, Matrix.eye(n)); // (Xw'Xw)^-1 Xw'
  const explained = (rows) => {
    const R = new Matrix(rows);
    const fittedM = XwM.mmul(B.mmul(R)).to2DArray();
    let ss = 0;
    for (const row of fittedM) for (const v of row) ss += v * v;
    return ss;
  };
  const fStat = (ss) => (ss / dfModel) / ((totalInertia - ss) / dfResidual);
  const observed = explained(Q);
  const Fobs = fStat(observed);

  const rand = createRng(seed).float;
  const idx = Array.from({ length: n }, (_, i) => i);
  let ge = 0;
  for (let b = 0; b < permutations; b++) {
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    if (fStat(explained(idx.map((i) => Q[i]))) >= Fobs - 1e-9) ge++;
  }
  return {
    pseudoF: Fobs,
    pValue: (ge + 1) / (permutations + 1),
    permutations,
    dfModel,
    dfResidual,
    constrainedInertia: observed,
    residualInertia: totalInertia - observed,
    totalInertia,
    constrainedProportion: observed / totalInertia,
    eigenvalues: model.eigenvalues,
  };
}

export default { fit, permutationTest };
