/**
 * Correspondence analysis (CA) of a contingency or community table, as
 * vegan's unconstrained `cca(Y)`.
 *
 * CA ordinates the rows (sites) and columns (species) of a table of
 * non-negative counts or abundances so that the chi-square distances between
 * the profiles are preserved. Following Legendre and Legendre (2012, section
 * 9.2), with P = Y / N, row weights r and column weights c:
 *
 *   Qbar = D_r^(-1/2) (P - r c') D_c^(-1/2) = U W U2'
 *
 * The eigenvalues are the squared singular values; their sum is the total
 * inertia, the chi-square statistic of the table divided by N. Species scores
 * are V = D_c^(-1/2) U2 and site scores V_hat = D_r^(-1/2) U (weighted
 * orthonormal, vegan's `CA$v` and `CA$u`).
 *
 * - Scaling 1 (distances between sites): sites F = V_hat Lambda^(1/2), species V.
 *   Sites lie at the centroids (weighted averages) of the species.
 * - Scaling 2 (distances between species): sites V_hat, species F_hat = V Lambda^(1/2).
 *   Species lie at the centroids of the sites.
 */

import { svd } from '../core/linalg.js';
import { prepareX, attachSourceRows } from '../core/table.js';
import { normalizeScaling, toScoreObjects, toLoadingObjects } from './scaling.js';

/** Singular values below this share of the largest count as zero (dropped axes). */
const RANK_TOLERANCE = 1e-10;

/**
 * Check a table for CA: finite, non-negative, no empty row or column.
 * @private
 */
function checkTable(Y) {
  const n = Y.length;
  if (n < 2) throw new Error('CA: need at least 2 rows');
  const p = Y[0].length;
  if (p < 2) throw new Error('CA: need at least 2 columns');
  const rowSums = new Array(n).fill(0);
  const colSums = new Array(p).fill(0);
  for (let i = 0; i < n; i++) {
    if (Y[i].length !== p) throw new Error('CA: all rows must have the same number of columns');
    for (let j = 0; j < p; j++) {
      const v = Y[i][j];
      if (!Number.isFinite(v)) throw new Error(`CA: value at row ${i + 1}, column ${j + 1} is not a finite number`);
      if (v < 0) throw new Error(`CA: the table must be non-negative (counts or abundances); found ${v} at row ${i + 1}, column ${j + 1}`);
      rowSums[i] += v;
      colSums[j] += v;
    }
  }
  const emptyRows = rowSums.map((s, i) => (s > 0 ? null : i + 1)).filter((i) => i !== null);
  if (emptyRows.length) {
    throw new Error(`CA: row(s) ${emptyRows.join(', ')} sum to zero; remove the empty rows (vegan refuses them too)`);
  }
  const emptyCols = colSums.map((s, j) => (s > 0 ? null : j + 1)).filter((j) => j !== null);
  if (emptyCols.length) {
    throw new Error(`CA: column(s) ${emptyCols.join(', ')} sum to zero; remove the empty columns`);
  }
  return { n, p, rowSums, colSums };
}

/**
 * Fit a correspondence analysis.
 *
 * @param {number[][]|Object} Y - Non-negative table (rows: sites, columns: species), or
 *   `{ data, columns }` (an array of row objects or an Arquero table)
 * @param {Object} [options]
 * @param {1|2} [options.scaling=2] - 1 preserves the distances between sites, 2 between species
 * @param {string[]} [options.columns] - Columns to use with a table, or names for a matrix's columns
 * @param {boolean} [options.omit_missing=true] - Table fits: drop rows with a missing value
 * @returns {Object} `{ eigenvalues, totalInertia, varianceExplained, scores, loadings, rawScores, rawLoadings,
 *   rowWeights, columnWeights, singularValues, scaling, featureNames, nSamples }`; `scores` are the sites
 *   (`{ ca1, ca2, ... }` per row) and `loadings` the species (`{ variable, ca1, ... }`) in the chosen scaling,
 *   `rawScores` and `rawLoadings` the unscaled matrices (vegan's `CA$u` and `CA$v`)
 *
 * @example
 * const model = mva.ca.fit([[10, 0, 5], [2, 8, 1], [0, 3, 9]]);
 * model.eigenvalues;   // two axes: min(3, 3) - 1
 * model.totalInertia;  // chi-square of the table / grand total
 */
export function fit(Y, options = {}) {
  let input = Y;
  let opts = options;
  if (Y && typeof Y === 'object' && !Array.isArray(Y) && (Y.data || Y.columns || Y.X)) {
    opts = { ...Y, ...options };
    input = Y;
  }

  const { scaling = 2, columns = null, omit_missing = true } = opts;
  const appliedScaling = normalizeScaling(scaling);

  let data;
  let featureNames = null;
  let sourcePrepared = null;
  const isDescriptor = input && typeof input === 'object' && !Array.isArray(input);
  const isRows = Array.isArray(input) && input.length > 0 && typeof input[0] === 'object' && !Array.isArray(input[0]);
  if (isDescriptor || isRows) {
    const prepared = prepareX({
      columns: isDescriptor ? (input.columns || input.X || columns) : columns,
      data: isDescriptor ? input.data : input,
      naOmit: omit_missing,
    });
    data = prepared.X;
    sourcePrepared = prepared;
    featureNames = prepared.columns ? prepared.columns.map(String) : null;
  } else if (Array.isArray(input)) {
    data = input.map((row) => (Array.isArray(row) ? row.map(Number) : [Number(row)]));
    if (Array.isArray(columns) && columns.length) featureNames = columns.map(String);
  } else {
    throw new Error('CA: pass a numeric matrix, or { data, columns }');
  }

  const { n, p, rowSums, colSums } = checkTable(data);
  const grand = rowSums.reduce((a, b) => a + b, 0);
  const r = rowSums.map((s) => s / grand);
  const c = colSums.map((s) => s / grand);
  const sqrtR = r.map(Math.sqrt);
  const sqrtC = c.map(Math.sqrt);

  // Qbar = D_r^-1/2 (P - r c') D_c^-1/2
  const Q = data.map((row, i) =>
    row.map((v, j) => (v / grand - r[i] * c[j]) / (sqrtR[i] * sqrtC[j]))
  );
  let totalInertia = 0;
  for (const row of Q) for (const v of row) totalInertia += v * v;

  const { U, s, V } = svd(Q);
  const maxSv = s.length ? s[0] : 0;
  const k = s.filter((sv) => sv > maxSv * RANK_TOLERANCE).length;
  const singularValues = s.slice(0, k);
  const eigenvalues = singularValues.map((sv) => sv * sv);
  const varianceExplained = eigenvalues.map((e) => e / totalInertia);

  // Sites V_hat = D_r^-1/2 U, species V = D_c^-1/2 U2, signs fixed so that the
  // largest absolute species score of each axis is positive
  const sites = Array.from({ length: n }, (_, i) => Array.from({ length: k }, (_, a) => U.get(i, a) / sqrtR[i]));
  const species = Array.from({ length: p }, (_, j) => Array.from({ length: k }, (_, a) => V.get(j, a) / sqrtC[j]));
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
      for (const row of sites) row[a] = -row[a];
      for (const row of species) row[a] = -row[a];
    }
  }

  const half = singularValues; // Lambda^1/2
  const siteFactors = appliedScaling === 1 ? half.slice() : new Array(k).fill(1);
  const loadingFactors = appliedScaling === 2 ? half.slice() : new Array(k).fill(1);
  const scaledSites = sites.map((row) => row.map((v, a) => v * siteFactors[a]));
  const scaledSpecies = species.map((row) => row.map((v, a) => v * loadingFactors[a]));

  const variableNames = Array.isArray(featureNames) && featureNames.length === p
    ? featureNames
    : Array.from({ length: p }, (_, j) => `var${j + 1}`);

  const model = {
    method: 'ca',
    eigenvalues,
    totalInertia,
    varianceExplained,
    scaling: appliedScaling,
    siteFactors,
    loadingFactors,
    scores: toScoreObjects(scaledSites, 'ca'),
    loadings: toLoadingObjects(scaledSpecies, variableNames, 'ca'),
    rawScores: sites,
    rawLoadings: species,
    rowWeights: r,
    columnWeights: c,
    singularValues,
    featureNames: variableNames,
    nSamples: n,
  };
  attachSourceRows(model, sourcePrepared);
  return model;
}

/**
 * Scores of new sites (supplementary rows) on the fitted axes, by the
 * transition formula: a new site lies at the weighted average of the species
 * scores of scaling 1, divided by sqrt(eigenvalue) in scaling 2. A training
 * row gets back its own score.
 *
 * @param {Object} model - Fitted CA model
 * @param {number[][]|Object} Y - New rows on the fitted species (same column order), or `{ data, columns }`
 *   (columns default to the fitted ones)
 * @returns {Array<Object>} `{ ca1, ca2, ... }` per row
 */
export function transform(model, Y) {
  let data = Y;
  const isRows = Array.isArray(Y) && Y.length > 0 && typeof Y[0] === 'object' && !Array.isArray(Y[0]);
  if (isRows || (Y && typeof Y === 'object' && !Array.isArray(Y) && (Y.data || Y.columns || Y.X))) {
    const opts = isRows ? { data: Y } : Y;
    data = prepareX({
      columns: opts.columns ?? opts.X ?? model.featureNames,
      data: opts.data,
      naOmit: opts.naOmit ?? opts.omit_missing ?? true,
    }).X;
  }
  const species = model.rawLoadings;
  const k = model.eigenvalues.length;
  const p = species.length;
  const half = model.singularValues;
  const out = data.map((row, i) => {
    if (row.length !== p) throw new Error(`CA transform: row ${i + 1} has ${row.length} columns, expected ${p}`);
    const total = row.reduce((a, b) => a + b, 0);
    if (!(total > 0)) throw new Error(`CA transform: row ${i + 1} sums to zero`);
    return Array.from({ length: k }, (_, a) => {
      let sum = 0;
      for (let j = 0; j < p; j++) sum += (row[j] / total) * species[j][a];
      // sum is the scaling-1 site score; scaling 2 divides by sqrt(eigenvalue)
      return model.scaling === 1 ? sum : sum / half[a];
    });
  });
  return toScoreObjects(out, 'ca');
}

export default { fit, transform };
