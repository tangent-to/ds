/**
 * Transformations of community tables (sites x species), as vegan's
 * `decostand`.
 *
 * Abundances make poor input for methods built on Euclidean distances (PCA,
 * RDA, k-means): two sites without a species look alike because of it, and
 * a few abundant species dominate. Legendre and Gallagher (2001) showed that
 * transforming the rows first fixes both, so that PCA and RDA can be used on
 * species data. The Hellinger transformation is the one they recommend.
 *
 * Each function takes a numeric matrix (rows are sites) and returns a new
 * matrix, or a table `{ data, columns }` and returns new rows where the
 * listed columns are transformed and the other fields are kept.
 */

import { prepareX } from '../core/table.js';

function rowSums(X) {
  return X.map((row) => row.reduce((sum, v) => sum + v, 0));
}

function checkNonNegative(X, name) {
  for (const row of X) {
    for (const v of row) {
      if (!(v >= 0)) {
        throw new Error(`${name}: the values must be non-negative numbers (abundances), found ${v}`);
      }
    }
  }
}

/**
 * Apply a matrix transformation to a matrix or to the columns of a table.
 * @private
 */
function applyTo(input, transformMatrix) {
  if (Array.isArray(input)) return transformMatrix(input.map((row) => [...row]));
  if (input && typeof input === 'object' && input.data && (input.columns || input.X)) {
    const columns = input.columns || input.X;
    const rows = Array.isArray(input.data)
      ? input.data
      : typeof input.data.objects === 'function' ? input.data.objects() : null;
    if (!rows) throw new Error('decostand: data must be an array of rows or an Arquero table');
    const prepared = prepareX({ data: rows, columns, omit_missing: false });
    const out = transformMatrix(prepared.X);
    return rows.map((row, i) => {
      const copy = { ...row };
      columns.forEach((column, j) => { copy[column] = out[i][j]; });
      return copy;
    });
  }
  throw new Error('decostand: pass a numeric matrix, or { data, columns }');
}

/**
 * Relative abundances: each value divided by its row total, as vegan's
 * `decostand(x, "total")`. An empty row stays at zero.
 * @param {Array<Array<number>>|{data: Array<Object>, columns: string[]}} input
 * @returns {Array<Array<number>>|Array<Object>} Same shape as the input
 */
export function total(input) {
  return applyTo(input, (X) => {
    checkNonNegative(X, 'total');
    const sums = rowSums(X);
    return X.map((row, i) => row.map((v) => (sums[i] > 0 ? v / sums[i] : 0)));
  });
}

/**
 * Hellinger transformation: the square root of the relative abundances, as
 * vegan's `decostand(x, "hellinger")`. Euclidean distances on the result are
 * Hellinger distances, so PCA, RDA and k-means can be run on species data
 * (Legendre and Gallagher, 2001).
 * @param {Array<Array<number>>|{data: Array<Object>, columns: string[]}} input
 * @returns {Array<Array<number>>|Array<Object>} Same shape as the input
 *
 * @example
 * mva.decostand.hellinger([[1, 3], [0, 4]]); // [[0.5, 0.866], [0, 1]]
 */
export function hellinger(input) {
  return applyTo(input, (X) => {
    checkNonNegative(X, 'hellinger');
    const sums = rowSums(X);
    return X.map((row, i) => row.map((v) => (sums[i] > 0 ? Math.sqrt(v / sums[i]) : 0)));
  });
}

/**
 * Presence-absence: 1 where the value is above zero, 0 elsewhere, as vegan's
 * `decostand(x, "pa")`.
 * @param {Array<Array<number>>|{data: Array<Object>, columns: string[]}} input
 * @returns {Array<Array<number>>|Array<Object>} Same shape as the input
 */
export function presenceAbsence(input) {
  return applyTo(input, (X) => X.map((row) => row.map((v) => (v > 0 ? 1 : 0))));
}

/**
 * Chi-square transformation, as vegan's `decostand(x, "chi.square")`: each
 * value divided by its row total and by the square root of its column total,
 * times the square root of the grand total. Euclidean distances on the result
 * are the chi-square distances that correspondence analysis preserves.
 * Columns that sum to zero become zero.
 * @param {Array<Array<number>>|{data: Array<Object>, columns: string[]}} input
 * @returns {Array<Array<number>>|Array<Object>} Same shape as the input
 */
export function chiSquare(input) {
  return applyTo(input, (X) => {
    checkNonNegative(X, 'chiSquare');
    const sums = rowSums(X);
    const p = X[0]?.length ?? 0;
    const colSums = Array.from({ length: p }, (_, j) => X.reduce((s, row) => s + row[j], 0));
    const grand = sums.reduce((a, b) => a + b, 0);
    return X.map((row, i) => row.map((v, j) => (
      sums[i] > 0 && colSums[j] > 0 ? (v / sums[i]) * Math.sqrt(grand / colSums[j]) : 0
    )));
  });
}

export default { total, hellinger, presenceAbsence, chiSquare };
