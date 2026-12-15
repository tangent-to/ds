/**
 * Core mathematical utilities and constants
 */

// Mathematical constants
/** Default tolerance of `approxEqual`: 1e-10. */
export const EPSILON = 1e-10;
/** `Math.PI`. */
export const PI = Math.PI;
/** `Math.E`. */
export const E = Math.E;

/**
 * Approximate equality comparison for floating point numbers
 * @param {number} a - First number
 * @param {number} b - Second number
 * @param {number} tolerance - Tolerance for comparison
 * @returns {boolean} True if approximately equal
 */
export function approxEqual(a, b, tolerance = EPSILON) {
  return Math.abs(a - b) < tolerance;
}

/**
 * Guard against non-finite values
 * @param {number} value - Value to check
 * @param {string} name - Name for error message
 * @returns {number} The value if valid
 * @throws {Error} If value is not finite
 */
export function guardFinite(value, name = 'value') {
  if (!Number.isFinite(value)) {
    throw new Error(`${name} must be finite, got ${value}`);
  }
  return value;
}

/**
 * Guard against negative values
 * @param {number} value - Value to check
 * @param {string} name - Name for error message
 * @returns {number} The value if valid
 * @throws {Error} If value is negative
 */
export function guardPositive(value, name = 'value') {
  if (value <= 0) {
    throw new Error(`${name} must be positive, got ${value}`);
  }
  return value;
}

/**
 * Guard against values outside [0, 1]
 * @param {number} value - Value to check
 * @param {string} name - Name for error message
 * @returns {number} The value if valid
 * @throws {Error} If value is outside [0, 1]
 */
export function guardProbability(value, name = 'value') {
  if (value < 0 || value > 1) {
    throw new Error(`${name} must be between 0 and 1, got ${value}`);
  }
  return value;
}

/**
 * True when every entry is a number that is not NaN, so the fast path can add
 * them as they are.
 *
 * The fast path used to run whenever no options were passed, without looking:
 * `mean([6, 1, 7, 4, 9, null, 1])` returned 4, because `null` adds as 0, and
 * strings were concatenated. Entries that are missing or not numbers now go
 * through `sanitizeNumericArray`, which throws unless `{ naOmit: true }`, as
 * `quantile`, `min` and `max` always did.
 */
function allNumbers(arr) {
  for (const value of arr) {
    if (typeof value !== 'number' || Number.isNaN(value)) return false;
  }
  return true;
}

/**
 * Sum of array
 * @param {number[]} arr - Array of numbers
 * @returns {number} Sum
 */
export function sum(arr, options = {}) {
  if (!Array.isArray(arr)) {
    throw new Error('Expected an array of numbers');
  }
  if ((!options || Object.keys(options).length === 0) && allNumbers(arr)) {
    return arr.reduce((a, b) => a + b, 0);
  }
  const data = sanitizeNumericArray(arr, options);
  return data.reduce((a, b) => a + b, 0);
}

/**
 * Mean of array
 * @param {number[]} arr - Array of numbers
 * @param {Object} [options] - { naOmit?: boolean }
 * @returns {number} Mean
 */
export function mean(arr, options = {}) {
  if (!Array.isArray(arr)) {
    throw new Error('Expected an array of numbers');
  }
  if ((!options || Object.keys(options).length === 0) && allNumbers(arr)) {
    if (arr.length === 0) return NaN;
    return arr.reduce((a, b) => a + b, 0) / arr.length;
  }
  const data = sanitizeNumericArray(arr, options);
  return meanFromSanitized(data);
}

/**
 * Variance of array
 * @param {number[]} arr - Array of numbers
 * @param {boolean} sample - If true, use sample variance (n-1)
 * @param {Object} [options] - { naOmit?: boolean }
 * @returns {number} Variance
 */
export function variance(arr, sample = true, options = {}) {
  if (!Array.isArray(arr)) {
    throw new Error('Expected an array of numbers');
  }

  let opts = options;
  let useSample = sample;
  if (typeof sample === 'object' && sample !== null) {
    opts = sample;
    useSample = sample.sample !== undefined ? !!sample.sample : true;
  }

  const needsSanitizing = (opts && Object.keys(opts).length > 0) || !allNumbers(arr);
  const data = needsSanitizing ? sanitizeNumericArray(arr, opts) : arr;
  if (!data.length) {
    return NaN;
  }
  const m = meanFromSanitized(data);
  if (!Number.isFinite(m)) {
    return NaN;
  }
  const squaredDiffs = data.map((x) => (x - m) ** 2);
  const divisor = useSample ? data.length - 1 : data.length;
  if (divisor <= 0) {
    return NaN;
  }
  const total = squaredDiffs.reduce((a, b) => a + b, 0);
  return total / divisor;
}

/**
 * Standard deviation of array
 * @param {number[]} arr - Array of numbers
 * @param {boolean} sample - If true, use sample variance (n-1)
 * @param {Object} [options] - { naOmit?: boolean }
 * @returns {number} Standard deviation
 */
export function stddev(arr, sample = true, options = {}) {
  return Math.sqrt(variance(arr, sample, options));
}

/**
 * Alias for stddev (standard deviation)
 * @param {number[]} arr - Array of numbers
 * @param {boolean} sample - If true, use sample variance (n-1)
 * @param {Object} [options] - { naOmit?: boolean }
 * @returns {number} Standard deviation
 */
export const std = stddev;

/**
 * Alias for stddev (standard deviation) - R-style naming
 * @param {number[]} arr - Array of numbers
 * @param {boolean} sample - If true, use sample variance (n-1)
 * @param {Object} [options] - { naOmit?: boolean }
 * @returns {number} Standard deviation
 */
export const sd = stddev;

function sanitizeNumericArray(arr, options = {}) {
  if (!Array.isArray(arr)) {
    throw new Error('Expected an array of numbers');
  }
  const { naOmit = false } = options;
  const result = [];
  arr.forEach((value, index) => {
    if (value === null || value === undefined || Number.isNaN(value)) {
      if (!naOmit) {
        throw new Error(
          `Missing value at index ${index}: ${value}. Pass { naOmit: true } to leave missing values out.`
        );
      }
      return;
    }
    const num = Number(value);
    if (!Number.isFinite(num)) {
      if (!naOmit) {
        throw new Error(`Non-finite value at index ${index}: ${value}`);
      }
      return;
    }
    result.push(num);
  });
  return result;
}

function meanFromSanitized(arr) {
  if (!arr.length) {
    return NaN;
  }
  const total = arr.reduce((sum, val) => sum + val, 0);
  return total / arr.length;
}

/**
 * Compute the quantile(s) of an array
 * @param {Array<number>} arr - Array of numbers
 * @param {number|Array<number>} p - Probability in [0, 1], or an array of probabilities
 * @param {Object} options - Options
 * @param {boolean} [options.naOmit] - Omit non-finite values instead of throwing
 * @param {string} [options.method] - Interpolation method ('linear' or nearest)
 * @returns {number|Array<number>} Quantile value, or array of quantiles if p is an array
 */
export function quantile(arr, p, options = {}) {
  if (!Array.isArray(arr)) {
    throw new Error('Expected an array of numbers');
  }

  // If p is an array, compute quantiles for each probability
  if (Array.isArray(p)) {
    return p.map((prob) => quantile(arr, prob, options));
  }

  const { naOmit = false, method = 'linear' } = options;
  const data = naOmit
    ? sanitizeNumericArray(arr, { naOmit })
    : arr.filter((v) => Number.isFinite(v));
  if (!naOmit && data.length !== arr.length) {
    throw new Error('Encountered non-finite values. Pass { naOmit: true } to ignore them.');
  }
  if (!data.length) return NaN;
  const sorted = data.slice().sort((a, b) => a - b);
  if (p <= 0) return sorted[0];
  if (p >= 1) return sorted[sorted.length - 1];
  const index = (sorted.length - 1) * p;
  const lower = Math.floor(index);
  const upper = Math.ceil(index);
  const weight = index - lower;
  if (method === 'linear') {
    return sorted[lower] * (1 - weight) + sorted[upper] * weight;
  }
  return sorted[weight > 0.5 ? upper : lower];
}

/**
 * Compute the median of an array
 * @param {Array<number>} arr - Array of numbers
 * @param {Object} options - Options
 * @param {boolean} [options.naOmit] - Omit non-finite values instead of throwing
 * @param {string} [options.method] - Interpolation method ('linear' or nearest)
 * @returns {number} Median value, or NaN if empty
 */
export function median(arr, options = {}) {
  return quantile(arr, 0.5, options);
}

/**
 * Compute the proportion of values less than or equal to a given value
 * @param {Array<number>} arr - Array of numbers
 * @param {number} value - Threshold value
 * @param {Object} options - Options
 * @param {boolean} [options.naOmit] - Omit non-finite values instead of throwing
 * @returns {number} Proportion in [0, 1], or NaN if empty
 */
export function percentile(arr, value, options = {}) {
  const data = sanitizeNumericArray(arr, options);
  if (!data.length) return NaN;
  const sorted = data.slice().sort((a, b) => a - b);
  let count = 0;
  for (const v of sorted) {
    if (v <= value) count += 1;
  }
  return count / sorted.length;
}

/**
 * Compute a set of quantiles keyed by probability
 * @param {Array<number>} arr - Array of numbers
 * @param {Array<number>} probs - Probabilities in [0, 1] to compute
 * @param {Object} options - Options
 * @param {boolean} [options.naOmit] - Omit non-finite values instead of throwing
 * @param {string} [options.method] - Interpolation method ('linear' or nearest)
 * @returns {Object} Object mapping each probability to its quantile value
 */
export function summaryQuantiles(arr, probs = [0, 0.25, 0.5, 0.75, 1], options = {}) {
  const out = {};
  for (const p of probs) {
    out[p] = quantile(arr, p, options);
  }
  return out;
}

/**
 * Compute minimum value of an array
 * @param {Array<number>} arr - Array of numbers
 * @param {Object} options - Options { naOmit: boolean }
 * @returns {number} Minimum value or NaN if empty
 */
export function min(arr, options = {}) {
  const data = sanitizeNumericArray(arr, options);
  if (!data.length) return NaN;
  return Math.min(...data);
}

/**
 * Compute maximum value of an array
 * @param {Array<number>} arr - Array of numbers
 * @param {Object} options - Options { naOmit: boolean }
 * @returns {number} Maximum value or NaN if empty
 */
export function max(arr, options = {}) {
  const data = sanitizeNumericArray(arr, options);
  if (!data.length) return NaN;
  return Math.max(...data);
}

/**
 * Compute the extent (min and max) of an array
 * @param {Array<number>} arr - Array of numbers
 * @param {Object} options - Options { naOmit: boolean }
 * @returns {[number, number]} [min, max] extent or [NaN, NaN] if empty
 *
 * @example
 * extent([3, 1, 4, 1, 5, 9]) // [1, 9]
 * extent([42]) // [42, 42]
 * extent([]) // [NaN, NaN]
 */
export function extent(arr, options = {}) {
  const data = sanitizeNumericArray(arr, options);
  if (!data.length) return [NaN, NaN];
  return [Math.min(...data), Math.max(...data)];
}

/**
 * Generate a sequence of numbers
 * @param {number} start - Start value (inclusive)
 * @param {number} stop - Stop value (inclusive)
 * @param {number} step - Step size (default: 1)
 * @returns {Array<number>} Array of evenly spaced numbers
 *
 * @example
 * range(0, 10, 2) // [0, 2, 4, 6, 8, 10]
 * range(1, 5)     // [1, 2, 3, 4, 5]
 * range(1, 2, 0.5) // [1, 1.5, 2]
 */
export function range(start, stop, step = 1) {
  if (step === 0) {
    throw new Error('range: step cannot be zero');
  }
  if (step > 0 && start > stop) {
    throw new Error('range: start must be <= stop when step is positive');
  }
  if (step < 0 && start < stop) {
    throw new Error('range: start must be >= stop when step is negative');
  }

  const result = [];
  if (step > 0) {
    for (let x = start; x <= stop; x += step) {
      result.push(x);
    }
  } else {
    for (let x = start; x >= stop; x += step) {
      result.push(x);
    }
  }
  return result;
}
