/**
 * Unified interface for table-like data
 * Accepts arrays of objects or Arquero-like tables
 */

import { Matrix } from './linalg.js';

/**
 * Normalize naOmit/omit_missing parameter names
 * Accepts both R-style (naOmit) and Python-style (omit_missing)
 * @param {Object} options - Options object that may contain naOmit or omit_missing
 * @returns {boolean} The normalized boolean value (defaults to true)
 */
export function normalizeNaOmit(options = {}) {
  // naOmit is primary (R-style), omit_missing is alias (Python-style)
  if ('naOmit' in options) {
    return options.naOmit;
  }
  if ('omit_missing' in options) {
    return options.omit_missing;
  }
  return true; // default
}

/**
 * Check if input has Arquero-like interface
 * @param {*} data - Input data
 * @returns {boolean} True if has .objects() method
 */
function isArqueroLike(data) {
  return data && typeof data.objects === 'function';
}

/**
 * Normalize input to array of objects
 * @param {Array<Object>|Object} data - Input data
 * @returns {Array<Object>} Array of row objects
 */
export function normalize(data) {
  if (isArqueroLike(data)) {
    return data.objects();
  }
  if (Array.isArray(data)) {
    return data;
  }
  throw new Error('Data must be array of objects or Arquero-like table');
}

/**
 * Convert table data to matrix
 * @param {Array<Object>|Object} data - Input data
 * @param {Array<string>} columns - Column names to extract
 * @returns {Matrix} Matrix with selected columns
 */
export function toMatrix(data, columns) {
  const rows = normalize(data);

  if (rows.length === 0) {
    throw new Error('Cannot create matrix from empty data');
  }

  // If no columns specified, use all numeric columns
  if (!columns) {
    const firstRow = rows[0];
    columns = Object.keys(firstRow).filter((key) => typeof firstRow[key] === 'number');
  }

  const matrix = rows.map((row) =>
    columns.map((col) => {
      const val = row[col];
      if (typeof val !== 'number') {
        throw new Error(`Column ${col} contains non-numeric value: ${val}`);
      }
      return val;
    })
  );

  return new Matrix(matrix);
}

/**
 * Convert table column to vector
 * @param {Array<Object>|Object} data - Input data
 * @param {string} column - Column name
 * @returns {Array<number>} 1D array
 */
export function toVector(data, column) {
  const rows = normalize(data);

  if (rows.length === 0) {
    throw new Error('Cannot create vector from empty data');
  }

  return rows.map((row) => {
    const val = row[column];
    if (typeof val !== 'number') {
      throw new Error(`Column ${column} contains non-numeric value: ${val}`);
    }
    return val;
  });
}

/**
 * Extract multiple columns as arrays
 * @param {Array<Object>|Object} data - Input data
 * @param {Array<string>} columns - Column names
 * @returns {Object} Object with column names as keys and arrays as values
 */
export function toColumns(data, columns) {
  const rows = normalize(data);
  const result = {};

  for (const col of columns) {
    result[col] = toVector(rows, col);
  }

  return result;
}

/**
 * Get column names from data
 * @param {Array<Object>|Object} data - Input data
 * @returns {Array<string>} Column names
 */
export function getColumns(data) {
  const rows = normalize(data);
  if (rows.length === 0) {
    return [];
  }
  return Object.keys(rows[0]);
}

/**
 * Filter rows based on predicate
 * @param {Array<Object>|Object} data - Input data
 * @param {Function} predicate - Filter function
 * @returns {Array<Object>} Filtered rows
 */
export function filter(data, predicate) {
  return normalize(data).filter(predicate);
}

/**
 * Select specific columns
 * @param {Array<Object>|Object} data - Input data
 * @param {Array<string>} columns - Columns to select
 * @returns {Array<Object>} Rows with selected columns
 */
export function select(data, columns) {
  const rows = normalize(data);
  return rows.map((row) => {
    const newRow = {};
    for (const col of columns) {
      newRow[col] = row[col];
    }
    return newRow;
  });
}

/**
 * Apply a matrix of values to specific columns on each row.
 * Useful for re-attaching transformed feature matrices to table rows.
 *
 * @param {Array<Object>} rows - Source rows (will be copied unless copy=false)
 * @param {Array<string>} columns - Column names corresponding to matrix columns
 * @param {Array<Array<number>>} matrix - Values to assign per row/column
 * @param {Object} options - { copy: true } to control cloning behaviour
 * @returns {Array<Object>} Rows with columns assigned
 */
export function applyColumns(rows, columns, matrix, { copy = true } = {}) {
  if (!Array.isArray(rows)) {
    throw new Error('applyColumns expects rows to be an array of objects');
  }
  if (!Array.isArray(columns) || !columns.length) {
    throw new Error('applyColumns requires a non-empty columns array');
  }
  if (!Array.isArray(matrix) || matrix.length !== rows.length) {
    throw new Error('applyColumns expects matrix to match rows length');
  }

  return rows.map((row, rowIdx) => {
    const target = copy ? { ...row } : row;
    const values = matrix[rowIdx];
    if (!Array.isArray(values) || values.length !== columns.length) {
      throw new Error('applyColumns expects each matrix row to match columns length');
    }
    for (let colIdx = 0; colIdx < columns.length; colIdx++) {
      target[columns[colIdx]] = values[colIdx];
    }
    return target;
  });
}

/**
 * Helper: check if a value is numeric (finite number)
 * @param {*} v
 * @returns {boolean}
 */
function isNumeric(v) {
  return typeof v === 'number' && Number.isFinite(v);
}

/**
 * Helper: check if a value is considered missing
 * @param {*} v
 * @returns {boolean}
 */
function isMissing(v) {
  return v === null || v === undefined ||
    (typeof v === 'number' && Number.isNaN(v));
}

/** Compare strings by Unicode code point (C-locale collation, as R's strcmp) */
function compareCodePoints(a, b) {
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    const ca = a.codePointAt(i);
    const cb = b.codePointAt(j);
    if (ca !== cb) return ca - cb;
    i += ca > 0xffff ? 2 : 1;
    j += cb > 0xffff ? 2 : 1;
  }
  return (a.length - i) - (b.length - j);
}

/**
 * Distinct labels in sorted order, as scikit-learn's `classes_` and the factor
 * levels of ds's formulas: numbers by value, booleans false then true, strings
 * (and mixed labels, by their text) in code-point order. Missing values
 * (null, undefined, NaN) are left out.
 * @param {Array} values
 * @returns {Array} The distinct labels, sorted
 */
export function sortedLabels(values = []) {
  const distinct = [...new Set(Array.from(values).filter((v) => !isMissing(v)))];
  if (distinct.every((v) => typeof v === 'number')) return distinct.sort((a, b) => a - b);
  if (distinct.every((v) => typeof v === 'boolean')) return distinct.sort((a, b) => a - b);
  const text = (v) => (typeof v === 'string' ? v : String(v));
  // The same text from different types (1 and '1'): numbers, then booleans, then strings
  const rank = (v) => (typeof v === 'number' ? 0 : typeof v === 'boolean' ? 1 : typeof v === 'string' ? 2 : 3);
  return distinct.sort((a, b) => compareCodePoints(text(a), text(b)) || rank(a) - rank(b));
}

/**
 * Simple Label Encoder for categorical labels -> integers
 *
 * Note: this is the internal encoder used by prepareX/prepareXY and
 * persisted with fitted models. Its classes are sorted as `sortedLabels`
 * (scikit-learn's `classes_`, R's factor levels), so class `k` is the k-th
 * label in that order. The user-facing ml.preprocessing.LabelEncoder is a
 * separate class (table-descriptor support).
 *
 * handleUnknown controls what transform() does with categories not seen
 * during fit: 'error' (default) throws, 'ignore' maps them to NaN, and
 * 'extend' registers them as new classes, after the fitted ones (legacy
 * behaviour; unsafe at predict time because indices grow past the fitted
 * class set).
 */
export class LabelEncoder {
  constructor({ handleUnknown = 'error' } = {}) {
    this.classes_ = [];
    this.classIndex = new Map();
    this.handleUnknown = handleUnknown;
  }

  fit(values = []) {
    this.classes_ = sortedLabels(values);
    this.classIndex = new Map(this.classes_.map((v, i) => [v, i]));
    return this;
  }

  transform(values = []) {
    return values.map((v) => {
      if (isMissing(v)) return NaN;
      const idx = this.classIndex.get(v);
      if (idx === undefined) {
        if (this.handleUnknown === 'extend') {
          const newIdx = this.classes_.length;
          this.classIndex.set(v, newIdx);
          this.classes_.push(v);
          return newIdx;
        }
        if (this.handleUnknown === 'ignore') return NaN;
        throw new Error(
          `LabelEncoder: unseen category "${v}". Use handleUnknown: 'ignore' or 'extend' to allow unseen categories.`,
        );
      }
      return idx;
    });
  }

  fitTransform(values = []) {
    this.fit(values);
    return this.transform(values);
  }

  inverseTransform(indices = []) {
    return indices.map((i) => this.classes_[i]);
  }

  toJSON() {
    return {
      __class__: 'LabelEncoder',
      classes: this.classes_,
      handleUnknown: this.handleUnknown,
    };
  }

  static fromJSON(obj = {}) {
    const le = new LabelEncoder(
      obj.handleUnknown ? { handleUnknown: obj.handleUnknown } : {},
    );
    if (Array.isArray(obj.classes)) {
      le.classes_ = obj.classes.slice();
      le.classIndex = new Map(obj.classes.map((c, i) => [c, i]));
    }
    return le;
  }
}

/**
 * Simple OneHotEncoder for a single categorical column
 * Note: this encoder returns an array of arrays (one-hot vectors)
 */
export class OneHotEncoder {
  constructor({ handleUnknown = 'ignore' } = {}) {
    this.categories_ = [];
    this.catIndex = new Map();
    this.handleUnknown = handleUnknown; // "ignore" or "error"
    this._columnConfigs = null;
  }

  fit(values = []) {
    this.categories_ = [];
    this.catIndex = new Map();
    for (const v of values) {
      if (isMissing(v)) continue;
      if (!this.catIndex.has(v)) {
        this.catIndex.set(v, this.categories_.length);
        this.categories_.push(v);
      }
    }
    return this;
  }

  transform(values = []) {
    const k = this.categories_.length;
    return values.map((v) => {
      if (isMissing(v)) {
        // represent missing as all zeros
        return new Array(k).fill(0);
      }
      const idx = this.catIndex.get(v);
      if (idx === undefined) {
        if (this.handleUnknown === 'ignore') {
          return new Array(k).fill(0);
        } else {
          throw new Error(`Unknown category encountered during transform: ${v}`);
        }
      }
      const vec = new Array(k).fill(0);
      vec[idx] = 1;
      return vec;
    });
  }

  fitTransform(valuesOrOptions = []) {
    // Declarative API: fitTransform({ data, columns })
    if (valuesOrOptions && typeof valuesOrOptions === 'object' && !Array.isArray(valuesOrOptions)) {
      if ('data' in valuesOrOptions || 'columns' in valuesOrOptions) {
        return this._fitTransformDeclarative(valuesOrOptions);
      }
    }

    // Array API: fitTransform(values)
    this.fit(valuesOrOptions);
    return this.transform(valuesOrOptions);
  }

  /**
   * Declarative API for fit
   * @param {Object} options - { data, columns }
   * @returns {OneHotEncoder} this
   */
  _fitDeclarative({ data, columns, dropFirst = false }) {
    if (!columns) {
      throw new Error('OneHotEncoder: columns parameter is required for declarative API');
    }

    const columnList = Array.isArray(columns) ? columns : [columns];
    const rows = normalize(data);

    // Store column configuration
    this._columns = columnList;
    this._encoders = new Map();
    this._columnConfigs = new Map();

    // Create an encoder for each column
    for (const col of columnList) {
      const encoder = new OneHotEncoder({ handleUnknown: this.handleUnknown });
      const values = rows.map((row) => row[col]);
      encoder.fit(values);
      this._encoders.set(col, encoder);
      this._columnConfigs.set(col, {
        dropFirst: Boolean(dropFirst),
      });
    }

    return this;
  }

  /**
   * Declarative API for transform
   * @param {Object} options - { data }
   * @returns {Array<Object>} Array of objects with one-hot encoded columns
   */
  _transformDeclarative({ data }) {
    if (!this._encoders) {
      throw new Error('OneHotEncoder: must call fit before transform');
    }

    const rows = normalize(data);

    return rows.map((row) => {
      const encoded = {};

      for (const [col, encoder] of this._encoders.entries()) {
        const value = row[col];
        const oneHotVec = encoder.transform([value])[0];
        const featureNames = encoder.getFeatureNames(`${col}_`);
        const config = this._columnConfigs?.get(col);
        const startIdx = config?.dropFirst ? 1 : 0;

        // Add each one-hot feature as a separate property
        for (let idx = startIdx; idx < featureNames.length; idx++) {
          const name = featureNames[idx];
          encoded[name] = oneHotVec[idx];
        }
      }

      return encoded;
    });
  }

  /**
   * Declarative API for fitTransform
   * @param {Object} options - { data, columns }
   * @returns {Array<Object>} Array of objects with one-hot encoded columns
   */
  _fitTransformDeclarative(options) {
    this._fitDeclarative(options);
    return this._transformDeclarative({ data: options.data });
  }

  /**
   * Get all feature names for declarative API
   * @returns {Array<string>} All feature names across all columns
   */
  getFeatureNames(prefix = '') {
    // If using declarative API, return all feature names
    if (this._encoders) {
      const names = [];
      for (const [col, encoder] of this._encoders.entries()) {
        const columnNames = encoder.getFeatureNames(`${col}_`);
        const config = this._columnConfigs?.get(col);
        const startIdx = config?.dropFirst ? 1 : 0;
        names.push(...columnNames.slice(startIdx));
      }
      return names;
    }

    // Original single-column API
    return this.categories_.map((c) => `${prefix}${c}`);
  }

  toJSON() {
    return { __class__: 'OneHotEncoder', categories: this.categories_ };
  }

  static fromJSON(obj = {}) {
    const enc = new OneHotEncoder();
    if (Array.isArray(obj.categories)) {
      enc.categories_ = obj.categories.slice();
      enc.catIndex = new Map(enc.categories_.map((c, i) => [c, i]));
    }
    return enc;
  }
}

/**
 * Prepare feature matrix X from table-like data.
 * Supports optional categorical encoding:
 *   prepareX({ columns, data, naOmit = true, encode = null, encoders = null })
 *
 * encode can be:
 *   - null/false: no encoding (default)
 *   - true: auto-label encode any non-numeric columns
 *   - { colName: 'label' | 'onehot' } mapping per-column
 * encoders allows you to reuse previously fitted encoders per column.
 *
 * Returns:
 *   { X, columns, n, rows, encoders } where encoders is a mapping of column->encoder used
 */
export function prepareX(
  { columns, data, naOmit, omit_missing, encode = null, encoders = null } = {},
) {
  // Normalize naOmit parameter (accept both naOmit and omit_missing)
  const shouldOmitMissing = naOmit !== undefined
    ? naOmit
    : (omit_missing !== undefined ? omit_missing : true);
  if (!columns) {
    // If no columns specified, select numeric columns from first row
    const rows0 = normalize(data);
    if (rows0.length === 0) {
      throw new Error('Cannot prepare X from empty data');
    }
    columns = Object.keys(rows0[0]).filter((k) => isNumeric(rows0[0][k]));
  } else if (typeof columns === 'string') {
    columns = [columns];
  }

  const rows = normalize(data);

  // Validate that requested columns exist
  for (const c of columns) {
    if (!rows.length) break;
    if (!(c in rows[0])) {
      throw new Error(`Column ${c} not found in data`);
    }
  }

  // If naOmit/omit_missing is true, drop rows with missing in any requested columns.
  // Track which original-row indices survived so callers can realign external
  // per-row values (e.g. a plot's colorBy) to the rows that were kept.
  const preFiltered = [];
  const validIndices = [];
  rows.forEach((r, i) => {
    if (!shouldOmitMissing || columns.every((c) => !isMissing(r[c]))) {
      preFiltered.push(r);
      validIndices.push(i);
    }
  });

  // Determine per-column encoders if requested
  const providedEncoders = encoders || {};
  const resolvedEncoders = {}; // columnName -> encoder instance
  const finalColumnNames = []; // will hold expanded column names (for one-hot)
  // For onehot columns we will expand the columns into multiple feature names

  // Helper to detect non-numeric column in the filtered rows
  function columnIsNumeric(col) {
    for (const r of preFiltered) {
      const v = r[col];
      if (v === null || v === undefined) continue;
      if (!isNumeric(v)) return false;
    }
    return true;
  }

  // Decide encoders based on `encode` param
  for (const col of columns) {
    const existingEncoder = providedEncoders[col];
    const numeric = columnIsNumeric(col);

    if (numeric && !existingEncoder) {
      resolvedEncoders[col] = null;
      finalColumnNames.push(col);
      continue;
    }

    if (existingEncoder instanceof LabelEncoder) {
      resolvedEncoders[col] = existingEncoder;
      finalColumnNames.push(col);
      continue;
    }

    if (existingEncoder instanceof OneHotEncoder) {
      resolvedEncoders[col] = existingEncoder;
      for (const cname of existingEncoder.getFeatureNames(`${col}_`)) {
        finalColumnNames.push(cname);
      }
      continue;
    }

    // Non-numeric column without provided encoder
    if (!encode) {
      throw new Error(
        `Column ${col} contains non-numeric values; pass encode option to prepareX or supply encoders to encode categorical columns`,
      );
    }

    // Determine requested encoding for this column
    let mode = null;
    if (encode === true) {
      mode = 'label';
    } else if (typeof encode === 'string') {
      mode = encode; // 'label' or 'onehot'
    } else if (encode && typeof encode === 'object') {
      mode = encode[col] || null;
    }

    // Default fallback
    if (!mode) mode = 'label';

    if (mode === 'label') {
      const le = new LabelEncoder();
      const vals = preFiltered.map((r) => r[col]);
      le.fit(vals);
      resolvedEncoders[col] = le;
      finalColumnNames.push(col); // label encoder produces one numeric column with same name
    } else if (mode === 'onehot' || mode === 'ohe') {
      const ohe = new OneHotEncoder();
      const vals = preFiltered.map((r) => r[col]);
      ohe.fit(vals);
      resolvedEncoders[col] = ohe;
      // expand finalColumnNames with category-specific names
      for (const cname of ohe.getFeatureNames(`${col}_`)) {
        finalColumnNames.push(cname);
      }
    } else {
      throw new Error(`Unknown encode mode for column ${col}: ${mode}`);
    }
  }

  // Build matrix (array of arrays) using encoders where necessary
  const X = preFiltered.map((row) => {
    const outRow = [];
    for (const col of columns) {
      const enc = resolvedEncoders[col];
      const v = row[col];
      if (!enc) {
        // Expect numeric
        if (!isNumeric(v)) {
          throw new Error(`Column ${col} contains non-numeric value: ${v}`);
        }
        outRow.push(v);
      } else if (enc instanceof LabelEncoder) {
        // single numeric value
        const val = enc.classIndex.has(v) ? enc.classIndex.get(v) : NaN;
        outRow.push(isMissing(val) ? NaN : val);
      } else if (enc instanceof OneHotEncoder) {
        // expand into multiple entries
        const vec = enc.transform([v])[0];
        for (const e of vec) outRow.push(e);
      } else {
        throw new Error(`Unsupported encoder for column ${col}`);
      }
    }
    return outRow;
  });

  return {
    X,
    columns: finalColumnNames,
    n: X.length,
    rows: preFiltered,
    validIndices,
    sourceLength: rows.length,
    encoders: resolvedEncoders,
  };
}

/**
 * Attach naOmit alignment metadata to a fitted model as non-enumerable
 * properties, so plot helpers can realign external per-row values (colorBy,
 * labels) to the rows that survived missing-value filtering.
 *
 * @param {Object} model - Fitted model to annotate
 * @param {Object} prepared - A prepareX() result ({ rows, validIndices, sourceLength })
 * @returns {Object} The same model
 */
export function attachSourceRows(model, prepared) {
  if (!model || !prepared || !prepared.rows) return model;
  const meta = {
    rows: prepared.rows,
    rowIndices: prepared.validIndices,
    sourceLength: prepared.sourceLength,
  };
  for (const [key, value] of Object.entries(meta)) {
    if (value === undefined) continue;
    Object.defineProperty(model, key, {
      value,
      enumerable: false,
      configurable: true,
    });
  }
  return model;
}

/**
 * Utility to one-hot encode columns in a table-like object.
 *
 * @param {Object} options
 * @param {Array|Object} options.data - Array of row objects or table-like input
 * @param {string|Array<string>} options.columns - Column or columns to encode
 * @param {boolean} [options.dropFirst=true] - Drop first dummy (gives D-1 columns)
 * @param {boolean} [options.keepOriginal=false] - Keep the original categorical column
 * @param {boolean} [options.prefix=true] - Prefix generated column names with original column name
 * @param {string} [options.handleUnknown="ignore"] - Behaviour for unseen categories
 * @returns {Object} { data, dummyInfo }
 */
export function oneHotEncodeTable({
  data,
  columns,
  dropFirst = true,
  keepOriginal = false,
  prefix = true,
  handleUnknown = 'ignore',
} = {}) {
  if (!data) {
    throw new Error('oneHotEncodeTable: data parameter is required');
  }

  const rows = normalize(data);
  const columnList = Array.isArray(columns) ? columns : [columns];
  const resultRows = rows.map((row) => ({ ...row }));
  const dummyInfo = new Map();

  for (const column of columnList) {
    if (!rows.length || !(column in rows[0])) {
      throw new Error(`oneHotEncodeTable: column ${column} not found in data`);
    }

    const encoder = new OneHotEncoder({ handleUnknown });
    const values = rows.map((row) => row[column]);
    encoder.fit(values);

    const categories = encoder.categories_.slice();
    const includedIndices = [];
    const columnNames = [];

    categories.forEach((cat, idx) => {
      if (dropFirst && idx === 0) return;
      includedIndices.push(idx);
      const colName = prefix ? `${column}_${String(cat)}` : String(cat);
      columnNames.push(colName);
    });

    resultRows.forEach((row, rowIndex) => {
      const encodedVec = encoder.transform([values[rowIndex]])[0];
      includedIndices.forEach((catIdx, idx) => {
        const colName = columnNames[idx];
        row[colName] = encodedVec[catIdx];
      });
      if (!keepOriginal) {
        delete row[column];
      }
    });

    dummyInfo.set(column, {
      column,
      categories,
      dropFirst,
      columnNames,
      encoder,
    });
  }

  return {
    data: resultRows,
    dummyInfo,
  };
}

/**
 * Prepare feature matrix X and response vector y from table-like data.
 * Supports categorical encoding for X and y via `encode` option:
 *   prepareXY({ X, y, data, naOmit = true, encode = null, encoders = null })
 *
 * encode semantics same as prepareX. For y, only 'label' encoding is supported
 * (maps categories to integer class labels). Supply `encoders` to reuse previously
 * fitted encoders (e.g., from a training split) and keep label IDs consistent.
 *
 * Returns:
 *   { X, y, columnsX, n, rows, encoders } where encoders may include encoders.y
 */
export function prepareXY(
  { X, y, data, naOmit, omit_missing, encode = null, encoders = null } = {},
) {
  // Normalize naOmit parameter (accept both naOmit and omit_missing)
  const shouldOmitMissing = naOmit !== undefined
    ? naOmit
    : (omit_missing !== undefined ? omit_missing : true);
  if (!data) {
    throw new Error(
      'Data argument is required when using column names for X/y',
    );
  }

  // Normalize X param to columns array
  const columnsX = (typeof X === 'string') ? [X] : Array.isArray(X) ? X : null;

  if (!columnsX || typeof y !== 'string') {
    throw new Error(
      'prepareXY expects X (string or array of strings) and y (string)',
    );
  }

  const rows = normalize(data);

  // Validate presence of columns
  if (rows.length > 0) {
    for (const c of [...columnsX, y]) {
      if (!(c in rows[0])) {
        throw new Error(`Column ${c} not found in data`);
      }
    }
  }

  // If naOmit/omit_missing: filter rows where any of the X columns or y are
  // missing, tracking surviving original-row indices for downstream realignment.
  const preFiltered = [];
  const validIndices = [];
  rows.forEach((r, i) => {
    if (!shouldOmitMissing || (columnsX.every((c) => !isMissing(r[c])) && !isMissing(r[y]))) {
      preFiltered.push(r);
      validIndices.push(i);
    }
  });

  // For X we will reuse prepareX logic by delegating to prepareX with the same encode map
  const providedEncoders = encoders || {};
  const { y: providedYEncoder, ...providedXEncoders } = providedEncoders;

  const xPrep = prepareX({
    columns: columnsX,
    data: preFiltered,
    naOmit: false, // already filtered above
    encode,
    encoders: providedXEncoders,
  });

  // Handle y: if numeric, simply extract; if non-numeric and encode indicates label encoding (or encode===true), apply LabelEncoder
  const yValsRaw = preFiltered.map((row) => row[y]);
  let yvec = [];
  let encodersOut = { ...xPrep.encoders };
  const existingYEncoder = providedYEncoder;
  // decide y encoder
  const yNeedsEncoding = !yValsRaw.every((v) => isNumeric(v));
  if (yNeedsEncoding) {
    // Determine if user requested encoding for y
    let yMode = null;
    if (existingYEncoder instanceof LabelEncoder) {
      yvec = existingYEncoder.transform(yValsRaw);
      encodersOut = { ...encodersOut, y: existingYEncoder };
    } else {
      if (encode === true) yMode = 'label';
      else if (typeof encode === 'string') yMode = encode;
      else if (encode && typeof encode === 'object') yMode = encode[y] || null;
      if (!yMode) {
        // default to label encoding for y if non-numeric and no explicit instruction
        yMode = 'label';
      }

      if (yMode === 'label') {
        const le = new LabelEncoder();
        le.fit(yValsRaw);
        yvec = le.transform(yValsRaw);
        encodersOut = { ...encodersOut, y: le };
      } else {
        throw new Error("prepareXY: only 'label' encoding is supported for y (response)");
      }
    }
  } else {
    yvec = yValsRaw.map((v) => Number(v));
  }

  if (xPrep.X.length !== yvec.length) {
    throw new Error('Mismatch between prepared X rows and y length');
  }

  return {
    X: xPrep.X,
    y: yvec,
    columnsX: xPrep.columns,
    n: xPrep.n,
    rows: preFiltered,
    validIndices,
    sourceLength: rows.length,
    encoders: encodersOut,
  };
}
