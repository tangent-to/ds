/**
 * Recipe pattern for inspectable data preprocessing pipelines
 *
 * The Recipe API provides a chainable, declarative way to define preprocessing workflows.
 * Unlike traditional pipelines, Recipe allows full inspection of intermediate results
 * while ensuring transformers are correctly fitted on training data and applied to test/new data.
 *
 * Key features:
 * - Chainable methods for defining preprocessing steps
 * - prep() executes all steps and returns inspectable results
 * - bake() applies fitted transformers to new data
 * - All intermediate outputs available for inspection
 * - Prevents data leakage: with split(), steps are fitted on the training rows only
 *
 * @example
 * // Define a preprocessing recipe
 * const recipe = ds.ml.recipe({
 *   data: myData,
 *   X: ['feature1', 'feature2', 'category'],
 *   y: 'target'
 * })
 *   .oneHot(['category'])
 *   .scale(['feature1', 'feature2'])
 *   .split({ ratio: 0.7, shuffle: true });
 *
 * // Execute recipe
 * const prepped = recipe.prep();
 *
 * // Inspect intermediate steps
 * console.log(prepped.steps[0].output);  // After one-hot encoding
 * console.log(prepped.transformers.scale);  // Fitted scaler
 *
 * // Train model
 * const model = new ds.ml.KNNClassifier({ k: 3 })
 *   .fit({ data: prepped.train.data, X: prepped.train.X, y: prepped.train.y });
 *
 * // Apply to new data
 * const newPrepped = recipe.bake(newData);
 * const predictions = model.predict({ data: newPrepped.data, X: newPrepped.X });
 */

import * as table from '../core/table.js';
import { LabelEncoder } from '../core/table.js';
import { trainTestSplit as splitData } from './validation.js';
import { MinMaxScaler, StandardScaler } from './preprocessing.js';
import { SimpleImputer, KNNImputer, IterativeImputer } from './impute.js';
import { IsolationForest, LocalOutlierFactor, MahalanobisDistance } from './outliers.js';
import * as pca from '../mva/pca.js';
import * as lda from '../mva/lda.js';
import * as rda from '../mva/rda.js';
import { mean as _mean, std as _std } from '../core/math.js';

/** Steps fitted by `prep()` that keep a transformer for `bake()`. */
function usesTransformer(step) {
  return step.type === 'encode' ||
    step.type === 'scale' ||
    step.type === 'dimreduction' ||
    step.type === 'impute' ||
    (step.type === 'transform' && step.transformer !== undefined);
}

/**
 * Create a preprocessing recipe: `new Recipe(spec)`.
 *
 * @param {Object} options
 * @param {Array<Object>} options.data - Row objects
 * @param {Array<string>|string} options.X - Feature columns
 * @param {string} [options.y] - Target column
 * @returns {Recipe}
 */
export function recipe({ data, X, y }) {
  return new Recipe({ data, X, y });
}

/**
 * Preprocessing steps declared by chaining (impute, encode, scale, filter,
 * reduce, resample, select, split), run with `prep()` and applied to new data
 * with `bake()`; every step's output stays inspectable.
 *
 * As R's recipes: with `split()`, `prep()` splits the rows first, fits the
 * steps (scaling, imputation, PCA, ...) on the training rows only, then
 * applies them to the test rows as `bake()` does. Row filters (`clean`,
 * `removeOutliers`) and resampling (`upsample`, `downsample`) apply to the
 * training rows only: `bake()` and the test rows skip them (recipes'
 * `skip = TRUE`).
 *
 * @example
 * const r = ml.recipe({ data: rows, X: ['age', 'price', 'category'], y: 'target' })
 *   .oneHot(['category'])
 *   .scale(['age', 'price'])
 *   .split({ ratio: 0.7, seed: 42 });
 * const { train, test, transformers, steps } = r.prep(); // train: { data, X, y }
 * const baked = r.bake(newRows);                         // { data, X, y, steps }
 */
export class Recipe {
  /**
   * @param {Object} spec
   * @param {Array<Object>} spec.data - Row objects
   * @param {Array<string>|string} spec.X - Feature columns
   * @param {string} [spec.y] - Target column
   */
  constructor({ data, X, y }) {
    this.initialData = data;
    this.X = Array.isArray(X) ? X : [X];
    this.y = y;
    this.steps = [];
    this._prepared = false;
    this._transformers = {};
  }

  /**
   * Convert string columns to numbers.
   * @param {Array<string>} columns
   * @returns {Recipe} this
   */
  parseNumeric(columns) {
    this.steps.push({
      name: 'parseNumeric',
      type: 'transform',
      columns,
      fn: (data) => {
        const rows = table.normalize(data);
        return rows.map((row) => {
          const newRow = { ...row };
          for (const col of columns) {
            if (col in newRow && newRow[col] !== null && newRow[col] !== undefined) {
              const val = newRow[col];
              if (typeof val === 'string') {
                const parsed = parseFloat(val);
                newRow[col] = isNaN(parsed) ? val : parsed;
              }
            }
          }
          return newRow;
        });
      },
    });
    return this;
  }

  /**
   * Drop rows whose value in a column is missing or not among the valid ones
   * (training rows only: `bake()` and the test rows skip this step).
   * @param {Object<string, any[]>} validCategories - `{ column: [valid values] }`
   * @returns {Recipe} this
   */
  clean(validCategories) {
    this.steps.push({
      name: 'clean',
      type: 'filter',
      validCategories,
      fn: (data) => {
        const rows = table.normalize(data);
        return rows.filter((row) => {
          for (const [column, validValues] of Object.entries(validCategories)) {
            const value = row[column];
            if (value === null || value === undefined) return false;
            if (!validValues.includes(value)) return false;
          }
          return true;
        });
      },
    });
    return this;
  }

  /**
   * One-hot encode categorical columns (they are replaced in `X` by the dummies).
   * @param {Array<string>} columns
   * @param {Object} [options]
   * @param {boolean} [options.dropFirst=true] - Drop the first category's column
   * @param {boolean} [options.prefix=true] - Name the dummies `column_category`
   * @returns {Recipe} this
   */
  oneHot(columns, { dropFirst = true, prefix = true } = {}) {
    this.steps.push({
      name: 'oneHot',
      type: 'encode',
      columns,
      dropFirst,
      prefix,
      transformer: null, // Will be fitted during prep()
      fn: (data, transformer) => {
        if (!transformer) {
          // Fit: discover categories and create encoder
          const result = table.oneHotEncodeTable({
            data,
            columns,
            dropFirst,
            keepOriginal: false,
            prefix,
          });
          return {
            data: result.data,
            transformer: result.dummyInfo,
          };
        } else {
          // Transform: use fitted encoder
          const rows = table.normalize(data);
          const transformedRows = rows.map((row) => {
            const newRow = { ...row };

            // For each column that was one-hot encoded
            for (const col of columns) {
              const colInfo = transformer.get(col);
              if (!colInfo) continue;

              const value = row[col];

              // Create dummy columns based on fitted categories
              for (const dummyCol of colInfo.columnNames) {
                // Extract the category from the column name
                const category = prefix
                  ? dummyCol.substring(col.length + 1) // Remove "col_" prefix
                  : dummyCol;

                // Set 1 if this is the value, 0 otherwise
                newRow[dummyCol] = (String(value) === category) ? 1 : 0;
              }

              // Remove original column
              delete newRow[col];
            }

            return newRow;
          });

          return {
            data: transformedRows,
            transformer,
          };
        }
      },
    });
    return this;
  }

  /**
   * Scale numeric columns.
   * @param {Array<string>} columns
   * @param {Object} [options]
   * @param {'standard'|'minmax'} [options.method='standard']
   * @returns {Recipe} this
   */
  scale(columns, { method = 'standard' } = {}) {
    this.steps.push({
      name: 'scale',
      type: 'scale',
      columns,
      method,
      transformer: null, // Will be fitted during prep()
      fn: (data, transformer) => {
        if (!transformer) {
          // Fit on training data
          const scaler = method === 'minmax' ? new MinMaxScaler() : new StandardScaler();

          scaler.fit({ data, columns });
          return {
            data: scaler.transform({ data, columns }).data,
            transformer: scaler,
          };
        } else {
          // Transform using fitted scaler
          return {
            data: transformer.transform({ data, columns }).data,
            transformer,
          };
        }
      },
    });
    return this;
  }

  /**
   * Replace columns by their principal components.
   * @param {Object} options
   * @param {Array<string>} options.columns
   * @param {number|null} [options.nComponents=null] - All when null
   * @param {boolean} [options.scale=true]
   * @param {boolean} [options.center=true]
   * @returns {Recipe} this
   */
  pca({ columns, nComponents = null, scale = true, center = true } = {}) {
    this.steps.push({
      name: 'pca',
      type: 'dimreduction',
      columns,
      nComponents,
      scale,
      center,
      transformer: null,
      fn: (data, transformer) => {
        if (!transformer) {
          // Fit PCA on training data
          const model = pca.fit({ data, columns, scale, center });

          // Extract numeric matrix for transform (PCA transform expects array format)
          const rows = table.normalize(data);
          const X = rows.map((row) => columns.map((col) => row[col]));

          // Transform data
          const scoreObjects = pca.transform(model, X);

          // Create new data with PC scores
          const pcColumns = Array.from(
            { length: nComponents || model.eigenvalues.length },
            (_, i) => `PC${i + 1}`,
          );

          const transformedData = data.map((row, i) => {
            const newRow = { ...row };
            // Remove original columns
            columns.forEach((col) => delete newRow[col]);
            // Add PC scores (scoreObjects are objects with pc1, pc2, etc.)
            pcColumns.forEach((pc, j) => {
              const pcKey = `pc${j + 1}`;
              newRow[pc] = scoreObjects[i][pcKey];
            });
            return newRow;
          });

          return {
            data: transformedData,
            transformer: { model, pcColumns },
          };
        } else {
          // Transform using fitted PCA
          const rows = table.normalize(data);
          const X = rows.map((row) => columns.map((col) => row[col]));
          const scoreObjects = pca.transform(transformer.model, X);

          const transformedData = data.map((row, i) => {
            const newRow = { ...row };
            // Remove original columns
            columns.forEach((col) => delete newRow[col]);
            // Add PC scores (scoreObjects are objects with pc1, pc2, etc.)
            transformer.pcColumns.forEach((pc, j) => {
              const pcKey = `pc${j + 1}`;
              newRow[pc] = scoreObjects[i][pcKey];
            });
            return newRow;
          });

          return {
            data: transformedData,
            transformer,
          };
        }
      },
    });

    // Update feature list
    const pcColumns = Array.from(
      { length: nComponents || columns.length },
      (_, i) => `PC${i + 1}`,
    );
    this.X = this.X.filter((col) => !columns.includes(col)).concat(pcColumns);

    return this;
  }

  /**
   * Replace columns by their linear discriminants of `y`.
   * @param {Object} options
   * @param {Array<string>} options.columns
   * @param {number|null} [options.nComponents=null]
   * @param {boolean} [options.scale=false]
   * @returns {Recipe} this
   */
  lda({ columns, nComponents = null, scale = false } = {}) {
    if (!this.y) {
      throw new Error('LDA requires a target variable (y). Specify y in recipe().');
    }

    this.steps.push({
      name: 'lda',
      type: 'dimreduction',
      columns,
      nComponents,
      scale,
      transformer: null,
      fn: (data, transformer) => {
        if (!transformer) {
          // Fit LDA on training data (supports table API)
          const model = lda.fit({ data, X: columns, y: this.y, scale });

          // Extract numeric matrix for transform (LDA transform expects array format)
          const rows = table.normalize(data);
          const X = rows.map((row) => columns.map((col) => row[col]));
          const scoreObjects = lda.transform(model, X);

          // Create new data with LD scores (at most classes - 1 axes)
          const nAxes = model.eigenvalues.length;
          const ldColumns = Array.from(
            { length: nComponents ? Math.min(nComponents, nAxes) : nAxes },
            (_, i) => `LD${i + 1}`,
          );

          const transformedData = data.map((row, i) => {
            const newRow = { ...row };
            // Remove original columns
            columns.forEach((col) => delete newRow[col]);
            // Add LD scores (scoreObjects are objects with ld1, ld2, etc.)
            ldColumns.forEach((ld, j) => {
              const ldKey = `ld${j + 1}`;
              newRow[ld] = scoreObjects[i][ldKey];
            });
            return newRow;
          });

          return {
            data: transformedData,
            transformer: { model, ldColumns },
          };
        } else {
          // Transform using fitted LDA
          const rows = table.normalize(data);
          const X = rows.map((row) => columns.map((col) => row[col]));
          const scoreObjects = lda.transform(transformer.model, X);

          const transformedData = data.map((row, i) => {
            const newRow = { ...row };
            // Remove original columns
            columns.forEach((col) => delete newRow[col]);
            // Add LD scores (scoreObjects are objects with ld1, ld2, etc.)
            transformer.ldColumns.forEach((ld, j) => {
              const ldKey = `ld${j + 1}`;
              newRow[ld] = scoreObjects[i][ldKey];
            });
            return newRow;
          });

          return {
            data: transformedData,
            transformer,
          };
        }
      },
    });

    // Update feature list; prep() sets the fitted count
    const ldColumns = Array.from(
      { length: nComponents || Math.min(columns.length, 10) }, // Default max
      (_, i) => `LD${i + 1}`,
    );
    this.steps[this.steps.length - 1].addedColumns = ldColumns;
    this.X = this.X.filter((col) => !columns.includes(col)).concat(ldColumns);

    return this;
  }

  /**
   * Redundancy analysis of response columns on predictor columns, as new axis columns.
   * @param {Object} options
   * @param {Array<string>} options.response
   * @param {Array<string>} options.predictors
   * @param {number|null} [options.nComponents=null]
   * @param {boolean} [options.scale=false]
   * @returns {Recipe} this
   */
  rda({ response, predictors, nComponents = null, scale = false } = {}) {
    this.steps.push({
      name: 'rda',
      type: 'dimreduction',
      response,
      predictors,
      nComponents,
      scale,
      transformer: null,
      fn: (data, transformer) => {
        if (!transformer) {
          // Fit RDA on training data
          const model = rda.fit({ data, response, predictors, scale });

          // Transform data (matrices of all the rows, so scores stay aligned with them)
          const rows = table.normalize(data);
          const scores = rda.transform(
            model,
            rows.map((row) => response.map((col) => row[col])),
            rows.map((row) => predictors.map((col) => row[col])),
          );

          // Create new data with RDA scores, on the constrained axes (at most
          // as many as responses and predictors; the others are numerically 0)
          const nAxes = Math.min(model.components.length, response.length, predictors.length);
          const rdaColumns = Array.from(
            { length: nComponents ? Math.min(nComponents, nAxes) : nAxes },
            (_, i) => `RDA${i + 1}`,
          );

          const transformedData = rows.map((row, i) => {
            const newRow = { ...row };
            // Remove response columns
            response.forEach((col) => delete newRow[col]);
            // Add RDA scores
            rdaColumns.forEach((rdaCol, j) => {
              newRow[rdaCol] = scores[i][`rda${j + 1}`];
            });
            return newRow;
          });

          return {
            data: transformedData,
            transformer: { model, rdaColumns },
          };
        } else {
          // Transform using fitted RDA
          const rows = table.normalize(data);
          const scores = rda.transform(
            transformer.model,
            rows.map((row) => response.map((col) => row[col])),
            rows.map((row) => predictors.map((col) => row[col])),
          );

          const transformedData = rows.map((row, i) => {
            const newRow = { ...row };
            // Remove response columns
            response.forEach((col) => delete newRow[col]);
            // Add RDA scores
            transformer.rdaColumns.forEach((rdaCol, j) => {
              newRow[rdaCol] = scores[i][`rda${j + 1}`];
            });
            return newRow;
          });

          return {
            data: transformedData,
            transformer,
          };
        }
      },
    });

    // Update feature list; prep() sets the fitted count
    const rdaColumns = Array.from(
      { length: nComponents || Math.min(response.length, predictors.length) },
      (_, i) => `RDA${i + 1}`,
    );
    this.steps[this.steps.length - 1].addedColumns = rdaColumns;
    this.X = this.X.filter((col) => !response.includes(col)).concat(rdaColumns);

    return this;
  }

  /**
   * Fill missing values with the column mean.
   * @param {Array<string>} columns
   * @returns {Recipe} this
   */
  imputeMean(columns) {
    this.steps.push({
      name: 'imputeMean',
      type: 'impute',
      columns,
      transformer: null,
      fn: (data, transformer) => {
        if (!transformer) {
          // Fit imputer
          const imputer = new SimpleImputer({ strategy: 'mean' });
          imputer.fit({ data, columns });
          return {
            data: imputer.transform({ data, columns }),
            transformer: imputer,
          };
        } else {
          // Transform using fitted imputer
          return {
            data: transformer.transform({ data, columns }),
            transformer,
          };
        }
      },
    });
    return this;
  }

  /**
   * Fill missing values with the column median.
   * @param {Array<string>} columns
   * @returns {Recipe} this
   */
  imputeMedian(columns) {
    this.steps.push({
      name: 'imputeMedian',
      type: 'impute',
      columns,
      transformer: null,
      fn: (data, transformer) => {
        if (!transformer) {
          // Fit imputer
          const imputer = new SimpleImputer({ strategy: 'median' });
          imputer.fit({ data, columns });
          return {
            data: imputer.transform({ data, columns }),
            transformer: imputer,
          };
        } else {
          // Transform using fitted imputer
          return {
            data: transformer.transform({ data, columns }),
            transformer,
          };
        }
      },
    });
    return this;
  }

  /**
   * Fill missing values with the most frequent value.
   * @param {Array<string>} columns
   * @returns {Recipe} this
   */
  imputeMode(columns) {
    this.steps.push({
      name: 'imputeMode',
      type: 'impute',
      columns,
      transformer: null,
      fn: (data, transformer) => {
        if (!transformer) {
          // Fit imputer
          const imputer = new SimpleImputer({ strategy: 'most_frequent' });
          imputer.fit({ data, columns });
          return {
            data: imputer.transform({ data, columns }),
            transformer: imputer,
          };
        } else {
          // Transform using fitted imputer
          return {
            data: transformer.transform({ data, columns }),
            transformer,
          };
        }
      },
    });
    return this;
  }

  /**
   * Fill missing values from the k nearest neighbours.
   * @param {Array<string>} columns
   * @param {Object} [options]
   * @param {number} [options.k=5]
   * @returns {Recipe} this
   */
  imputeKNN(columns, { k = 5 } = {}) {
    this.steps.push({
      name: 'imputeKNN',
      type: 'impute',
      columns,
      k,
      transformer: null,
      fn: (data, transformer) => {
        if (!transformer) {
          // Fit imputer
          const imputer = new KNNImputer({ n_neighbors: k });
          imputer.fit({ data, columns });
          return {
            data: imputer.transform({ data, columns }),
            transformer: imputer,
          };
        } else {
          // Transform using fitted imputer
          return {
            data: transformer.transform({ data, columns }),
            transformer,
          };
        }
      },
    });
    return this;
  }

  /**
   * Fill missing values by chained equations (MICE).
   * @param {Array<string>} columns
   * @param {Object} [options]
   * @param {number} [options.maxIter=10]
   * @param {number} [options.tol=0.001]
   * @returns {Recipe} this
   */
  imputeIterative(columns, { maxIter = 10, tol = 0.001 } = {}) {
    this.steps.push({
      name: 'imputeIterative',
      type: 'impute',
      columns,
      maxIter,
      tol,
      transformer: null,
      fn: (data, transformer) => {
        if (!transformer) {
          // Fit imputer
          const imputer = new IterativeImputer({ max_iter: maxIter, tol });
          imputer.fit({ data, columns });
          return {
            data: imputer.transform({ data, columns }),
            transformer: imputer,
          };
        } else {
          // Transform using fitted imputer
          return {
            data: transformer.transform({ data, columns }),
            transformer,
          };
        }
      },
    });
    return this;
  }

  /**
   * Drop the rows detected as outliers on these columns (training rows only:
   * `bake()` and the test rows skip this step).
   * @param {Array<string>} columns
   * @param {Object} [options]
   * @param {'isolation_forest'|'lof'|'mahalanobis'} [options.method='isolation_forest']
   * @param {number} [options.contamination=0.1] - Expected share of outliers
   * @returns {Recipe} this
   */
  removeOutliers(columns, { method = 'isolation_forest', contamination = 0.1 } = {}) {
    this.steps.push({
      name: 'removeOutliers',
      type: 'filter',
      columns,
      method,
      contamination,
      fn: (data) => {
        let detector;
        if (method === 'isolation_forest') {
          detector = new IsolationForest({ contamination });
        } else if (method === 'lof') {
          detector = new LocalOutlierFactor({ contamination });
        } else if (method === 'mahalanobis') {
          detector = new MahalanobisDistance({ contamination });
        } else {
          throw new Error(`Unknown outlier detection method: ${method}`);
        }

        detector.fit({ data, columns });
        const predictions = detector.predict({ data, columns });

        // Keep only inliers (prediction === 1)
        const rows = table.normalize(data);
        return rows.filter((_, i) => predictions[i] === 1);
      },
    });
    return this;
  }

  /**
   * Clip values outside the quartiles ± `multiplier` × IQR.
   * @param {Array<string>} columns
   * @param {Object} [options]
   * @param {number} [options.multiplier=1.5]
   * @returns {Recipe} this
   */
  clipOutliers(columns, { multiplier = 1.5 } = {}) {
    this.steps.push({
      name: 'clipOutliers',
      type: 'transform',
      columns,
      multiplier,
      transformer: null,
      fn: (data, transformer) => {
        const rows = table.normalize(data);

        if (!transformer) {
          // Fit: calculate bounds for each column
          const bounds = {};
          for (const col of columns) {
            const values = rows
              .map((row) => row[col])
              .filter((v) => v !== null && v !== undefined && !isNaN(v))
              .map(Number)
              .sort((a, b) => a - b);

            if (values.length === 0) {
              bounds[col] = { lower: -Infinity, upper: Infinity };
              continue;
            }

            const q1Index = Math.floor(values.length * 0.25);
            const q3Index = Math.floor(values.length * 0.75);
            const q1 = values[q1Index];
            const q3 = values[q3Index];
            const iqr = q3 - q1;

            bounds[col] = {
              lower: q1 - multiplier * iqr,
              upper: q3 + multiplier * iqr,
            };
          }

          // Transform: clip values
          const clipped = rows.map((row) => {
            const newRow = { ...row };
            for (const col of columns) {
              const val = row[col];
              if (val !== null && val !== undefined && !isNaN(val)) {
                const numVal = Number(val);
                const { lower, upper } = bounds[col];
                newRow[col] = Math.max(lower, Math.min(upper, numVal));
              }
            }
            return newRow;
          });

          return {
            data: clipped,
            transformer: bounds,
          };
        } else {
          // Transform using fitted bounds
          const clipped = rows.map((row) => {
            const newRow = { ...row };
            for (const col of columns) {
              const val = row[col];
              if (val !== null && val !== undefined && !isNaN(val)) {
                const numVal = Number(val);
                const { lower, upper } = transformer[col];
                newRow[col] = Math.max(lower, Math.min(upper, numVal));
              }
            }
            return newRow;
          });

          return {
            data: clipped,
            transformer,
          };
        }
      },
    });
    return this;
  }

  /**
   * Add the pairwise products of the columns (`a_x_b`).
   * @param {Array<string>} columns
   * @returns {Recipe} this
   */
  createInteractions(columns) {
    this.steps.push({
      name: 'createInteractions',
      type: 'transform',
      columns,
      fn: (data) => {
        const rows = table.normalize(data);
        const newColumns = [];

        return rows.map((row) => {
          const newRow = { ...row };

          for (let i = 0; i < columns.length; i++) {
            for (let j = i + 1; j < columns.length; j++) {
              const col1 = columns[i];
              const col2 = columns[j];
              const interactionCol = `${col1}_x_${col2}`;

              const val1 = row[col1];
              const val2 = row[col2];

              if (val1 !== null && val1 !== undefined && val2 !== null && val2 !== undefined) {
                newRow[interactionCol] = Number(val1) * Number(val2);
                if (i === 0 && j === 1) {
                  newColumns.push(interactionCol);
                }
              } else {
                newRow[interactionCol] = null;
              }
            }
          }

          return newRow;
        });
      },
    });

    // Update feature list with new interaction columns
    const newColumns = [];
    for (let i = 0; i < columns.length; i++) {
      for (let j = i + 1; j < columns.length; j++) {
        newColumns.push(`${columns[i]}_x_${columns[j]}`);
      }
    }
    this.X = this.X.concat(newColumns);

    return this;
  }

  /**
   * Add powers of each column up to `degree` (`age^2`, ...).
   * @param {Array<string>} columns
   * @param {Object} [options]
   * @param {number} [options.degree=2]
   * @returns {Recipe} this
   */
  createPolynomial(columns, { degree = 2 } = {}) {
    this.steps.push({
      name: 'createPolynomial',
      type: 'transform',
      columns,
      degree,
      fn: (data) => {
        const rows = table.normalize(data);

        return rows.map((row) => {
          const newRow = { ...row };

          for (const col of columns) {
            const val = row[col];
            if (val !== null && val !== undefined && !isNaN(val)) {
              const numVal = Number(val);
              for (let d = 2; d <= degree; d++) {
                newRow[`${col}^${d}`] = Math.pow(numVal, d);
              }
            } else {
              for (let d = 2; d <= degree; d++) {
                newRow[`${col}^${d}`] = null;
              }
            }
          }

          return newRow;
        });
      },
    });

    // Update feature list with polynomial columns
    const newColumns = [];
    for (const col of columns) {
      for (let d = 2; d <= degree; d++) {
        newColumns.push(`${col}^${d}`);
      }
    }
    this.X = this.X.concat(newColumns);

    return this;
  }

  /**
   * Bin a numeric column into categories.
   * @param {string} column
   * @param {Object} [options]
   * @param {number} [options.bins=5]
   * @param {Array<string>|null} [options.labels=null]
   * @returns {Recipe} this
   */
  binContinuous(column, { bins = 5, labels = null } = {}) {
    this.steps.push({
      name: 'binContinuous',
      type: 'transform',
      column,
      bins,
      labels,
      transformer: null,
      fn: (data, transformer) => {
        const rows = table.normalize(data);

        if (!transformer) {
          // Fit: calculate bin edges
          const values = rows
            .map((row) => row[column])
            .filter((v) => v !== null && v !== undefined && !isNaN(v))
            .map(Number)
            .sort((a, b) => a - b);

          if (values.length === 0) {
            return {
              data: rows,
              transformer: { edges: [], labels: [] },
            };
          }

          const min = values[0];
          const max = values[values.length - 1];
          const step = (max - min) / bins;

          const edges = [];
          for (let i = 0; i <= bins; i++) {
            edges.push(min + i * step);
          }

          const binLabels = labels || Array.from({ length: bins }, (_, i) => `bin_${i + 1}`);

          // Transform: assign bins
          const binned = rows.map((row) => {
            const newRow = { ...row };
            const val = row[column];

            if (val === null || val === undefined || isNaN(val)) {
              newRow[column] = null;
            } else {
              const numVal = Number(val);
              let binIndex = 0;

              for (let i = 0; i < edges.length - 1; i++) {
                if (numVal >= edges[i] && (numVal < edges[i + 1] || i === edges.length - 2)) {
                  binIndex = i;
                  break;
                }
              }

              newRow[column] = binLabels[binIndex];
            }

            return newRow;
          });

          return {
            data: binned,
            transformer: { edges, labels: binLabels },
          };
        } else {
          // Transform using fitted edges
          const { edges, labels: binLabels } = transformer;

          const binned = rows.map((row) => {
            const newRow = { ...row };
            const val = row[column];

            if (val === null || val === undefined || isNaN(val)) {
              newRow[column] = null;
            } else {
              const numVal = Number(val);
              let binIndex = 0;

              for (let i = 0; i < edges.length - 1; i++) {
                if (numVal >= edges[i] && (numVal < edges[i + 1] || i === edges.length - 2)) {
                  binIndex = i;
                  break;
                }
              }

              newRow[column] = binLabels[binIndex];
            }

            return newRow;
          });

          return {
            data: binned,
            transformer,
          };
        }
      },
    });

    return this;
  }

  /**
   * Oversample minority classes of `y` by duplicating rows (training rows only:
   * `bake()` and the test rows skip this step).
   * @param {Object} [options]
   * @param {number} [options.targetRatio=1] - Minority size as a share of the majority's
   * @param {number|null} [options.seed=null]
   * @returns {Recipe} this
   */
  upsample({ targetRatio = 1.0, seed = null } = {}) {
    if (!this.y) {
      throw new Error('Upsampling requires a target variable (y). Specify y in recipe().');
    }

    this.steps.push({
      name: 'upsample',
      type: 'resample',
      targetRatio,
      seed,
      fn: (data) => {
        const rows = table.normalize(data);
        // A counter local to this run: the same seed gives the same rows on every prep()
        let s = seed;
        const rng = seed !== null ? () => {
          const x = Math.sin(s++) * 10000;
          return x - Math.floor(x);
        } : Math.random;

        // Count class frequencies
        const classCounts = new Map();
        rows.forEach((row) => {
          const label = row[this.y];
          classCounts.set(label, (classCounts.get(label) || 0) + 1);
        });

        // Find majority and minority classes
        const counts = Array.from(classCounts.entries());
        counts.sort((a, b) => b[1] - a[1]);
        const majorityCount = counts[0][1];

        // Upsample each minority class
        const upsampled = [...rows];

        for (const [label, count] of counts) {
          if (count < majorityCount) {
            const targetCount = Math.floor(majorityCount * targetRatio);
            const classRows = rows.filter((row) => row[this.y] === label);
            const samplesToAdd = targetCount - count;

            for (let i = 0; i < samplesToAdd; i++) {
              const randomRow = classRows[Math.floor(rng() * classRows.length)];
              upsampled.push({ ...randomRow });
            }
          }
        }

        return upsampled;
      },
    });

    return this;
  }

  /**
   * Undersample the majority classes of `y` (training rows only: `bake()` and
   * the test rows skip this step).
   * @param {Object} [options]
   * @param {'balance'|'ratio'} [options.strategy='balance']
   * @param {number} [options.targetRatio=1] - Majority size relative to the minority (`'ratio'`)
   * @param {number|null} [options.seed=null]
   * @returns {Recipe} this
   */
  downsample({ strategy = 'balance', targetRatio = 1.0, seed = null } = {}) {
    if (!this.y) {
      throw new Error('Downsampling requires a target variable (y). Specify y in recipe().');
    }

    this.steps.push({
      name: 'downsample',
      type: 'resample',
      strategy,
      targetRatio,
      seed,
      fn: (data) => {
        const rows = table.normalize(data);
        // A counter local to this run: the same seed gives the same rows on every prep()
        let s = seed;
        const rng = seed !== null ? () => {
          const x = Math.sin(s++) * 10000;
          return x - Math.floor(x);
        } : Math.random;

        // Count class frequencies
        const classCounts = new Map();
        const classSamples = new Map();
        rows.forEach((row) => {
          const label = row[this.y];
          classCounts.set(label, (classCounts.get(label) || 0) + 1);
          if (!classSamples.has(label)) {
            classSamples.set(label, []);
          }
          classSamples.get(label).push(row);
        });

        // Find majority and minority classes
        const counts = Array.from(classCounts.entries());
        counts.sort((a, b) => a[1] - b[1]);
        const minorityCount = counts[0][1];

        // Downsample majority classes
        const downsampled = [];

        for (const [label, count] of classCounts.entries()) {
          const samples = classSamples.get(label);

          if (strategy === 'balance') {
            if (count > minorityCount) {
              // Randomly sample minorityCount samples
              const shuffled = [...samples].sort(() => rng() - 0.5);
              downsampled.push(...shuffled.slice(0, minorityCount));
            } else {
              downsampled.push(...samples);
            }
          } else if (strategy === 'ratio') {
            const targetCount = Math.floor(minorityCount * targetRatio);
            if (count > targetCount) {
              const shuffled = [...samples].sort(() => rng() - 0.5);
              downsampled.push(...shuffled.slice(0, targetCount));
            } else {
              downsampled.push(...samples);
            }
          }
        }

        return downsampled;
      },
    });

    return this;
  }

  /**
   * Drop features of `X` whose variance is at most `threshold`.
   * @param {Object} [options]
   * @param {number} [options.threshold=0]
   * @returns {Recipe} this
   */
  selectByVariance({ threshold = 0.0 } = {}) {
    this.steps.push({
      name: 'selectByVariance',
      type: 'transform',
      threshold,
      transformer: null,
      fn: (data, transformer) => {
        const rows = table.normalize(data);

        if (!transformer) {
          // Fit: calculate variance for each numeric column
          const variances = {};
          const columnsToKeep = [];

          for (const col of this.X) {
            const values = rows
              .map((row) => row[col])
              .filter((v) => v !== null && v !== undefined && !isNaN(v))
              .map(Number);

            if (values.length === 0) {
              columnsToKeep.push(col);
              continue;
            }

            const meanVal = values.reduce((a, b) => a + b, 0) / values.length;
            const variance = values.reduce((sum, v) => sum + Math.pow(v - meanVal, 2), 0) / values.length;

            variances[col] = variance;

            if (variance > threshold) {
              columnsToKeep.push(col);
            }
          }

          // Transform: keep only high-variance columns
          const filtered = rows.map((row) => {
            const newRow = {};
            for (const col of columnsToKeep) {
              newRow[col] = row[col];
            }
            if (this.y) {
              newRow[this.y] = row[this.y];
            }
            return newRow;
          });

          return {
            data: filtered,
            transformer: { columnsToKeep, variances },
          };
        } else {
          // Transform: keep only selected columns
          const { columnsToKeep } = transformer;
          const filtered = rows.map((row) => {
            const newRow = {};
            for (const col of columnsToKeep) {
              newRow[col] = row[col];
            }
            if (this.y) {
              newRow[this.y] = row[this.y];
            }
            return newRow;
          });

          return {
            data: filtered,
            transformer,
          };
        }
      },
    });

    return this;
  }

  /**
   * Drop features of `X` whose absolute correlation with another exceeds `threshold`.
   * @param {Object} [options]
   * @param {number} [options.threshold=0.95]
   * @returns {Recipe} this
   */
  selectByCorrelation({ threshold = 0.95 } = {}) {
    this.steps.push({
      name: 'selectByCorrelation',
      type: 'transform',
      threshold,
      transformer: null,
      fn: (data, transformer) => {
        const rows = table.normalize(data);

        if (!transformer) {
          // Fit: calculate correlations and select columns to keep
          const numericCols = this.X.filter((col) => {
            const values = rows.map((row) => row[col]);
            return values.some((v) => typeof v === 'number');
          });

          // Calculate correlation matrix. `correlations` is keyed `col1_col2`
          // for inspection; `pairs` keeps the names apart, since they may
          // themselves contain underscores.
          const correlations = {};
          const pairs = [];
          for (let i = 0; i < numericCols.length; i++) {
            for (let j = i + 1; j < numericCols.length; j++) {
              const col1 = numericCols[i];
              const col2 = numericCols[j];

              // Rows complete on both columns, so the two vectors stay aligned
              const complete = rows.filter((row) => !isNaN(Number(row[col1])) && !isNaN(Number(row[col2])));
              const values1 = complete.map((row) => Number(row[col1]));
              const values2 = complete.map((row) => Number(row[col2]));

              if (values1.length === 0 || values2.length === 0) continue;

              const mean1 = values1.reduce((a, b) => a + b, 0) / values1.length;
              const mean2 = values2.reduce((a, b) => a + b, 0) / values2.length;
              const std1 = Math.sqrt(
                values1.reduce((sum, v) => sum + Math.pow(v - mean1, 2), 0) / values1.length,
              );
              const std2 = Math.sqrt(
                values2.reduce((sum, v) => sum + Math.pow(v - mean2, 2), 0) / values2.length,
              );

              if (std1 === 0 || std2 === 0) continue;

              let covariance = 0;
              for (let k = 0; k < Math.min(values1.length, values2.length); k++) {
                covariance += (values1[k] - mean1) * (values2[k] - mean2);
              }
              covariance /= Math.min(values1.length, values2.length);

              const correlation = Math.abs(covariance / (std1 * std2));
              correlations[`${col1}_${col2}`] = correlation;
              pairs.push([col1, col2, correlation]);
            }
          }

          // Remove columns with high correlation
          const columnsToRemove = new Set();
          for (const [_col1, col2, corr] of pairs) {
            if (corr > threshold) {
              // Remove col2 (arbitrary choice)
              columnsToRemove.add(col2);
            }
          }

          const columnsToKeep = this.X.filter((col) => !columnsToRemove.has(col));

          // Transform: keep only selected columns
          const filtered = rows.map((row) => {
            const newRow = {};
            for (const col of columnsToKeep) {
              newRow[col] = row[col];
            }
            if (this.y) {
              newRow[this.y] = row[this.y];
            }
            return newRow;
          });

          return {
            data: filtered,
            transformer: { columnsToKeep, correlations },
          };
        } else {
          // Transform: keep only selected columns
          const { columnsToKeep } = transformer;
          const filtered = rows.map((row) => {
            const newRow = {};
            for (const col of columnsToKeep) {
              newRow[col] = row[col];
            }
            if (this.y) {
              newRow[this.y] = row[this.y];
            }
            return newRow;
          });

          return {
            data: filtered,
            transformer,
          };
        }
      },
    });

    return this;
  }

  /**
   * Split into train and test sets at `prep()`, before the other steps: they
   * are fitted on the training rows and applied to the test rows.
   * @param {Object} [options]
   * @param {number} [options.ratio=0.7] - Training share
   * @param {boolean} [options.shuffle=true]
   * @param {number|null} [options.seed=null]
   * @returns {Recipe} this
   */
  split({ ratio = 0.7, shuffle = true, seed = null } = {}) {
    this.splitConfig = { ratio, shuffle, seed };
    return this;
  }

  /**
   * Split the recipe's data (if `split()` was called), fit the steps on the
   * training rows, then apply them to the test rows as `bake()` does (row
   * filters and resampling skipped). `steps` holds each step's output on the
   * training rows; `split.train.indices` and `split.test.indices` are the
   * rows of the recipe's data in each set.
   * @returns {{train: {data: Array<Object>, X: string[], y: string}, test: {data: Array<Object>, X: string[], y: string}|null,
   *   transformers: Object, steps: Array<{name: string, output: Array<Object>}>, split: Object|null}}
   */
  prep() {
    const rows = table.normalize(this.initialData);
    let currentData = rows;
    let testRows = null;
    let splitIndices = null;
    if (this.splitConfig) {
      // Split the raw rows by position, before any step is fitted
      splitIndices = splitData(rows.map((_, i) => i), null, this.splitConfig);
      currentData = splitIndices.trainIndices.map((i) => rows[i]);
      testRows = splitIndices.testIndices.map((i) => rows[i]);
    }

    const transformers = {};
    const stepOutputs = [];

    // Fit the steps on the training rows
    for (const step of this.steps) {
      if (usesTransformer(step)) {
        // These steps create transformers
        const result = step.fn(currentData, null);
        currentData = result.data;
        transformers[step.name] = result.transformer;
        step.transformer = result.transformer; // Store for later
        stepOutputs.push({
          name: step.name,
          output: currentData,
          transformer: result.transformer,
        });

        // Handle column updates for oneHot encoding
        if (step.name === 'oneHot' && result.transformer instanceof Map) {
          const colsToRemove = new Set(Array.isArray(step.columns) ? step.columns : [step.columns]);
          const encodedColumns = [];
          for (const col of colsToRemove) {
            const info = result.transformer.get(col);
            if (info && Array.isArray(info.columnNames)) {
              encodedColumns.push(...info.columnNames);
            }
          }
          this.X = this.X
            .filter((col) => !colsToRemove.has(col))
            .concat(encodedColumns);
        }

        // Handle column updates for feature selection
        if ((step.name === 'selectByVariance' || step.name === 'selectByCorrelation') && result.transformer) {
          this.X = result.transformer.columnsToKeep;
        }

        // The axes an lda or rda step fitted, in place of those it declared
        if (step.addedColumns) {
          const fitted = result.transformer.ldColumns || result.transformer.rdaColumns;
          const declared = new Set(step.addedColumns);
          this.X = this.X.filter((col) => !declared.has(col)).concat(fitted);
          step.addedColumns = fitted;
        }
      } else {
        // Simple transformation without transformer (filters and resampling included)
        currentData = step.fn(currentData);
        stepOutputs.push({
          name: step.name,
          output: currentData,
        });
      }
    }

    this._prepared = true;
    this._transformers = transformers;
    this._stepOutputs = stepOutputs;

    let splitResult = null;
    let trainData = currentData;
    let testData = null;
    if (this.splitConfig) {
      // Table views of each set (rows missing X or y dropped), the test set
      // with the encoders of the training set
      const trainView = this._splitView(currentData, splitIndices.trainIndices, null);
      const testView = this._splitView(this._bakeRows(testRows).data, splitIndices.testIndices, trainView.metadata.encoders);
      splitResult = { train: trainView, test: testView };
      trainData = trainView.data;
      testData = testView.data;
    }
    this._splitResult = splitResult;

    return {
      train: {
        data: trainData,
        X: this.X,
        y: this.y,
        metadata: splitResult?.train?.metadata,
      },
      test: testData
        ? {
          data: testData,
          X: this.X,
          y: this.y,
          metadata: splitResult?.test?.metadata,
        }
        : null,
      transformers,
      steps: stepOutputs,
      split: splitResult
        ? {
          train: splitResult.train,
          test: splitResult.test,
          ratio: this.splitConfig.ratio,
        }
        : null,
    };
  }

  /**
   * Numeric view of one set, as `ml.validation.trainTestSplit`'s.
   * @private
   */
  _splitView(rows, indices, encoders) {
    let enc = encoders;
    if (enc?.y instanceof LabelEncoder) {
      // A class absent from the training rows gets a new code instead of throwing
      enc = { ...enc, y: LabelEncoder.fromJSON({ ...enc.y.toJSON(), handleUnknown: 'extend' }) };
    }
    const prepared = this.y
      ? table.prepareXY({ X: this.X, y: this.y, data: rows, encoders: enc })
      : table.prepareX({ columns: this.X, data: rows, encoders: enc });
    const columns = this.y ? prepared.columnsX : prepared.columns;
    return {
      X: prepared.X,
      y: this.y ? prepared.y : null,
      data: prepared.rows,
      columns,
      indices,
      metadata: {
        columns,
        encoders: prepared.encoders,
        filteredRows: prepared.rows,
        totalRows: prepared.rows.length,
      },
    };
  }

  /**
   * Apply the fitted steps to rows, skipping row filters and resampling.
   * @private
   */
  _bakeRows(data) {
    let currentData = table.normalize(data);
    const stepOutputs = [];

    for (const step of this.steps) {
      // Row filters and resampling are for the training rows only (recipes' skip = TRUE)
      if (step.type === 'filter' || step.type === 'resample') continue;

      if (usesTransformer(step)) {
        // Use fitted transformer
        const result = step.fn(currentData, step.transformer);
        currentData = result.data;
      } else {
        // Simple transformation without transformer
        currentData = step.fn(currentData);
      }
      stepOutputs.push({
        name: step.name,
        output: currentData,
      });
    }

    return { data: currentData, steps: stepOutputs };
  }

  /**
   * Apply the steps to new data with the transformers fitted by `prep()`;
   * row filters and resampling are skipped (recipes' `skip = TRUE`), so every
   * new row comes back.
   * @param {Array<Object>} data
   * @returns {{data: Array<Object>, X: string[], y: string, steps: Array<{name: string, output: Array<Object>}>}}
   */
  bake(data) {
    if (!this._prepared) {
      throw new Error('Recipe not prepared. Call prep() first.');
    }

    const { data: baked, steps } = this._bakeRows(data);

    return {
      data: baked,
      X: this.X,
      y: this.y,
      steps,
    };
  }

  /**
   * The steps as text.
   * @returns {string}
   */
  summary() {
    const lines = ['Recipe Summary:', ''];
    lines.push(`Initial data: ${this.X.length} features, target: ${this.y || 'none'}`);
    lines.push(`Steps: ${this.steps.length}`);
    lines.push('');

    for (let i = 0; i < this.steps.length; i++) {
      const step = this.steps[i];
      lines.push(`${i + 1}. ${step.name} (${step.type})`);
      if (step.columns) {
        lines.push(`   Columns: ${step.columns.join(', ')}`);
      }
    }

    if (this.splitConfig) {
      lines.push('');
      lines.push(
        `Split: ${this.splitConfig.ratio * 100}% train / ${
          (1 - this.splitConfig.ratio) * 100
        }% test`,
      );
    }

    return lines.join('\n');
  }
}
