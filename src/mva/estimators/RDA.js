import { Transformer, registerSerializable } from '../../core/estimators/estimator.js';
import { checkOptions, withoutOptionCheck } from '../../core/estimators/options.js';
import { normalize } from '../../core/table.js';
import * as rda from '../rda.js';
import { normalizeScaling, toLoadingObjects, toScoreObjects } from '../scaling.js';

const DEFAULT_PARAMS = {
  scale: false,
  omit_missing: true,
  scaling: 2,
  constrained: true,
};

function prepareMatricesFromTable({
  data,
  response,
  predictors,
  omit_missing = true
}) {
  if (!data) {
    throw new Error('RDA declarative usage requires a `data` property.');
  }
  if (!response || !predictors) {
    throw new Error('RDA declarative usage requires `response` and `predictors` keys.');
  }

  const responseCols = Array.isArray(response) ? response : [response];
  const predictorCols = Array.isArray(predictors) ? predictors : [predictors];
  const rows = normalize(data);

  const filtered = omit_missing
    ? rows.filter(
        (row) =>
          responseCols.every(
            (c) => typeof row[c] === 'number' && !Number.isNaN(row[c])
          ) &&
          predictorCols.every(
            (c) => typeof row[c] === 'number' && !Number.isNaN(row[c])
          )
      )
    : rows;

  const Y = filtered.map((row) => responseCols.map((c) => row[c]));
  const X = filtered.map((row) => predictorCols.map((c) => row[c]));

  if (Y.length === 0 || X.length === 0) {
    throw new Error('No valid rows available after filtering missing values.');
  }

  return {
    Y,
    X,
    responseNames: responseCols.map((c) => String(c)),
    predictorNames: predictorCols.map((c) => String(c))
  };
}

/**
 * Redundancy analysis: PCA of the responses' fitted values on the predictors,
 * as vegan's `rda(Y ~ X)`, with its permutation test (`anova.cca`).
 *
 * Fit a table with `fit({ data, response: ['sp1', 'sp2'], predictors: ['pH',
 * 'temp'] })` (rows with a missing value dropped) or matrices with
 * `fit(Y, X)`. After `fit`, `rda.model` holds `scores` (`{ rda1, ... }` per
 * row), `loadings` (responses, `{ variable, rda1, ... }`), `constraintScores`
 * (predictors), `eigenvalues`, `varianceExplained` (share of the constrained
 * variance per axis), `constrainedVariance` (proportion of the total
 * explained by the predictors) and `coefficients`; pass it to `plot.ordiplot`.
 */
export class RDA extends Transformer {
  /**
   * @param {Object} [params]
   * @param {boolean} [params.scale=false] - Standardize the responses
   * @param {1|2} [params.scaling=2] - Biplot scaling, as `PCA`'s
   * @param {boolean} [params.constrained=true] - Ordinate the fitted values (RDA); `false` the residuals
   * @param {boolean} [params.omit_missing=true] - Drop rows with a missing value (table fits)
   */
  constructor(params = {}) {
    checkOptions('RDA', params);
    const merged = { ...DEFAULT_PARAMS, ...params };
    super(merged);
    this.params = merged;
    this.model = null;
  }

  /**
   * Fit RDA: `fit({ data, response, predictors })` on a table, or `fit(Y, X, opts)` on matrices.
   * @param {number[][]|{data: Array<Object>|Object, response: string|string[], predictors: string|string[],
   *   scale?: boolean, scaling?: 1|2, constrained?: boolean, omit_missing?: boolean}} Y - Response matrix
   *   (n samples × q responses), or `{ data, response, predictors }`
   * @param {number[][]|null} [X] - Predictor matrix (n samples × p predictors), with a response matrix
   * @param {{scale?: boolean, scaling?: 1|2, constrained?: boolean}} [opts] - The constructor's options, with matrices
   * @returns {this} The fitted estimator (for chaining)
   */
  fit(Y, X = null, opts = {}) {
    let responses = Y;
    let predictors = X;
    let scale = opts.scale !== undefined ? opts.scale : this.params.scale;
    let scaling = opts.scaling !== undefined ? opts.scaling : this.params.scaling;
    let constrained = opts.constrained !== undefined ? opts.constrained : this.params.constrained;
    let omitMissing = opts.omit_missing !== undefined
      ? opts.omit_missing
      : this.params.omit_missing;

    if (
      Y &&
      typeof Y === 'object' &&
      !Array.isArray(Y) &&
      (Y.data || Y.response || Y.predictors)
    ) {
      const callOpts = { ...DEFAULT_PARAMS, ...this.params, ...Y };
      const prepared = prepareMatricesFromTable({
        data: callOpts.data,
        response: callOpts.response || callOpts.Y,
        predictors: callOpts.predictors || callOpts.X,
        omit_missing: callOpts.omit_missing
      });
      responses = prepared.Y;
      predictors = prepared.X;
      scale = callOpts.scale;
      scaling = callOpts.scaling !== undefined ? callOpts.scaling : scaling;
      constrained = callOpts.constrained !== undefined ? callOpts.constrained : constrained;
      omitMissing = callOpts.omit_missing;
      opts = {
        ...opts,
        responseNames: prepared.responseNames,
        predictorNames: prepared.predictorNames
      };
    }

    if (!responses || !predictors) {
      throw new Error('RDA.fit requires response and predictor matrices.');
    }

    const result = rda.fit(responses, predictors, {
      scale,
      scaling,
      constrained,
      responseNames: opts.responseNames,
      predictorNames: opts.predictorNames
    });
    this.model = { ...result, omit_missing: omitMissing };
    // The spread drops non-enumerable properties; carry the retained response/
    // constraint matrices over so permutationTest()/anova() keep working.
    if (result._work) {
      Object.defineProperty(this.model, '_work', { value: result._work, enumerable: false });
    }
    this.params.scale = scale;
    this.params.omit_missing = omitMissing;
    this.params.scaling = normalizeScaling(result.scaling ?? scaling);
    this.params.constrained = result.constrained ?? constrained;
    this.params.constrained = result.constrained ?? constrained;
    this.fitted = true;
    return this;
  }

  /**
   * Site scores of new data: `transform({ data, response, predictors })` or `transform(Y, X)`.
   * @param {number[][]|Object} Y - Response matrix, or `{ data, response, predictors }`
   * @param {number[][]} [X] - Predictor matrix, with a response matrix
   * @param {Object} [opts] - Transform options
   * @param {boolean} [opts.omit_missing] - Whether to drop rows with missing values (declarative inputs)
   * @returns {Array<Object>} Canonical score objects, one per row (keyed `rda1`, `rda2`, ...)
   */
  transform(Y, X, opts = {}) {
    if (!this.fitted || !this.model) {
      throw new Error('RDA: estimator not fitted. Call fit() before transform().');
    }

    if (
      Y &&
      typeof Y === 'object' &&
      !Array.isArray(Y) &&
      (Y.data || Y.response || Y.predictors)
    ) {
      const callOpts = { ...opts, ...Y };
      const prepared = prepareMatricesFromTable({
        data: callOpts.data,
        response: callOpts.response || callOpts.Y,
        predictors: callOpts.predictors || callOpts.X,
        omit_missing: callOpts.omit_missing !== undefined
          ? callOpts.omit_missing
          : this.params.omit_missing
      });
      return rda.transform(this.model, prepared.Y, prepared.X);
    }

    return rda.transform(this.model, Y, X);
  }

  /**
   * The fit in brief.
   * @returns {Object} `{ constrainedVariance, eigenvalues, varianceExplained, samples, predictors, responses,
   *   scaling, constrained }`
   */
  summary() {
    if (!this.fitted || !this.model) {
      throw new Error('RDA: estimator not fitted.');
    }
    const {
      constrainedVariance,
      eigenvalues,
      varianceExplained,
      n,
      p,
      q,
      scaling,
      constrained
    } = this.model;
    return {
      constrainedVariance,
      eigenvalues,
      varianceExplained,
      samples: n,
      predictors: p,
      responses: q,
      scaling: scaling ?? this.params.scaling,
      constrained: constrained ?? this.params.constrained,
    };
  }

  /**
   * Global permutation test of the constrained ordination (vegan `anova.cca`).
   * @param {Object} [options]
   * @param {number} [options.permutations=999]
   * @param {number} [options.seed=42]
   * @returns {Object} `{ pseudoF, pValue, permutations, dfModel, dfResidual, constrainedInertia,
   *   residualInertia, totalInertia, constrainedProportion, eigenvalues }`
   */
  permutationTest(options = {}) {
    if (!this.fitted || !this.model) {
      throw new Error('RDA: estimator not fitted. Call fit() before permutationTest().');
    }
    return rda.permutationTest(this.model, options);
  }

  /**
   * Alias for {@link RDA#permutationTest} mirroring R's `anova(rda_model)`.
   * @param {{permutations?: number, seed?: number}} [options]
   */
  anova(options = {}) {
    return this.permutationTest(options);
  }

  /**
   * Retrieve site (scores), response loadings, or predictor constraint scores.
   * @param {'sites'|'samples'|'responses'|'variables'|'loadings'|'constraints'|'predictors'} [type='sites']
   * @param {boolean} [scaled=true]
   * @returns {Array<Object>}
   */
  getScores(type = 'sites', scaled = true) {
    if (!this.fitted || !this.model) {
      throw new Error('RDA: estimator not fitted. Call fit() before getScores().');
    }

    const {
      scores,
      loadings,
      constraintScores,
      rawScores,
      rawLoadings,
      rawConstraintScores,
      responseNames,
      predictorNames,
    } = this.model;

    const lower = type.toLowerCase();
    if (lower === 'sites' || lower === 'samples') {
      if (scaled) return scores;
      return toScoreObjects(rawScores, 'rda');
    }

    if (lower === 'responses' || lower === 'variables' || lower === 'loadings') {
      if (scaled) return loadings;
      return toLoadingObjects(rawLoadings, responseNames, 'rda');
    }

    if (lower === 'constraints' || lower === 'predictors') {
      if (scaled) return constraintScores;
      return toLoadingObjects(rawConstraintScores, predictorNames, 'rda');
    }

    throw new Error(`Unknown score type "${type}". Expected "sites", "responses", or "constraints".`);
  }

  /**
   * The fitted estimator as a plain object; `RDA.fromJSON` restores it.
   * @returns {Object}
   */
  toJSON() {
    return {
      __class__: 'RDA',
      params: this.getParams(),
      fitted: !!this.fitted,
      model: this.model
    };
  }

  /**
   * Restore an instance from JSON produced by toJSON().
   * @param {Object} [obj]
   * @returns {RDA}
   */
  static fromJSON(obj = {}) {
    return withoutOptionCheck(() => {
      const inst = new RDA(obj.params || {});
      if (obj.model) {
        inst.model = obj.model;
        inst.fitted = !!obj.fitted;
      }
      return inst;
  
    });
  }
}


registerSerializable({ RDA });

export default RDA;
