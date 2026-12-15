/**
 * CCA - canonical correspondence analysis estimator (class wrapper around
 * src/mva/cca.js).
 */

import { Transformer, registerSerializable } from '../../core/estimators/estimator.js';
import { checkOptions, withoutOptionCheck } from '../../core/estimators/options.js';
import * as ccaFn from '../cca.js';
import { normalizeScaling, toLoadingObjects, toScoreObjects } from '../scaling.js';

const DEFAULT_PARAMS = {
  scaling: 2,
  omit_missing: true,
};

/**
 * Canonical correspondence analysis (ter Braak, 1986), as vegan's
 * `cca(Y ~ X)`: a correspondence analysis of a species table constrained by
 * explanatory variables, what RDA is to PCA. It is **not** canonical
 * correlation analysis, which is `mva.CanCor` (R's `cancor`).
 *
 * Fit a table with `fit({ data, response: ['sp1', 'sp2', ...], predictors:
 * ['pH', 'N'] })` (rows with a missing value dropped) or matrices with
 * `fit(Y, X)`. The species table must be non-negative (counts, covers,
 * abundances) with no empty row or column; the predictors must be numeric
 * (code a factor as dummy columns). After `fit`, `cca.model` holds `scores`
 * (sites as weighted averages of the species, vegan's default "wa", `{ cca1,
 * ... }` per row), `lcScores` (sites as linear combinations of the
 * predictors), `loadings` (species), `constraintScores` (predictor arrows),
 * `eigenvalues` (constrained) and `unconstrainedEigenvalues`, `totalInertia`,
 * `constrainedInertia` and `constrainedProportion`; pass it to
 * `plot.ordiplot` for a triplot.
 *
 * @example
 * const cca = new mva.CCA().fit({ data: sites, response: species, predictors: ['N', 'P', 'pH'] });
 * cca.model.constrainedProportion;              // share of the inertia the predictors explain
 * cca.permutationTest({ permutations: 999 });   // as vegan's anova.cca
 * plot.ordiplot(cca.model).show(Plot);
 */
export class CCA extends Transformer {
  /**
   * @param {Object} [params]
   * @param {1|2} [params.scaling=2] - 1 preserves the distances between sites (sites and predictor arrows
   *   multiplied by sqrt(eigenvalue)), 2 between species (species multiplied by sqrt(eigenvalue))
   * @param {boolean} [params.omit_missing=true] - Table fits: drop rows with a missing value
   */
  constructor(params = {}) {
    checkOptions('CCA', params);
    const merged = { ...DEFAULT_PARAMS, ...params };
    super(merged);
    this.params = merged;
    this.model = null;
  }

  /**
   * Fit the CCA: `fit({ data, response, predictors })` on a table, or `fit(Y, X)` on matrices.
   * @param {number[][]|{data: Array<Object>|Object, response: string|string[], predictors: string|string[],
   *   scaling?: 1|2, omit_missing?: boolean}} Y - Species table (n sites × p species), or
   *   `{ data, response, predictors }`
   * @param {number[][]|null} [X] - Predictor matrix (n sites × q predictors), with a species table
   * @param {{scaling?: 1|2, responseNames?: string[], predictorNames?: string[]}} [opts] - With matrices
   * @returns {this}
   */
  fit(Y, X = null, opts = {}) {
    const isTable = Y && typeof Y === 'object' && !Array.isArray(Y) && (Y.data || Y.response || Y.predictors);
    const scaling = (isTable ? Y.scaling : undefined) ?? opts.scaling ?? this.params.scaling;
    const omitMissing = (isTable ? Y.omit_missing : undefined) ?? opts.omit_missing ?? this.params.omit_missing;
    const result = isTable
      ? ccaFn.fit({ ...Y, scaling, omit_missing: omitMissing })
      : ccaFn.fit(Y, X, { ...opts, scaling });
    this.model = { ...result, omit_missing: omitMissing };
    // The spread drops non-enumerable properties: keep the working matrices for permutationTest()
    Object.defineProperty(this.model, '_work', { value: result._work, enumerable: false });
    // ... and the source rows that plot helpers use (colorBy by column name)
    for (const key of ['rows', 'rowIndices', 'sourceLength']) {
      if (result[key] !== undefined) {
        Object.defineProperty(this.model, key, { value: result[key], enumerable: false, configurable: true });
      }
    }
    this.params.scaling = normalizeScaling(result.scaling);
    this.params.omit_missing = omitMissing;
    this.fitted = true;
    return this;
  }

  /**
   * The fit in brief.
   * @returns {{ totalInertia: number, constrainedInertia: number, constrainedProportion: number,
   *   eigenvalues: number[], unconstrainedEigenvalues: number[], varianceExplained: number[],
   *   samples: number, predictors: number, species: number, scaling: number }}
   */
  summary() {
    this._ensureFitted('summary');
    const m = this.model;
    return {
      totalInertia: m.totalInertia,
      constrainedInertia: m.constrainedInertia,
      constrainedProportion: m.constrainedProportion,
      eigenvalues: m.eigenvalues,
      unconstrainedEigenvalues: m.unconstrainedEigenvalues,
      varianceExplained: m.varianceExplained,
      samples: m.n,
      predictors: m.p,
      species: m.q,
      scaling: m.scaling,
    };
  }

  /**
   * Permutation test of the constrained inertia (vegan's `anova.cca`).
   * @param {{permutations?: number, seed?: number}} [options]
   * @returns {Object} `{ pseudoF, pValue, permutations, dfModel, dfResidual, constrainedInertia,
   *   residualInertia, totalInertia, constrainedProportion, eigenvalues }`
   */
  permutationTest(options = {}) {
    this._ensureFitted('permutationTest');
    if (!this.model._work) {
      throw new Error('CCA.permutationTest: a restored model has no working matrices; refit it first.');
    }
    return ccaFn.permutationTest(this.model, options);
  }

  /**
   * Alias of {@link CCA#permutationTest}, as R's `anova(cca_model)`.
   * @param {{permutations?: number, seed?: number}} [options]
   */
  anova(options = {}) {
    return this.permutationTest(options);
  }

  /**
   * Site, species or predictor scores.
   * @param {'sites'|'wa'|'lc'|'species'|'loadings'|'constraints'|'predictors'|'biplot'} [type='sites'] -
   *   'sites' or 'wa' are the weighted averages, 'lc' the linear combinations
   * @param {boolean} [scaled=true] - In the fitted scaling, or raw (vegan's `CCA$wa`, `$u`, `$v`, `$biplot`)
   * @returns {Array<Object>}
   */
  getScores(type = 'sites', scaled = true) {
    this._ensureFitted('getScores');
    const m = this.model;
    const t = type.toLowerCase();
    if (t === 'sites' || t === 'wa' || t === 'samples') {
      return scaled ? m.scores : toScoreObjects(m.rawScores, 'cca');
    }
    if (t === 'lc') return scaled ? m.lcScores : toScoreObjects(m.rawLcScores, 'cca');
    if (t === 'species' || t === 'loadings' || t === 'responses') {
      return scaled ? m.loadings : toLoadingObjects(m.rawLoadings, m.responseNames, 'cca');
    }
    if (t === 'constraints' || t === 'predictors' || t === 'biplot') {
      return scaled ? m.constraintScores : toLoadingObjects(m.rawConstraintScores, m.predictorNames, 'cca');
    }
    throw new Error(`CCA.getScores: unknown type "${type}"; expected "sites", "lc", "species" or "constraints"`);
  }

  /**
   * The fitted estimator as a plain object; `CCA.fromJSON` restores it (without the permutation test's
   * working matrices).
   * @returns {Object}
   */
  toJSON() {
    return { __class__: 'CCA', params: this.getParams(), fitted: !!this.fitted, model: this.model };
  }

  /**
   * Restore an instance from `toJSON()`'s object.
   * @param {Object} [obj]
   * @returns {CCA}
   */
  static fromJSON(obj = {}) {
    return withoutOptionCheck(() => {
      const inst = new CCA(obj.params || {});
      if (obj.model) {
        inst.model = obj.model;
        inst.fitted = !!obj.fitted;
      }
      return inst;
    });
  }
}

registerSerializable({ CCA });

export default CCA;
