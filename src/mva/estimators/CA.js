/**
 * CA - Correspondence analysis estimator (class wrapper)
 *
 * Class interface around the functional correspondence analysis of
 * src/mva/ca.js, for tables of counts or abundances (sites x species).
 */

import { checkOptions, withoutOptionCheck } from '../../core/estimators/options.js';
import { Transformer, registerSerializable } from '../../core/estimators/estimator.js';
import * as caFn from '../ca.js';
import { normalizeScaling, toScoreObjects, toLoadingObjects } from '../scaling.js';

const DEFAULT_PARAMS = {
  scaling: 2,
  omit_missing: true
};

/**
 * Correspondence analysis of a table of non-negative counts or abundances
 * (rows: sites, columns: species), as vegan's unconstrained `cca(Y)`. It
 * preserves the chi-square distances between the row profiles, and is the
 * classic ordination of community tables. Negative values, and rows or
 * columns that sum to zero, are refused.
 *
 * Fit a table with `fit({ data, columns })` (an array of row objects or an
 * Arquero table; rows with a missing value are dropped) or a numeric matrix.
 * After `fit`, `ca.model` holds `eigenvalues` (min(n, p) - 1 axes at most),
 * `totalInertia` (chi-square of the table / grand total), `varianceExplained`
 * (share of the inertia per axis), `scores` (sites, `{ ca1, ca2, ... }` per
 * row), `loadings` (species, `{ variable, ca1, ... }`), `rawScores` and
 * `rawLoadings` (vegan's `CA$u` and `CA$v`), `rowWeights`, `columnWeights` and
 * `featureNames`.
 *
 * Scaling 1 preserves the distances between sites: sites sit at the weighted
 * averages of the species. Scaling 2 preserves the distances between species:
 * species sit at the weighted averages of the sites.
 *
 * Its constrained counterpart, vegan's `cca(Y ~ X)`, is `mva.CCA`
 * (canonical correspondence analysis). Canonical *correlation* analysis is
 * `mva.CanCor`.
 *
 * @example
 * const ca = new mva.CA({ scaling: 1 }).fit({ data: sites, columns: speciesNames });
 * ca.model.varianceExplained;   // share of the inertia on each axis
 * ca.model.scores[0];           // { ca1, ca2, ... } of the first site
 * ca.transform({ data: newSites, columns: speciesNames }); // supplementary sites
 */
export class CA extends Transformer {
  /**
   * @param {Object} [params]
   * @param {1|2} [params.scaling=2] - 1 preserves the distances between sites, 2 between species
   * @param {boolean} [params.omit_missing=true] - Table fits: drop rows with a missing value
   */
  constructor(params = {}) {
    checkOptions('CA', params);
    const merged = { ...DEFAULT_PARAMS, ...params };
    super(merged);
    this.params = merged;
    this.model = null;
  }

  /**
   * Fit CA: `fit({ data, columns })` on a table, or `fit(Y, opts)` on a
   * non-negative matrix. The constructor's options can also be given here.
   * @param {number[][]|{data: Array<Object>|Object, columns?: string[], scaling?: 1|2, omit_missing?: boolean}} Y -
   *   Table (n sites x p species), or `{ data, columns }`
   * @param {{scaling?: 1|2, columns?: string[], omit_missing?: boolean}} [opts] - With a matrix; `columns`
   *   names its columns (else `var1`..`varN` in the loadings)
   * @returns {this} The fitted estimator (for chaining)
   */
  fit(Y, opts = {}) {
    let effectiveParams;
    if (Y && typeof Y === 'object' && !Array.isArray(Y) && (Y.data || Y.columns || Y.X)) {
      effectiveParams = { ...DEFAULT_PARAMS, ...this.params, ...Y };
      this.model = caFn.fit(effectiveParams);
    } else {
      effectiveParams = { ...DEFAULT_PARAMS, ...this.params, ...opts };
      this.model = caFn.fit(Y, effectiveParams);
    }
    this.fitted = true;
    this.params = {
      scaling: normalizeScaling(effectiveParams.scaling),
      omit_missing: effectiveParams.omit_missing,
      ...(effectiveParams.columns || effectiveParams.X
        ? { columns: effectiveParams.columns ?? effectiveParams.X }
        : {}),
    };
    return this;
  }

  /**
   * Scores of new sites on the fitted axes (supplementary rows), by the
   * transition formula; a training row gets back its own score.
   * @param {number[][]|Object} Y - Rows on the fitted species, or `{ data, columns }` (columns default to
   *   the fitted ones)
   * @returns {Array<Object>} `{ ca1, ca2, ... }` per row
   */
  transform(Y) {
    this._ensureFitted('transform');
    return caFn.transform(this.model, Y);
  }

  /**
   * The fit in brief.
   * @returns {Object} `{ nAxes, eigenvalues, totalInertia, varianceExplained, cumulativeVariance, scaling }`
   */
  summary() {
    this._ensureFitted('summary');
    const { eigenvalues, totalInertia, varianceExplained, scaling } = this.model;
    let running = 0;
    return {
      nAxes: eigenvalues.length,
      eigenvalues,
      totalInertia,
      varianceExplained,
      cumulativeVariance: varianceExplained.map((v) => (running += v)),
      scaling,
    };
  }

  /**
   * Site or species scores, scaled or raw.
   * @param {'sites'|'samples'|'species'|'variables'|'loadings'} [type='sites']
   * @param {boolean} [scaled=true] - The chosen scaling, or the raw (weighted orthonormal) scores
   * @returns {Array<Object>} `{ ca1, ... }` per site, or `{ variable, ca1, ... }` per species
   */
  getScores(type = 'sites', scaled = true) {
    this._ensureFitted('getScores');
    const kind = type.toLowerCase();
    if (kind === 'sites' || kind === 'samples') {
      return scaled ? this.model.scores : toScoreObjects(this.model.rawScores, 'ca');
    }
    if (kind === 'species' || kind === 'variables' || kind === 'loadings') {
      return scaled
        ? this.model.loadings
        : toLoadingObjects(this.model.rawLoadings, this.model.featureNames, 'ca');
    }
    throw new Error(`Unknown score type "${type}". Expected "sites" or "species".`);
  }

  /**
   * The fitted estimator as a plain object; `CA.fromJSON` restores it.
   * @returns {Object}
   */
  toJSON() {
    return {
      __class__: 'CA',
      params: this.getParams(),
      fitted: !!this.fitted,
      model: this.model
    };
  }

  /**
   * Restore a CA instance from JSON produced by toJSON().
   * @param {Object} [obj]
   * @returns {CA}
   */
  static fromJSON(obj = {}) {
    return withoutOptionCheck(() => {
      const inst = new CA(obj.params || {});
      if (obj.model) {
        inst.model = obj.model;
        inst.fitted = !!obj.fitted;
      }
      return inst;
    });
  }
}

registerSerializable({ CA });

export default CA;
