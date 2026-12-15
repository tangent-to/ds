/**
 * NMDS - non-metric multidimensional scaling estimator (class wrapper)
 *
 * Wraps the functional fit of src/mva/nmds.js with the interface of the
 * other ordinations: `fit` on a table, a matrix or a dissimilarity matrix,
 * `model` with `scores` and `loadings` for `plot.ordiplot`, and JSON
 * persistence.
 */

import { checkOptions, withoutOptionCheck } from '../../core/estimators/options.js';
import { Transformer, registerSerializable } from '../../core/estimators/estimator.js';
import { prepareX, attachSourceRows } from '../../core/table.js';
import * as nmdsFn from '../nmds.js';
import { toScoreObjects, toLoadingObjects } from '../scaling.js';

const DEFAULT_PARAMS = {
  k: 2,
  metric: 'braycurtis',
  tries: 20,
  maxIter: 200,
  tol: 1e-7,
  seed: null,
  columns: null,
  omit_missing: true,
  expand: true,
};

const FIT_KEYS = ['k', 'metric', 'tries', 'maxIter', 'tol', 'seed'];

/**
 * Non-metric multidimensional scaling, as vegan's `metaMDS`: places the
 * sites in `k` dimensions so that the order of their distances matches the
 * order of their dissimilarities (Bray-Curtis by default), minimizing
 * Kruskal's stress-1 by SMACOF with monotone regression. The first try starts
 * from classical scaling, the others at random; the lowest stress is kept.
 * The solution is centred, rotated to principal components and scaled so
 * that its squared distances sum to the squared dissimilarities (vegan
 * rescales to half-change units instead; the configurations agree up to
 * scale, as a Procrustes comparison shows).
 *
 * Fit a table of abundances with `fit({ data, columns })` (rows with a
 * missing value are dropped), a numeric matrix with `fit(X)`, or a
 * precomputed dissimilarity matrix with `fit({ dissimilarity })`. After `fit`,
 * `nmds.model` holds `scores` (`{ nmds1, nmds2, ... }` per site), `stress`,
 * `stresses` (one per try), `converged`, `shepard` (dissimilarities,
 * distances and fitted disparities, for a Shepard plot) and, from abundances,
 * `loadings`: species scores as weighted averages of the site scores
 * (vegan's `wascores`, expanded). As a rule of thumb, a stress below 0.1 is a
 * good fit and above 0.2 a poor one.
 *
 * @example
 * const nmds = new mva.NMDS({ seed: 1 }).fit({ data: rows, columns: species });
 * nmds.model.stress;     // 0.118
 * nmds.model.scores[0];  // { nmds1: -0.21, nmds2: 0.12 }
 * plot.ordiplot(nmds).show(Plot);
 */
export class NMDS extends Transformer {
  /**
   * @param {Object} [params]
   * @param {number} [params.k=2] - Number of dimensions
   * @param {string|Function} [params.metric='braycurtis'] - Dissimilarity between rows: a name of
   *   `ml.distances.getDistanceFunction` ('braycurtis', 'jaccard', 'euclidean', ...) or a function (a, b) => d
   * @param {number} [params.tries=20] - Starts: classical scaling, then random configurations
   * @param {number} [params.maxIter=200] - Iterations per try
   * @param {number} [params.tol=1e-7] - Stop a try when the stress changes by less than this
   * @param {number|null} [params.seed=null] - Seed of the random starts; `null` uses `Math.random`
   * @param {string[]|null} [params.columns=null] - Columns of a table, or names for a matrix's columns
   * @param {boolean} [params.omit_missing=true] - Drop rows with a missing value (table fits)
   * @param {boolean} [params.expand=true] - Expand the species scores to the variance of the site scores
   */
  constructor(params = {}) {
    checkOptions('NMDS', params);
    const merged = { ...DEFAULT_PARAMS, ...params };
    super(merged);
    this.params = merged;
    this.model = null;
  }

  /**
   * Fit: `fit({ data, columns })` on a table of abundances, `fit(X)` on a numeric matrix, or
   * `fit({ dissimilarity })` on a symmetric dissimilarity matrix. The constructor's options can also be
   * given here.
   * @param {number[][]|{data?: Array<Object>|Object, columns?: string[], dissimilarity?: number[][]}} X
   * @param {Object} [opts] - The constructor's options, with a matrix
   * @returns {this}
   */
  fit(X, opts = {}) {
    let p;
    let matrix = null;
    let dissimilarity = null;
    let prepared = null;
    let featureNames = null;

    if (X && typeof X === 'object' && !Array.isArray(X) && X.dissimilarity) {
      p = { ...DEFAULT_PARAMS, ...this.params, ...X };
      dissimilarity = X.dissimilarity;
    } else if (X && typeof X === 'object' && !Array.isArray(X) && (X.data || X.columns || X.X)) {
      p = { ...DEFAULT_PARAMS, ...this.params, ...X };
      prepared = prepareX({
        columns: p.columns || p.X || null,
        data: p.data,
        omit_missing: p.omit_missing,
      });
      matrix = prepared.X;
      featureNames = prepared.columns.map(String);
    } else if (Array.isArray(X)) {
      p = { ...DEFAULT_PARAMS, ...this.params, ...opts };
      matrix = X;
      const width = X[0]?.length ?? 0;
      featureNames = Array.isArray(p.columns) && p.columns.length === width
        ? p.columns.map(String)
        : Array.from({ length: width }, (_, j) => `var${j + 1}`);
    } else {
      throw new Error('NMDS.fit: pass a table { data, columns }, a numeric matrix, or { dissimilarity }');
    }

    const fitOptions = Object.fromEntries(FIT_KEYS.map((key) => [key, p[key]]));
    const result = nmdsFn.fit(dissimilarity ? { dissimilarity } : matrix, fitOptions);

    const model = {
      ordination: 'nmds',
      k: result.k,
      stress: result.stress,
      stresses: result.stresses,
      converged: result.converged,
      iterations: result.iterations,
      tries: result.tries,
      points: result.points,
      scores: toScoreObjects(result.points, 'nmds'),
      shepard: result.shepard,
      metric: dissimilarity ? 'precomputed' : (typeof p.metric === 'function' ? 'custom' : p.metric),
      featureNames,
      loadings: null,
      rawLoadings: null,
    };

    // Species scores only make sense from abundances (non-negative rows)
    if (matrix && matrix.every((row) => row.every((v) => v >= 0))) {
      const wa = nmdsFn.wascores(result.points, matrix, { expand: p.expand });
      model.rawLoadings = wa;
      model.loadings = toLoadingObjects(wa, featureNames, 'nmds');
    }

    if (prepared) attachSourceRows(model, prepared);

    this.model = model;
    this.fitted = true;
    this.params = {
      ...Object.fromEntries(Object.keys(DEFAULT_PARAMS).map((key) => [key, p[key]])),
      columns: featureNames && prepared ? featureNames : (p.columns ?? null),
    };
    if (typeof this.params.metric === 'function') this.params.metric = 'custom';
    return this;
  }

  /**
   * The fit in brief.
   * @returns {{k: number, stress: number, converged: boolean, tries: number, bestOf: number[], metric: string}}
   */
  summary() {
    this._ensureFitted('summary');
    const { k, stress, converged, tries, stresses, metric } = this.model;
    return { k, stress, converged, tries, bestOf: [...stresses].sort((a, b) => a - b), metric };
  }

  /**
   * Site or species scores.
   * @param {'sites'|'species'|'loadings'} [type='sites']
   * @returns {Array<Object>} `{ nmds1, ... }` per site, or `{ variable, nmds1, ... }` per species
   */
  getScores(type = 'sites') {
    this._ensureFitted('getScores');
    const t = type.toLowerCase();
    if (t === 'sites' || t === 'samples') return this.model.scores;
    if (t === 'species' || t === 'variables' || t === 'loadings') {
      if (!this.model.loadings) throw new Error('NMDS: species scores need a fit on abundances, not on a dissimilarity matrix');
      return this.model.loadings;
    }
    throw new Error(`Unknown score type "${type}". Expected "sites" or "species".`);
  }

  /**
   * The fitted estimator as a plain object; `NMDS.fromJSON` restores it.
   * @returns {Object}
   */
  toJSON() {
    return {
      __class__: 'NMDS',
      params: this.getParams(),
      fitted: !!this.fitted,
      model: this.model,
    };
  }

  /**
   * Restore an NMDS from JSON produced by toJSON().
   * @param {Object} [obj]
   * @returns {NMDS}
   */
  static fromJSON(obj = {}) {
    return withoutOptionCheck(() => {
      const inst = new NMDS(obj.params || {});
      if (obj.model) {
        inst.model = obj.model;
        inst.fitted = !!obj.fitted;
      }
      return inst;
    });
  }
}

registerSerializable({ NMDS });

export default NMDS;
