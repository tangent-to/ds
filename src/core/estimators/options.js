/**
 * The options each public estimator reads, and the check that rejects the
 * others.
 *
 * An option the code never reads used to be dropped without a word:
 * `new ml.KMeans({ k: 3 }).fit({ data, columns, standardize: true })` ran on
 * the raw columns, and `new ml.KNNClassifier({ weight: 'distance' })` voted
 * uniformly. Both looked like working code. Rejecting the name, with the
 * accepted ones and the closest match, turns that silent change of analysis
 * into an error at the line that caused it, as Python does for an unexpected
 * keyword argument.
 */

const TREE = ['maxDepth', 'minSamplesSplit', 'minSamplesLeaf', 'minGain', 'maxLeafNodes',
  'criterion', 'maxFeatures', 'random', 'task'];
const FOREST = ['nEstimators', 'maxDepth', 'minSamplesSplit', 'maxFeatures', 'minImpurityDecrease',
  'maxSamples', 'warmStart', 'oobScore', 'seed', 'task'];
const BOOSTING = ['nEstimators', 'learningRate', 'maxDepth', 'minSamplesSplit', 'minSamplesLeaf',
  'minGain', 'subsample', 'maxFeatures', 'seed', 'task'];
const KNN = ['k', 'weights', 'algorithm', 'metric', 'p'];
// lambdaMin, lambdaMax and nSteps are accepted and reported as ignored (GAM.js)
const GAM = ['nSplines', 'basis', 'smoothMethod', 'lambda', 'penaltyOrder', 'knotPlacement',
  'linear', 'maxIter', 'tol', 'task', 'lambdaMin', 'lambdaMax', 'nSteps'];

/** Constructor options, by class name. */
export const OPTIONS = {
  // ml: estimators
  KMeans: ['k', 'maxIter', 'tol', 'seed'],
  DBSCAN: ['eps', 'minSamples'],
  HCA: ['linkage', 'k', 'omit_missing'],
  HDBSCAN: ['minClusterSize', 'minSamples', 'metric', 'alpha', 'clusterSelectionMethod',
    'clusterSelectionEpsilon', 'allowSingleCluster', 'maxClusterSize'],
  KNNClassifier: KNN,
  KNNRegressor: KNN,
  DecisionTreeClassifier: TREE,
  DecisionTreeRegressor: TREE,
  RandomForestClassifier: [...FOREST, 'classWeight'],
  RandomForestRegressor: FOREST,
  GradientBoostingClassifier: BOOSTING,
  GradientBoostingRegressor: BOOSTING,
  GAMClassifier: GAM,
  GAMRegressor: GAM,
  PolynomialRegressor: ['degree', 'intercept', 'omit_missing'],
  MLPRegressor: ['layerSizes', 'activation', 'optimizer', 'learningRate', 'epochs', 'batchSize',
    'dropout', 'normalizeY', 'seed', 'verbose', 'omit_missing'],
  GaussianProcessRegressor: ['kernel', 'lengthScale', 'variance', 'amplitude', 'period', 'nu',
    'alpha', 'noiseLevel', 'normalizeY', 'normalize_y', 'optimize', 'optimizer', 'nRestarts',
    'nRestartsOptimizer', 'randomState', 'seed'],
  // ml: imputation, outliers, preprocessing
  SimpleImputer: ['strategy', 'fill_value', 'copy'],
  KNNImputer: ['n_neighbors', 'weights', 'metric', 'copy'],
  IterativeImputer: ['initial_strategy', 'max_iter', 'tol', 'min_value', 'max_value', 'verbose', 'copy'],
  IsolationForest: ['n_estimators', 'max_samples', 'contamination', 'max_features', 'random_state',
    'label_column'],
  LocalOutlierFactor: ['n_neighbors', 'algorithm', 'metric', 'contamination', 'novelty', 'label_column'],
  MahalanobisDistance: ['contamination', 'use_chi2', 'label_column'],
  MinMaxScaler: ['featureRange'],
  PolynomialFeatures: ['degree', 'includeBias'],
  // clustering
  ConsensusCluster: ['estimators', 'threshold', 'linkage'],
  // mva
  PCA: ['center', 'scale', 'columns', 'omit_missing', 'scaling'],
  LDA: ['scale', 'scaling'],
  RDA: ['scale', 'scaling', 'constrained', 'omit_missing'],
  CanCor: ['center', 'scale'],
  CCA: ['scaling', 'omit_missing'],
  PCoA: ['metric', 'k', 'omit_missing'],
  CA: ['scaling', 'omit_missing', 'columns'],
  NMDS: ['k', 'metric', 'tries', 'maxIter', 'tol', 'seed', 'columns', 'omit_missing', 'expand'],
  CompositionalImputer: ['maxIter', 'tol'],
  CompositionalOutlierDetector: ['transform', 'alpha'],
  // stats
  GLM: ['family', 'link', 'multiclass', 'randomEffects', 'intercept', 'maxIter', 'tol', 'dispersion',
    'theta', 'REML', 'alpha', 'regularization', 'compress', 'keepFittedValues',
    'warnOnNoConvergence', 'warnLargeDataset'],
};

/** Keys of the `{ data, columns }` object that the clustering estimators' `fit` reads, beyond their options. */
export const TABLE_FIT_KEYS = ['data', 'columns', 'X', 'omit_missing'];

// Restoring a saved model rebuilds it from its saved parameters, which can
// hold fields an older version wrote; those are not the caller's typos.
let restoring = 0;

/**
 * Run `fn` with the option check off, for rebuilding an estimator from saved
 * parameters.
 * @template T
 * @param {() => T} fn
 * @returns {T}
 */
export function withoutOptionCheck(fn) {
  restoring += 1;
  try {
    return fn();
  } finally {
    restoring -= 1;
  }
}

const squash = (s) => s.toLowerCase().replace(/_/g, '');

/** Edit distance, for the "did you mean" of an unknown option. */
function distance(a, b) {
  const row = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    let prev = row[0];
    row[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const next = Math.min(row[j] + 1, row[j - 1] + 1, prev + (a[i - 1] === b[j - 1] ? 0 : 1));
      prev = row[j];
      row[j] = next;
    }
  }
  return row[b.length];
}

function closest(name, allowed) {
  let best = null;
  let bestD = Infinity;
  for (const option of allowed) {
    const d = distance(squash(name), squash(option));
    if (d < bestD) { bestD = d; best = option; }
  }
  return bestD <= Math.max(2, Math.floor(name.length / 3)) ? best : null;
}

/**
 * Throw if `given` holds an option that `owner` doesn't read.
 * @param {string} owner - Class name, a key of `OPTIONS`, or a label when `allowed` is given
 * @param {Object|null|undefined} given - The options object as passed
 * @param {string[]} [allowed] - Accepted names; defaults to `OPTIONS[owner]`
 * @throws {TypeError} Naming each unknown option, the closest accepted one and the full list
 */
export function checkOptions(owner, given, allowed = OPTIONS[owner]) {
  if (restoring || !allowed || !given || typeof given !== 'object' || Array.isArray(given)) return;
  const unknown = Object.keys(given).filter((key) => !allowed.includes(key));
  if (unknown.length === 0) return;
  const described = unknown.map((key) => {
    const hint = closest(key, allowed);
    return hint ? `"${key}" (did you mean "${hint}"?)` : `"${key}"`;
  });
  throw new TypeError(
    `${owner}: unknown option${unknown.length > 1 ? 's' : ''} ${described.join(', ')}. ` +
    `${owner} accepts: ${allowed.join(', ')}.`,
  );
}
