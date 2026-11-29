/**
 * Stats module exports
 */

import { normal, uniform, gamma, beta, chisq, qchisq } from './distribution.js';
import {
  oneSampleTTest as oneSampleTTestFn,
  twoSampleTTest as twoSampleTTestFn,
  pairedTTest as pairedTTestFn,
  chiSquareTest as chiSquareTestFn,
  oneWayAnova as oneWayAnovaFn,
  tukeyHSD as tukeyHSDFn,
  mannWhitneyU as mannWhitneyUFn,
  kruskalWallis as kruskalWallisFn,
  cohensD,
  etaSquared,
  omegaSquared,
  bonferroni,
  holmBonferroni,
  fdr,
  leveneTest,
  pearsonCorrelation,
  spearmanCorrelation,
  fisherExactTest
} from './tests.js';

import { GLM } from './estimators/GLM.js';
import {
  OneSampleTTest,
  TwoSampleTTest,
  ChiSquareTest,
  OneWayAnova,
  TukeyHSD
} from './estimators/tests.js';

import {
  compareModels,
  likelihoodRatioTest,
  pairwiseLRT,
  modelSelectionPlot,
  aicWeightPlot,
  coefficientComparisonPlot,
  crossValidate,
  crossValidateModels
} from './model_comparison.js';

// Alias classes under camelCase names for ergonomic construction.
// These are 1:1 aliases of the exported estimator classes above; they are
// excluded from generated docs (@ignore) since deno-doc cannot derive an
// explicit type for a bare identifier alias in a .js file. See the PascalCase
// classes (OneSampleTTest, TwoSampleTTest, ...) for the documented API.
/**
 * camelCase alias of the {@link OneSampleTTest} estimator class.
 * @ignore
 */
const oneSampleTTest = OneSampleTTest;
/**
 * camelCase alias of the {@link TwoSampleTTest} estimator class.
 * @ignore
 */
const twoSampleTTest = TwoSampleTTest;
/**
 * camelCase alias of the {@link ChiSquareTest} estimator class.
 * @ignore
 */
const chiSquareTest = ChiSquareTest;
/**
 * camelCase alias of the {@link OneWayAnova} estimator class.
 * @ignore
 */
const oneWayAnova = OneWayAnova;
/**
 * camelCase alias of the {@link TukeyHSD} estimator class.
 * @ignore
 */
const tukeyHSD = TukeyHSD;

// Alias functional tests for camelCase export (1:1 aliases; @ignore as above).
/**
 * Paired-sample t-test: the same function as `hypothesis.pairedTTest`, documented there.
 * @ignore
 */
const pairedTTest = pairedTTestFn;
/**
 * Mann-Whitney U rank-sum test: the same function as `hypothesis.mannWhitneyU`, documented there.
 * @ignore
 */
const mannWhitneyU = mannWhitneyUFn;
/**
 * Kruskal-Wallis test on ranks: the same function as `hypothesis.kruskalWallis`, documented there.
 * @ignore
 */
const kruskalWallis = kruskalWallisFn;

/**
 * Hypothesis tests as plain functions, each returning its result object
 * (the estimator classes, such as `OneSampleTTest`, wrap them).
 *
 * `alternative` is `'two-sided'` (default), `'less'` or `'greater'`. Results:
 * one-sample and paired t `{ statistic, pValue, df, mean, se, alternative }`
 * (paired: on sample1 - sample2); two-sample t, pooled variances
 * `{ statistic, pValue, df, mean1, mean2, pooledSE, alternative }`;
 * chi-square goodness of fit and Kruskal-Wallis `{ statistic, pValue, df }`;
 * ANOVA `{ statistic, pValue, dfBetween, dfWithin, MSbetween, MSwithin }`;
 * Mann-Whitney (normal approximation) `{ statistic, pValue, alternative, U1,
 * U2 }`; Tukey HSD (groups as an array or an object of named groups)
 * `{ comparisons: [{ groups, groupLabels, diff, lowerCI, upperCI, pValue,
 * significant }], groupMeans, groupNames, MSwithin, dfWithin, alpha }`.
 *
 * @example
 * stats.hypothesis.twoSampleTTest([1, 2, 3], [4, 5, 7]).pValue; // 0.0341
 *
 * @type {{
 *   oneSampleTTest: (sample: number[], options?: {mu?: number, alternative?: string}) => Object,
 *   twoSampleTTest: (sample1: number[], sample2: number[], options?: {alternative?: string}) => Object,
 *   pairedTTest: (sample1: number[], sample2: number[], options?: {mu?: number, alternative?: string}) => Object,
 *   chiSquareTest: (observed: number[], expected: number[]) => Object,
 *   oneWayAnova: (groups: number[][]) => Object,
 *   tukeyHSD: (groups: number[][]|Record<string, number[]>, options?: {alpha?: number}) => Object,
 *   mannWhitneyU: (sample1: number[], sample2: number[], options?: {alternative?: string}) => Object,
 *   kruskalWallis: (groups: number[][]) => Object,
 * }}
 */
const hypothesis = {
  oneSampleTTest: oneSampleTTestFn,
  twoSampleTTest: twoSampleTTestFn,
  pairedTTest: pairedTTestFn,
  chiSquareTest: chiSquareTestFn,
  oneWayAnova: oneWayAnovaFn,
  tukeyHSD: tukeyHSDFn,
  mannWhitneyU: mannWhitneyUFn,
  kruskalWallis: kruskalWallisFn
};

export {
  // Distributions
  normal,
  uniform,
  gamma,
  beta,
  chisq,
  qchisq,

  // Hypothesis test helper namespace (functional)
  hypothesis,

  // Generalized Linear Models (GLM and GLMM)
  GLM,

  // Model comparison and selection
  compareModels,
  likelihoodRatioTest,
  pairwiseLRT,
  modelSelectionPlot,
  aicWeightPlot,
  coefficientComparisonPlot,
  crossValidate,
  crossValidateModels,

  // Hypothesis test estimator classes
  OneSampleTTest,
  TwoSampleTTest,
  ChiSquareTest,
  OneWayAnova,
  TukeyHSD,
  oneSampleTTest,
  twoSampleTTest,
  chiSquareTest,
  oneWayAnova,
  tukeyHSD,

  // Additional statistical tests (functional only)
  pairedTTest,
  mannWhitneyU,
  kruskalWallis,

  // Effect sizes
  cohensD,
  etaSquared,
  omegaSquared,

  // Multiple testing corrections
  bonferroni,
  holmBonferroni,
  fdr,

  // Assumption testing
  leveneTest,

  // Correlation tests
  pearsonCorrelation,
  spearmanCorrelation,

  // Contingency tables
  fisherExactTest
};
