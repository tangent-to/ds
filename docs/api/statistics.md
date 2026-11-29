---
layout: default
title: Statistics
parent: API Reference
nav_order: 1
has_children: true
permalink: /api/statistics
---
# stats

## Classes

### GLM

Inherited from `Estimator`: `load()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `transform()`.

#### Extends

- `Estimator`

#### Constructors

##### Constructor

```ts
new GLM(params?): GLM;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `family`: `string`; `link`: `string`; `multiclass`: `string`; `randomEffects`: `Object`; `intercept`: `boolean`; `maxIter`: `number`; `tol`: `number`; `regularization`: `Object`; `dispersion`: `string` \| `number`; `theta`: `number`; `REML`: `boolean`; `alpha`: `number`; `compress`: `boolean`; `keepFittedValues`: `boolean`; `warnOnNoConvergence`: `boolean`; `warnLargeDataset`: `boolean`; \} | Model parameters |
| `params.family` | `string` | GLM family (gaussian, binomial, poisson, gamma, inverse_gaussian, negative_binomial) |
| `params.link` | `string` | Link function (default: canonical link for family) |
| `params.multiclass` | `string` | Multiclass strategy: 'ovr' (one-vs-rest), 'multinomial' (softmax), or null (binary/regression) |
| `params.randomEffects` | `Object` | Random effects for array/table fits: {intercept: groups, slopes: {name: {groups, values}}}, each an independent term. Formulas take lme4's random-effects syntax (intercepts, correlated or uncorrelated slopes, nested a/b). Mixed models are fitted as lme4: gaussian (identity link) as lmer, binomial and poisson as glmer (Laplace) |
| `params.intercept` | `boolean` | Include intercept term (default: true) |
| `params.maxIter` | `number` | Maximum iterations (default: 100; mixed models: Newton steps of the final optimization) |
| `params.tol` | `number` | Convergence tolerance (default: 1e-8 for GLM; mixed models use their own) |
| `params.regularization` | `Object` | Regularization {alpha, l1_ratio} |
| `params.dispersion` | `string` \| `number` | Dispersion estimation: 'estimate', 'fixed', or numeric |
| `params.theta` | `number` | Theta parameter for negative binomial (default: 1) |
| `params.REML` | `boolean` | Gaussian mixed models: REML (default, as lme4's lmer) or ML (false) |
| `params.alpha` | `number` | Significance level for confidence intervals (default: 0.05 for 95% CIs) |
| `params.compress` | `boolean` | Compress model to save memory (default: false) |
| `params.keepFittedValues` | `boolean` | Keep fitted values and residuals (default: true) |
| `params.warnOnNoConvergence` | `boolean` | Warn if model doesn't converge (default: true) |
| `params.warnLargeDataset` | `boolean` | Warn about large datasets in browser (default: true) |

#### Accessors

##### coefficients

###### Get Signature

```ts
get coefficients(): any;
```

Get coefficients (for backward compatibility with lm interface)

###### Returns

`any`

##### intercept

###### Get Signature

```ts
get intercept(): boolean;
```

Get intercept flag (for backward compatibility)

###### Returns

`boolean`

#### Methods

##### fit()

```ts
fit(...args): GLM;
```

Fit the GLM or GLMM

Supports multiple calling conventions:
- fit(X, y)
- fit(X, y, weights, offset)
- fit({ X, y, data })
- fit({ X, y, groups, data }) for mixed models
- fit('y ~ x1 + x2', data) - R-style formula
- fit({ formula: 'y ~ x1 + x2', data }) - formula in object

In a formula, string and boolean columns (and factor(x), C(x)) are
factors coded as R's model.matrix: treatment contrasts with the first
level (code-point order) as reference, one column per level for the first
factor of 'y ~ 0 + f', interactions named as R's ('speciesGentoo:x').
The levels are kept for predict and toJSON; a new level is an error. A
binomial response of strings is a factor whose first level is failure;
with `multiclass: 'multinomial'`, a response with three or more levels
is fitted as nnet::multinom.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| ...`args` | `any`[] |

###### Returns

[`GLM`](#glm)

##### predict()

```ts
predict(X, options?): any[];
```

Predict from the fitted model

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `any`[] | Predictors or table-style object |
| `options` | \{ `type`: `string`; `interval`: `boolean`; `level`: `number`; `allowNewGroups`: `boolean`; \} | Prediction options |
| `options.type` | `string` | Prediction type: 'link', 'response', 'class' (multiclass), 'proba' (multiclass) |
| `options.interval` | `boolean` | For a single-response fixed-effects GLM, return pointwise Wald confidence intervals for the fitted mean (default: false) |
| `options.level` | `number` | Confidence level, strictly between zero and one (default: 0.95) |
| `options.allowNewGroups` | `boolean` | For GLMM: allow new groups (default: true) |

###### Returns

`any`[]

Predictions

##### summary()

```ts
summary(options?): string;
```

Get model summary (lme4-style for mixed models)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `alpha`: `number`; \} | Summary options |
| `options.alpha` | `number` | Significance level for CIs (default: from constructor) |

###### Returns

`string`

##### confint()

```ts
confint(alpha?): Object[];
```

Compute confidence intervals for coefficients

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `alpha` | `number` | `null` | Significance level (default: 0.05 for 95% CIs) |

###### Returns

`Object`[]

Array of {lower, upper} for each coefficient

##### pvalues()

```ts
pvalues(): number[];
```

Compute p-values for coefficients (Wald test)

Note: For mixed models, p-values are controversial and should be
interpreted with caution. Prefer confidence intervals.

###### Returns

`number`[]

P-values for each coefficient

##### score()

```ts
score(
   yTrue, 
   yPred, ...
   args): number;
```

Score the model (R² for regression families, accuracy for binomial/multiclass)

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `yTrue` | `any` |
| `yPred` | `any` |
| ...`args` | `any`[] |

###### Returns

`number`

##### toJSON()

```ts
toJSON(): object;
```

Serialize to JSON

###### Returns

`object`

###### \_\_class\_\_

```ts
__class__: string = 'GLM';
```

###### params

```ts
params: object;
```

###### params.family

```ts
family: string;
```

###### params.link

```ts
link: string;
```

###### params.multiclass

```ts
multiclass: string;
```

###### params.randomEffects

```ts
randomEffects: Object;
```

###### params.intercept

```ts
intercept: boolean;
```

###### params.maxIter

```ts
maxIter: number;
```

###### params.tol

```ts
tol: number;
```

###### params.regularization

```ts
regularization: Object;
```

###### params.dispersion

```ts
dispersion: string | number;
```

###### params.theta

```ts
theta: number;
```

###### params.REML

```ts
REML: boolean;
```

###### params.alpha

```ts
alpha: number;
```

###### params.compress

```ts
compress: boolean;
```

###### params.keepFittedValues

```ts
keepFittedValues: boolean;
```

###### params.warnOnNoConvergence

```ts
warnOnNoConvergence: boolean;
```

###### params.warnLargeDataset

```ts
warnLargeDataset: boolean;
```

###### fitted

```ts
fitted: boolean;
```

###### model

```ts
model: Object | null;
```

###### models

```ts
models: 
  | {
[k: string]: any;
}
  | null;
```

###### classes

```ts
classes: any;
```

###### targetNames

```ts
targetNames: any;
```

###### isMulticlass

```ts
isMulticlass: boolean;
```

###### isMultiOutput

```ts
isMultiOutput: boolean;
```

###### isMultinomial

```ts
isMultinomial: boolean | undefined;
```

###### isMixed

```ts
isMixed: boolean;
```

###### columnsX

```ts
columnsX: any;
```

###### columnY

```ts
columnY: any;
```

###### formula

```ts
formula: any;
```

###### omitted

```ts
omitted: any;
```

###### xlevels

```ts
xlevels: any;
```

###### formulaIntercept

```ts
formulaIntercept: any;
```

###### responseLevels

```ts
responseLevels: string[] | null;
```

##### fromJSON()

```ts
static fromJSON(obj): GLM;
```

Deserialize from JSON

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `obj` | `any` |

***

### OneSampleTTest

Inherited from `StatisticalTest`: `fromJSON()`, `load()`, `summary()`, `toJSON()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`, `transform()`.

#### Extends

- `StatisticalTest`

#### Methods

##### fit()

```ts
fit(sample, opts?): OneSampleTTest;
```

Fit should be implemented by subclasses.
Return `this` for chaining.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `sample` | `any` |
| `opts` | \{ \} |

***

### TwoSampleTTest

Inherited from `StatisticalTest`: `fromJSON()`, `load()`, `summary()`, `toJSON()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`, `transform()`.

#### Extends

- `StatisticalTest`

#### Methods

##### fit()

```ts
fit(
   sample1, 
   sample2?, 
   opts?): TwoSampleTTest;
```

Fit should be implemented by subclasses.
Return `this` for chaining.

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `sample1` | `any` | `undefined` |
| `sample2` | `null` | `null` |
| `opts` | \{ \} | `{}` |

***

### OneWayAnova

Inherited from `StatisticalTest`: `fromJSON()`, `load()`, `summary()`, `toJSON()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`, `transform()`.

#### Extends

- `StatisticalTest`

#### Methods

##### fit()

```ts
fit(groups, opts?): OneWayAnova;
```

Fit should be implemented by subclasses.
Return `this` for chaining.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `groups` | `any` |
| `opts` | \{ \} |

***

### ChiSquareTest

Inherited from `StatisticalTest`: `fromJSON()`, `load()`, `summary()`, `toJSON()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`, `transform()`.

#### Extends

- `StatisticalTest`

#### Methods

##### fit()

```ts
fit(
   observed, 
   expected?, 
   opts?): ChiSquareTest;
```

Fit should be implemented by subclasses.
Return `this` for chaining.

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `observed` | `any` | `undefined` |
| `expected` | `null` | `null` |
| `opts` | \{ \} | `{}` |

***

### TukeyHSD

Inherited from `StatisticalTest`: `fromJSON()`, `load()`, `summary()`, `toJSON()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`, `transform()`.

#### Extends

- `StatisticalTest`

#### Methods

##### fit()

```ts
fit(groups, opts?): TukeyHSD;
```

Fit should be implemented by subclasses.
Return `this` for chaining.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `groups` | `any` |
| `opts` | \{ \} |

###### Returns

[`TukeyHSD`](#tukeyhsd)

## Variables

### normal

```ts
const normal: object;
```

Normal distribution

#### Type Declaration

##### pdf()

```ts
pdf(x, params?): number;
```

Probability density function

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number` | Value |
| `params` | `Object` | {mean, sd} |

###### Returns

`number`

Probability density

##### cdf()

```ts
cdf(x, params?): number;
```

Cumulative distribution function

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number` | Value |
| `params` | `Object` | {mean, sd} |

###### Returns

`number`

Cumulative probability

##### quantile()

```ts
quantile(p, params?): number;
```

Quantile function (inverse CDF)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `p` | `number` | Probability |
| `params` | `Object` | {mean, sd} |

###### Returns

`number`

Quantile

***

### uniform

```ts
const uniform: object;
```

#### Type Declaration

##### pdf()

```ts
pdf(x, params?): number;
```

Probability density function

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number` | Value |
| `params` | `Object` | {min, max} |

###### Returns

`number`

Probability density

##### cdf()

```ts
cdf(x, params?): number;
```

Cumulative distribution function

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number` | Value |
| `params` | `Object` | {min, max} |

###### Returns

`number`

Cumulative probability

##### quantile()

```ts
quantile(p, params?): number;
```

Quantile function

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `p` | `number` | Probability |
| `params` | `Object` | {min, max} |

###### Returns

`number`

Quantile

***

### gamma

```ts
const gamma: object;
```

#### Type Declaration

##### pdf()

```ts
pdf(x, params?): number;
```

Probability density function

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number` | Value (x > 0) |
| `params` | `Object` | {shape, scale} or {shape, rate} |

###### Returns

`number`

Probability density

##### cdf()

```ts
cdf(x, params?): number;
```

Cumulative distribution function

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number` | Value |
| `params` | `Object` | {shape, scale} or {shape, rate} |

###### Returns

`number`

Cumulative probability

##### quantile()

```ts
quantile(p, params?): number;
```

Quantile function (inverse CDF)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `p` | `number` | Probability |
| `params` | `Object` | {shape, scale} or {shape, rate} |

###### Returns

`number`

Quantile

***

### beta

```ts
const beta: object;
```

#### Type Declaration

##### pdf()

```ts
pdf(x, params?): number;
```

Probability density function

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number` | Value in [0, 1] |
| `params` | `Object` | {alpha, beta} |

###### Returns

`number`

Probability density

##### cdf()

```ts
cdf(x, params?): number;
```

Cumulative distribution function

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number` | Value in [0, 1] |
| `params` | `Object` | {alpha, beta} |

###### Returns

`number`

Cumulative probability

##### quantile()

```ts
quantile(p, params?): number;
```

Quantile function (inverse CDF)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `p` | `number` | Probability |
| `params` | `Object` | {alpha, beta} |

###### Returns

`number`

Quantile

***

### chisq

```ts
const chisq: object;
```

#### Type Declaration

##### pdf()

```ts
pdf(x, params?): number;
```

Probability density function

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number` | Value (x > 0) |
| `params` | `Object` | {df} |

###### Returns

`number`

Probability density

##### cdf()

```ts
cdf(x, params?): number;
```

Cumulative distribution function

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number` | Value |
| `params` | `Object` | {df} |

###### Returns

`number`

Cumulative probability

##### quantile()

```ts
quantile(p, params?): number;
```

Quantile function (inverse CDF)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `p` | `number` | Probability |
| `params` | `Object` | {df} |

###### Returns

`number`

Quantile

***

### hypothesis

```ts
const hypothesis: object;
```

Functional hypothesis-test helpers grouped under a single namespace for
direct (non-estimator) usage. Each property is the functional form of the
corresponding test (`oneSampleTTest`, `twoSampleTTest`, `pairedTTest`,
`chiSquareTest`, `oneWayAnova`, `tukeyHSD`, `mannWhitneyU`, `kruskalWallis`).

#### Type Declaration

##### oneSampleTTest

```ts
oneSampleTTest: (sample, options) => Object = oneSampleTTestFn;
```

One-sample t-test

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `sample` | `number`[] | Sample data |
| `options` | `Object` | {mu: hypothesized mean, alternative: 'two-sided'|'less'|'greater'} |

###### Returns

`Object`

{statistic, pValue, df, mean, se}

##### twoSampleTTest

```ts
twoSampleTTest: (sample1, sample2, options) => Object = twoSampleTTestFn;
```

Two-sample t-test (assuming equal variances)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `sample1` | `number`[] | First sample |
| `sample2` | `number`[] | Second sample |
| `options` | `Object` | {alternative: 'two-sided'|'less'|'greater'} |

###### Returns

`Object`

{statistic, pValue, df, mean1, mean2, pooledSE}

##### pairedTTest

```ts
pairedTTest: (sample1, sample2, options) => Object = pairedTTestFn;
```

Paired t-test for dependent samples

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `sample1` | `number`[] | First sample (before) |
| `sample2` | `number`[] | Second sample (after) |
| `options` | `Object` | {mu: hypothesized mean difference (default 0), alternative: 'two-sided'|'less'|'greater'} |

###### Returns

`Object`

{statistic, pValue, df, meanDiff, se}

##### chiSquareTest

```ts
chiSquareTest: (observed, expected) => Object = chiSquareTestFn;
```

Chi-square goodness of fit test

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `observed` | `number`[] | Observed frequencies |
| `expected` | `number`[] | Expected frequencies |

###### Returns

`Object`

{statistic, pValue, df}

##### oneWayAnova

```ts
oneWayAnova: (groups) => Object = oneWayAnovaFn;
```

One-way ANOVA

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `groups` | `number`[][] | Array of group samples |

###### Returns

`Object`

{statistic, pValue, dfBetween, dfWithin, MSbetween, MSwithin}

##### tukeyHSD

```ts
tukeyHSD: (groups, options) => Object = tukeyHSDFn;
```

Tukey's Honestly Significant Difference (HSD) test
Post-hoc test for pairwise comparisons after ANOVA. Unequal group sizes
use the Tukey–Kramer standard error.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `groups` | \| `number`[][] \| \{ \} | Array or named object of group samples |
| `options` | `Object` | {alpha: significance level (default 0.05), anovaResult: optional precomputed ANOVA result} |

###### Returns

`Object`

{
  comparisons: Array of {groups: [i,j], diff, lowerCI, upperCI, pValue, significant},
  groupMeans: Array of group means,
  groupNames: Array of group labels,
  MSwithin: Mean square within groups,
  dfWithin: Degrees of freedom,
  alpha: Significance level
}

##### mannWhitneyU

```ts
mannWhitneyU: (sample1, sample2, options) => Object = mannWhitneyUFn;
```

Mann-Whitney U test (Wilcoxon rank-sum test)
Non-parametric alternative to two-sample t-test

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `sample1` | `number`[] | First sample |
| `sample2` | `number`[] | Second sample |
| `options` | `Object` | {alternative: 'two-sided'|'less'|'greater'} |

###### Returns

`Object`

{statistic (U), pValue, alternative}

##### kruskalWallis

```ts
kruskalWallis: (groups) => Object = kruskalWallisFn;
```

Kruskal-Wallis H test
Non-parametric alternative to one-way ANOVA

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `groups` | `number`[][] | Array of group samples |

###### Returns

`Object`

{statistic (H), pValue, df}

## Functions

### qchisq()

```ts
function qchisq(p, df): number;
```

Chi-square quantile (convenience wrapper kept for backwards compatibility)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `p` | `number` | Probability |
| `df` | `number` | Degrees of freedom |

#### Returns

`number`

Quantile

***

### compareModels()

```ts
function compareModels(models, options?): Object;
```

Compare multiple models with information criteria

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `models` | `Object`[] | Array of fitted GLM models with optional names |
| `options` | `Object` | Comparison options |

#### Returns

`Object`

Comparison table and best model info

***

### likelihoodRatioTest()

```ts
function likelihoodRatioTest(
   model1, 
   model2, 
   _options?): Object;
```

Perform likelihood ratio test for nested models

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model1` | `Object` | Smaller (nested) model |
| `model2` | `Object` | Larger model |
| `_options` | \{ \} | - |

#### Returns

`Object`

Test results

***

### pairwiseLRT()

```ts
function pairwiseLRT(models, _options?): Object;
```

Compare multiple models and perform pairwise LRT

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `models` | `Object`[] | Array of fitted models (should be nested) |
| `_options` | \{ \} | - |

#### Returns

`Object`

Matrix of pairwise comparisons

***

### modelSelectionPlot()

```ts
function modelSelectionPlot(models, options?): Object;
```

Generate model selection plot specification

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `models` | `Object`[] | Array of fitted models |
| `options` | `Object` | Plot options |

#### Returns

`Object`

Observable Plot specification

***

### aicWeightPlot()

```ts
function aicWeightPlot(models, options?): Object;
```

Generate AIC weight visualization

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `models` | `Object`[] | Array of fitted models |
| `options` | `Object` | Plot options |

#### Returns

`Object`

Observable Plot specification

***

### coefficientComparisonPlot()

```ts
function coefficientComparisonPlot(models, options?): Object;
```

Generate coefficient comparison plot across models

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `models` | `Object`[] | Array of fitted models |
| `options` | `Object` | Plot options |

#### Returns

`Object`

Observable Plot specification

***

### crossValidate()

```ts
function crossValidate(
   modelFactory, 
   X, 
   y, 
   options?): Object;
```

K-fold cross-validation for model selection

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `modelFactory` | `Function` | Function that creates and returns a model |
| `X` | `any`[] | Predictor matrix |
| `y` | `any`[] | Response variable |
| `options` | `Object` | CV options |

#### Returns

`Object`

Cross-validation results

***

### crossValidateModels()

```ts
function crossValidateModels(
   modelFactories, 
   X, 
   y, 
   options?): Object;
```

Compare models using cross-validation

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `modelFactories` | `Function`[] | Array of model factory functions |
| `X` | `any`[] | Predictor matrix |
| `y` | `any`[] | Response variable |
| `options` | `Object` | CV options |

#### Returns

`Object`

CV comparison results

***

### cohensD()

```ts
function cohensD(
   sample1, 
   sample2, 
   options?): number;
```

Cohen's d effect size for two samples
Standardized mean difference

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `sample1` | `number`[] | First sample |
| `sample2` | `number`[] | Second sample |
| `options` | `Object` | {pooled: use pooled SD (default true)} |

#### Returns

`number`

Cohen's d

***

### etaSquared()

```ts
function etaSquared(anovaResult): number;
```

Eta-squared effect size for ANOVA
Proportion of total variance explained by group differences

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `anovaResult` | `Object` | Result from oneWayAnova |

#### Returns

`number`

Eta-squared

***

### omegaSquared()

```ts
function omegaSquared(anovaResult): number;
```

Omega-squared effect size for ANOVA
Less biased estimate than eta-squared

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `anovaResult` | `Object` | Result from oneWayAnova |

#### Returns

`number`

Omega-squared

***

### leveneTest()

```ts
function leveneTest(groups, options?): Object;
```

Levene's test for equality of variances
Tests homogeneity of variance assumption (homoscedasticity)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `groups` | `number`[][] | Array of group samples |
| `options` | `Object` | {center: 'mean'|'median'|'trimmed', trim: trim proportion for trimmed mean (default 0.1)} |

#### Returns

`Object`

{statistic, pValue, df1, df2}

***

### pearsonCorrelation()

```ts
function pearsonCorrelation(x, y): Object;
```

Pearson correlation coefficient with significance test

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number`[] | First variable |
| `y` | `number`[] | Second variable |

#### Returns

`Object`

{r, pValue, df, ci95}

***

### spearmanCorrelation()

```ts
function spearmanCorrelation(x, y): Object;
```

Spearman rank correlation coefficient with significance test

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number`[] | First variable |
| `y` | `number`[] | Second variable |

#### Returns

`Object`

{rho, pValue, df}

***

### fisherExactTest()

```ts
function fisherExactTest(table, options?): Object;
```

Fisher's exact test for 2x2 contingency tables

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `table` | `number`[][] | 2x2 contingency table [[a,b],[c,d]] |
| `options` | `Object` | {alternative: 'two-sided'|'less'|'greater'} |

#### Returns

`Object`

{pValue, oddsRatio, alternative}

***

### bonferroni()

```ts
function bonferroni(pValues, alpha?): Object;
```

Bonferroni correction for multiple testing

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `pValues` | `number`[] | `undefined` | Array of p-values |
| `alpha` | `number` | `0.05` | Family-wise error rate (default 0.05) |

#### Returns

`Object`

{adjustedPValues, rejected, adjustedAlpha}

***

### holmBonferroni()

```ts
function holmBonferroni(pValues, alpha?): Object;
```

Holm-Bonferroni correction for multiple testing
Sequentially rejective Bonferroni procedure (more powerful)

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `pValues` | `number`[] | `undefined` | Array of p-values |
| `alpha` | `number` | `0.05` | Family-wise error rate (default 0.05) |

#### Returns

`Object`

{adjustedPValues, rejected}

***

### fdr()

```ts
function fdr(pValues, alpha?): Object;
```

Benjamini-Hochberg FDR correction
Controls false discovery rate

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `pValues` | `number`[] | `undefined` | Array of p-values |
| `alpha` | `number` | `0.05` | False discovery rate (default 0.05) |

#### Returns

`Object`

{adjustedPValues, rejected, criticalValues}
