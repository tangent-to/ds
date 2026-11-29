---
layout: default
title: Machine Learning
parent: API Reference
nav_order: 2
has_children: true
permalink: /api/machine-learning
---
# ml

## Namespaces

- [criteria](/api/machine-learning/criteria)
- [dbscan](/api/machine-learning/dbscan)
- [distances](/api/machine-learning/distances)
- [ml/explain](/api/machine-learning/ml-explain)
- [hca](/api/machine-learning/hca)
- [hdbscan](/api/machine-learning/hdbscan)
- [interpret](/api/machine-learning/interpret)
- [kmeans](/api/machine-learning/kmeans)
- [loss](/api/machine-learning/loss)
- [metrics](/api/machine-learning/metrics)
- [polynomial](/api/machine-learning/polynomial)
- [preprocessing](/api/machine-learning/preprocessing)
- [silhouette](/api/machine-learning/silhouette)
- [tuning](/api/machine-learning/tuning)
- [utils](/api/machine-learning/utils)
- [validation](/api/machine-learning/validation)

## Classes

### ConsensusCluster

Inherited from `Estimator`: `load()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`, `transform()`.

#### Extends

- `Estimator`

#### Constructors

##### Constructor

```ts
new ConsensusCluster(options?): ConsensusCluster;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `estimators`: `Object`[]; `threshold?`: `number`; `linkage?`: `string`; \} | - |
| `options.estimators` | `Object`[] | Array of clustering estimators |
| `options.threshold?` | `number` | Minimum co-association for same cluster (0-1) |
| `options.linkage?` | `string` | Linkage for final clustering |

#### Accessors

##### nClusters

###### Get Signature

```ts
get nClusters(): number;
```

Get number of clusters (excluding noise)

###### Returns

`number`

##### nNoise

###### Get Signature

```ts
get nNoise(): number;
```

Get number of noise points

###### Returns

`number`

##### agreementScore

###### Get Signature

```ts
get agreementScore(): number;
```

Get overall agreement score
Measures how consistent the input clusterings are

###### Returns

`number`

Score between 0 (no agreement) and 1 (perfect agreement)

#### Methods

##### fit()

```ts
fit(X): ConsensusCluster;
```

Fit consensus clustering

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `any`[] | Data to cluster (raw array or {data, columns}) |

###### Returns

[`ConsensusCluster`](#consensuscluster)

##### getConsensusStrength()

```ts
getConsensusStrength(): number[];
```

Get consensus strength for each sample
Higher values = stronger agreement across models

###### Returns

`number`[]

Strength scores between 0 and 1

##### getClusterStrength()

```ts
getClusterStrength(): Object;
```

Get average consensus strength per cluster

###### Returns

`Object`

{cluster: avgStrength}

##### getEstimatorAgreement()

```ts
getEstimatorAgreement(): object[];
```

Get detailed comparison of input clusterings
Shows how each estimator contributed

###### Returns

`object`[]

##### summary()

```ts
summary(): 
  | {
  fitted: boolean;
  nEstimators: number;
  threshold: number;
  nClusters?: undefined;
  nNoise?: undefined;
  nSamples?: undefined;
  noiseRatio?: undefined;
  overallAgreement?: undefined;
  avgConsensusStrength?: undefined;
  clusterStrengths?: undefined;
}
  | {
  fitted: boolean;
  nEstimators: number;
  threshold: number;
  nClusters: number;
  nNoise: number;
  nSamples: number;
  noiseRatio: number;
  overallAgreement: number;
  avgConsensusStrength: number;
  clusterStrengths: Object;
};
```

Summary statistics

###### Returns

  \| \{
  `fitted`: `boolean`;
  `nEstimators`: `number`;
  `threshold`: `number`;
  `nClusters?`: `undefined`;
  `nNoise?`: `undefined`;
  `nSamples?`: `undefined`;
  `noiseRatio?`: `undefined`;
  `overallAgreement?`: `undefined`;
  `avgConsensusStrength?`: `undefined`;
  `clusterStrengths?`: `undefined`;
\}
  \| \{
  `fitted`: `boolean`;
  `nEstimators`: `number`;
  `threshold`: `number`;
  `nClusters`: `number`;
  `nNoise`: `number`;
  `nSamples`: `number`;
  `noiseRatio`: `number`;
  `overallAgreement`: `number`;
  `avgConsensusStrength`: `number`;
  `clusterStrengths`: `Object`;
\}

##### toJSON()

```ts
toJSON(): object;
```

Serialization (simplified)

###### Returns

`object`

###### \_\_class\_\_

```ts
__class__: string = 'ConsensusCluster';
```

###### threshold

```ts
threshold: number;
```

###### linkage

```ts
linkage: string;
```

###### fitted

```ts
fitted: boolean;
```

###### labels

```ts
labels: any[] | null;
```

###### coAssocMatrix

```ts
coAssocMatrix: any[][] | null;
```

###### nEstimators

```ts
nEstimators: number;
```

##### fromJSON()

```ts
static fromJSON(obj): ConsensusCluster;
```

Basic deserialization. Subclasses should override if they need
to restore learned arrays / matrices.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | `any` | - |

***

### DBSCAN

Inherited from `Estimator`: `load()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `transform()`.

#### Extends

- `Estimator`

#### Constructors

##### Constructor

```ts
new DBSCAN(params?): DBSCAN;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `eps`: `number`; `minSamples`: `number`; \} | { eps, minSamples } |
| `params.eps` | `number` | Maximum distance between two points for neighborhood (default: 0.5) |
| `params.minSamples` | `number` | Minimum number of points to form a dense region (default: 5) |

#### Accessors

##### coreSampleMask

###### Get Signature

```ts
get coreSampleMask(): any[];
```

Get core sample mask (boolean array indicating which samples are core points)

###### Returns

`any`[]

##### components

###### Get Signature

```ts
get components(): any;
```

Get components (core samples) - returns array of core sample data points

###### Returns

`any`

#### Methods

##### fit()

```ts
fit(X, opts?): DBSCAN;
```

Fit the DBSCAN model.

Accepts:
 - numeric input: fit(Xarray, { eps, minSamples })
 - declarative input: fit({ data: tableLike, columns: ['c1','c2'], eps, ... })

Returns this.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix (n samples × p features), or a declarative options object ({ data, columns, eps, ... }). |
| `opts?` | \{ `eps?`: `number`; `minSamples?`: `number`; \} | Optional fitting overrides for the positional numeric form. |
| `opts.eps?` | `number` | Maximum distance between two points for them to be neighbors. |
| `opts.minSamples?` | `number` | Minimum number of points to form a dense region. |

###### Returns

[`DBSCAN`](#dbscan)

The fitted estimator (for chaining).

##### predict()

```ts
predict(X): number[];
```

Predict cluster labels for new data.

Note: DBSCAN doesn't naturally support prediction on new points.
This assigns new points to the cluster of their nearest core point
if within eps distance, otherwise marks as noise (-1).

Accepts:
 - numeric array: predict([[x1,x2], [x1,x2], ...])
 - declarative: predict({ data: tableLike, columns: ['c1','c2'], omit_missing: true })

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix to assign, or a declarative options object ({ data, columns, ... }). |

###### Returns

`number`[]

Predicted cluster labels (cluster id >= 0, or -1 for noise) for each sample.

##### summary()

```ts
summary(): object;
```

Convenience: return summary stats for fitted model

###### Returns

`object`

###### eps

```ts
eps: number;
```

###### minSamples

```ts
minSamples: number;
```

###### nClusters

```ts
nClusters: any;
```

###### nNoise

```ts
nNoise: any;
```

###### nSamples

```ts
nSamples: any;
```

###### nCore

```ts
nCore: any;
```

###### noiseRatio

```ts
noiseRatio: number;
```

###### coreRatio

```ts
coreRatio: number;
```

##### toJSON()

```ts
toJSON(): object;
```

Serialization helper

###### Returns

`object`

###### \_\_class\_\_

```ts
__class__: string = 'DBSCAN';
```

###### params

```ts
params: Object;
```

###### fitted

```ts
fitted: boolean;
```

###### model

```ts
model: Object | null;
```

###### X\_train

```ts
X_train: any;
```

##### fromJSON()

```ts
static fromJSON(obj?): DBSCAN;
```

Basic deserialization. Subclasses should override if they need
to restore learned arrays / matrices.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | \{ \} | - |

***

### DecisionTreeClassifier

Inherited from `Classifier`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Extends

- `Classifier`

#### Constructors

##### Constructor

```ts
new DecisionTreeClassifier(opts?): DecisionTreeClassifier;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `opts` | \{ \} |

#### Accessors

##### featureImportances

###### Get Signature

```ts
get featureImportances(): number[];
```

Get feature importances

###### Returns

`number`[]

#### Methods

##### fit()

```ts
fit(X, y?): DecisionTreeClassifier;
```

Fit the classifier on training data.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | Feature matrix (n samples × p features), or a declarative options object ({ data, X/columns, y, ... }). |
| `y?` | `number`[] \| `string`[] | `null` | Class labels; omitted when using the declarative form. |

###### Returns

[`DecisionTreeClassifier`](#decisiontreeclassifier)

The fitted estimator (for chaining).

##### predict()

```ts
predict(X): number[] | string[];
```

Predict class labels for each sample.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix, or a declarative options object ({ data, X/columns, ... }). |

###### Returns

`number`[] \| `string`[]

Predicted class labels (decoded to original label types).

##### predictProba()

```ts
predictProba(X): any;
```

Predict probabilities - subclasses should override
Ensures model is fitted before prediction

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `X` | `any` |

###### Returns

`any`

##### apply()

```ts
apply(X): number[];
```

Apply tree to X, return leaf indices

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `X` | `any` |

###### Returns

`number`[]

##### decisionPath()

```ts
decisionPath(X): any[][];
```

Return decision path

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `X` | `any` |

###### Returns

`any`[][]

##### getDepth()

```ts
getDepth(): number;
```

Get maximum depth of tree

###### Returns

`number`

##### getNLeaves()

```ts
getNLeaves(): number;
```

Get number of leaves

###### Returns

`number`

##### exportTree()

```ts
exportTree(featureNames?, classNames?): string;
```

Export tree to DOT format

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `featureNames` | `null` | `null` |
| `classNames` | `null` | `null` |

###### Returns

`string`

##### exportText()

```ts
exportText(featureNames?): string;
```

Export tree as ASCII text

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `featureNames` | `null` | `null` |

###### Returns

`string`

***

### DecisionTreeRegressor

Inherited from `Regressor`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Extends

- `Regressor`

#### Constructors

##### Constructor

```ts
new DecisionTreeRegressor(opts?): DecisionTreeRegressor;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `opts` | \{ \} |

#### Accessors

##### featureImportances

###### Get Signature

```ts
get featureImportances(): number[];
```

Get feature importances

###### Returns

`number`[]

#### Methods

##### fit()

```ts
fit(X, y?): DecisionTreeRegressor;
```

Fit the regressor on training data.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | Feature matrix (n samples × p features), or a declarative options object ({ data, X/columns, y, ... }). |
| `y?` | `number`[] | `null` | Continuous target values; omitted when using the declarative form. |

###### Returns

[`DecisionTreeRegressor`](#decisiontreeregressor)

The fitted estimator (for chaining).

##### predict()

```ts
predict(X): number[];
```

Predict continuous target values for each sample.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix, or a declarative options object ({ data, X/columns, ... }). |

###### Returns

`number`[]

Predicted values (mean leaf value for each sample).

##### apply()

```ts
apply(X): number[];
```

Apply tree to X, return leaf indices

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `X` | `any` |

###### Returns

`number`[]

##### decisionPath()

```ts
decisionPath(X): any[][];
```

Return decision path

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `X` | `any` |

###### Returns

`any`[][]

##### getDepth()

```ts
getDepth(): number;
```

Get maximum depth of tree

###### Returns

`number`

##### getNLeaves()

```ts
getNLeaves(): number;
```

Get number of leaves

###### Returns

`number`

##### exportTree()

```ts
exportTree(featureNames?): string;
```

Export tree to DOT format

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `featureNames` | `null` | `null` |

###### Returns

`string`

##### exportText()

```ts
exportText(featureNames?): string;
```

Export tree as ASCII text

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `featureNames` | `null` | `null` |

###### Returns

`string`

***

### GAMRegressor

Generalized additive regression model (Gaussian, identity link), fitted as
mgcv's `gam(y ~ s(x1, bs = "cr", k) + ...)`: same bases, coefficients,
smoothing parameters (GCV or REML), edf, Bayesian covariance Vp and
smooth-term p-values (Wood 2013).

Inherited from `Regressor`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Example

```ts
const gam = new GAMRegressor({ nSplines: 10, smoothMethod: 'REML' });
gam.fit({ data, X: ['x1', 'x2'], y: 'y' });
gam.summary().smoothTerms; // edf, refDf, F, pValue per smooth
```

#### Extends

- `Regressor`

#### Constructors

##### Constructor

```ts
new GAMRegressor(opts?): GAMRegressor;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts?` | \{ `nSplines?`: `number` \| `number`[]; `basis?`: `string` \| `string`[]; `smoothMethod?`: `string` \| `null`; `lambda?`: `number` \| `number`[] \| `null`; `penaltyOrder?`: `number`; `knotPlacement?`: `string`; `linear?`: (`string` \| `number`)[]; `maxIter?`: `number`; \} | - |
| `opts.nSplines?` | `number` \| `number`[] | Basis dimension k of each smooth, mgcv's `k` (default 4; one smooth then has k - 1 coefficients, after centring). One value or one per feature. |
| `opts.basis?` | `string` \| `string`[] | 'cr' (cubic regression spline, default), 'ps' (P-spline) or 'bs' (B-spline), as mgcv's `bs`. |
| `opts.smoothMethod?` | `string` \| `null` | 'GCV' (GCV, UBRE for the binomial: mgcv's "GCV.Cp"), 'REML', or null for unpenalized smooths (mgcv's `fx = TRUE`; default). |
| `opts.lambda?` | `number` \| `number`[] \| `null` | Fixed smoothing parameters, mgcv's `sp` (penalties scaled as mgcv's), one value or one per smooth; overrides smoothMethod. |
| `opts.penaltyOrder?` | `number` | 'ps': difference order; 'bs': derivative order (default 2). |
| `opts.knotPlacement?` | `string` | 'cr' knots: 'quantile' (mgcv's, default) or 'uniform'. |
| `opts.linear?` | (`string` \| `number`)[] | Features entered as linear (parametric) terms, by index or column name, as `y ~ z + s(x)`. |
| `opts.maxIter?` | `number` | Maximum P-IRLS / Newton iterations of a classifier fit (default 100). |

#### Methods

##### fit()

```ts
fit(X, y?): GAMRegressor;
```

Fit the additive regression model on training data, as mgcv's
`gam(y ~ s(x1) + ..., family = gaussian)`.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | Feature matrix (n samples × p features), or a declarative options object ({ data, X/columns, y, ... }). |
| `y?` | `number`[] | `null` | Continuous target values; omitted when using the declarative form. |

###### Returns

[`GAMRegressor`](#gamregressor)

The fitted estimator (for chaining).

##### predict()

```ts
predict(X): number[];
```

Predict continuous target values for each sample.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix, or a declarative options object ({ data, X/columns, ... }). |

###### Returns

`number`[]

Predicted values (one per sample).

##### predictWithInterval()

```ts
predictWithInterval(X, level?): Object[];
```

Predictions with standard errors from the Bayesian covariance Vp (as
mgcv's `predict.gam(se.fit = TRUE)`) and normal confidence bands.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `any`[] | `undefined` | Input data |
| `level` | `number` | `0.95` | Confidence level (default: 0.95) |

###### Returns

`Object`[]

Array of { fitted, se, lower, upper } for each observation

##### summary()

```ts
summary(): Object;
```

Summary as mgcv's summary.gam: parametric coefficients with t tests,
smooth terms with edf, Ref.df, F and p-value, R-sq.(adj), deviance
explained and the scale estimate.

###### Returns

`Object`

{ parametricTerms, smoothTerms, sp, criterion, scale,
  residualStdError, rSquared, adjRSquared, devExplained, edf, residualDf, n, ... }

***

### GAMClassifier

Generalized additive classifier: binomial (logit) for two classes, as
mgcv's `gam(..., family = binomial)`, and mgcv's multinomial logit
`multinom(K - 1)` for more, the first of the sorted classes as reference.
Smoothing parameters by UBRE ('GCV') or Laplace REML; mgcv fits multinom by
REML only, and so does ds.

Inherited from `Classifier`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Extends

- `Classifier`

#### Constructors

##### Constructor

```ts
new GAMClassifier(opts?): GAMClassifier;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts?` | \{ `nSplines?`: `number` \| `number`[]; `basis?`: `string` \| `string`[]; `smoothMethod?`: `string` \| `null`; `lambda?`: `number` \| `number`[] \| `null`; `penaltyOrder?`: `number`; `knotPlacement?`: `string`; `linear?`: (`string` \| `number`)[]; `maxIter?`: `number`; \} | - |
| `opts.nSplines?` | `number` \| `number`[] | Basis dimension k of each smooth, mgcv's `k` (default 4; one smooth then has k - 1 coefficients, after centring). One value or one per feature. |
| `opts.basis?` | `string` \| `string`[] | 'cr' (cubic regression spline, default), 'ps' (P-spline) or 'bs' (B-spline), as mgcv's `bs`. |
| `opts.smoothMethod?` | `string` \| `null` | 'GCV' (GCV, UBRE for the binomial: mgcv's "GCV.Cp"), 'REML', or null for unpenalized smooths (mgcv's `fx = TRUE`; default). |
| `opts.lambda?` | `number` \| `number`[] \| `null` | Fixed smoothing parameters, mgcv's `sp` (penalties scaled as mgcv's), one value or one per smooth; overrides smoothMethod. |
| `opts.penaltyOrder?` | `number` | 'ps': difference order; 'bs': derivative order (default 2). |
| `opts.knotPlacement?` | `string` | 'cr' knots: 'quantile' (mgcv's, default) or 'uniform'. |
| `opts.linear?` | (`string` \| `number`)[] | Features entered as linear (parametric) terms, by index or column name, as `y ~ z + s(x)`. |
| `opts.maxIter?` | `number` | Maximum P-IRLS / Newton iterations of a classifier fit (default 100). |

#### Methods

##### fit()

```ts
fit(X, y?): GAMClassifier;
```

Fit the additive classification model: binomial (logit link) for two
classes, as mgcv's `gam(..., family = binomial)`; for K > 2 classes the
multinomial logit of mgcv's `multinom(K - 1)` with the first class as
reference, every smooth repeated in each of the K - 1 linear predictors.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | Feature matrix (n samples × p features), or a declarative options object ({ data, X/columns, y, ... }). |
| `y?` | `number`[] \| `string`[] | `null` | Class labels; omitted when using the declarative form. |

###### Returns

[`GAMClassifier`](#gamclassifier)

The fitted estimator (for chaining).

##### predictProba()

```ts
predictProba(X): Object[];
```

Class probabilities for each sample.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix, or a declarative options object. |

###### Returns

`Object`[]

One { class: probability } object per sample.

##### predict()

```ts
predict(X): number[] | string[];
```

Predict class labels for each sample.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix, or a declarative options object ({ data, X/columns, ... }). |

###### Returns

`number`[] \| `string`[]

Predicted class labels (the highest-probability class per sample).

##### summary()

```ts
summary(): Object;
```

Summary as mgcv's summary.gam for a binomial (or multinom) fit:
parametric coefficients with z tests, smooth terms with edf, Ref.df,
Chi.sq and p-value, deviance explained, plus training accuracy.

###### Returns

`Object`

{ parametricTerms, smoothTerms, sp, criterion, adjRSquared,
  devExplained, deviance, edf, trainingAccuracy, perClassAccuracy, n, ... }

***

### GaussianProcessRegressor

Gaussian process regression: posterior mean, standard deviation, covariance
and samples, with optional hyperparameter fitting by maximum marginal
likelihood.

Inherited from `Regressor`: `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `transform()`.

#### Example

```ts
const gp = new GaussianProcessRegressor({ kernel: 'rbf', lengthScale: 1, optimize: true });
gp.fit(XTrain, yTrain);
const { mean, std } = gp.predict(XTest, { returnStd: true });
const draws = gp.sample(XTest, 5, 42);
```

#### Extends

- `Regressor`

#### Constructors

##### Constructor

```ts
new GaussianProcessRegressor(opts?): GaussianProcessRegressor;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts?` | \{ `kernel?`: `string` \| [`Kernel`](#kernel); `lengthScale?`: `number`; `variance?`: `number`; `period?`: `number`; `nu?`: `number`; `alpha?`: `number` \| `number`[]; `normalizeY?`: `boolean`; `optimize?`: `boolean`; `nRestarts?`: `number`; `randomState?`: `number`; \} | Options |
| `opts.kernel?` | `string` \| [`Kernel`](#kernel) | Kernel instance, or one of 'rbf' (default), 'periodic', 'rational_quadratic', 'matern', 'constant' |
| `opts.lengthScale?` | `number` | Length scale of a kernel built from a string (default 1) |
| `opts.variance?` | `number` | Signal variance of a kernel built from a string (default 1) |
| `opts.period?` | `number` | Period, 'periodic' kernel (default 1) |
| `opts.nu?` | `number` | Smoothness, 'matern' kernel (default 1.5) |
| `opts.alpha?` | `number` \| `number`[] | Known noise variance added to the diagonal of K (default 1e-10): a scalar, or one value per observation. Never optimized; to estimate the noise, add a `WhiteKernel`. Alias: `noiseLevel`. |
| `opts.normalizeY?` | `boolean` | Standardize y before fitting; outputs are back-transformed (default false). Alias: `normalize_y`. |
| `opts.optimize?` | `boolean` | Fit kernel hyperparameters by maximizing the log marginal likelihood (default false). |
| `opts.nRestarts?` | `number` | Random restarts of the optimizer (default 0) |
| `opts.randomState?` | `number` | Seed for the restarts (default 42) |

#### Methods

##### fit()

```ts
fit(
   X, 
   y?, 
   opts?): GaussianProcessRegressor;
```

Fit the GP to training data

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | Training inputs (n samples × d features), or a declarative spec `{ X, columns, y, data, omit_missing, alpha }` |
| `y?` | `number`[] | `null` | Training targets (n) |
| `opts?` | \{ `alpha?`: `number` \| `number`[]; \} | `{}` | Options |
| `opts.alpha?` | `number` \| `number`[] | `undefined` | Known noise variance, overriding the constructor's: a scalar, or one value per observation. |

###### Returns

[`GaussianProcessRegressor`](#gaussianprocessregressor)

The fitted estimator (for chaining)

##### logMarginalLikelihood()

```ts
logMarginalLikelihood(): number;
```

Log marginal likelihood of the training data under the current
hyperparameters: log p(y|X) = -½ yᵀK⁻¹y - ½ log|K| - n/2 log(2π).
Requires the model to have seen training data (via fit).

###### Returns

`number`

##### predict()

```ts
predict(X, opts?): 
  | number[]
  | {
  mean: number[];
  std?: number[];
  covariance?: number[][];
};
```

Predict at test points

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Test inputs (m samples × d features) |
| `opts?` | \{ `returnStd?`: `boolean`; `returnCov?`: `boolean`; \} | Options |
| `opts.returnStd?` | `boolean` | Return per-point standard deviations |
| `opts.returnCov?` | `boolean` | Return the full posterior covariance |

###### Returns

  \| `number`[]
  \| \{
  `mean`: `number`[];
  `std?`: `number`[];
  `covariance?`: `number`[][];
\}

Predicted means, or an object with mean and std/covariance when requested

##### predictGradient()

```ts
predictGradient(x): object;
```

Predictive mean and standard deviation at one input, with their gradients
with respect to that input (for gradient-based search over inputs).
Stationary kernels only: RBF, Matern, WhiteKernel, ConstantKernel and sums.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number`[] | one input, length d |

###### Returns

`object`

###### mean

```ts
mean: number;
```

###### std

```ts
std: number;
```

###### meanGradient

```ts
meanGradient: number[];
```

###### stdGradient

```ts
stdGradient: number[];
```

##### sample()

```ts
sample(
   X, 
   nSamples?, 
   seed?): any[][];
```

Sample from the posterior distribution

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `any`[] | `undefined` | Test inputs |
| `nSamples` | `number` | `1` | Number of samples |
| `seed?` | `number` | `null` | Random seed for reproducibility |

###### Returns

`any`[][]

Array of samples

##### samplePrior()

```ts
samplePrior(
   X, 
   nSamples?, 
   seed?): any[][];
```

Sample from the prior (unfitted GP)

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `any`[] | `undefined` | Input points |
| `nSamples` | `number` | `1` | Number of samples |
| `seed?` | `number` | `null` | Random seed for reproducibility |

###### Returns

`any`[][]

Array of samples

##### toJSON()

```ts
toJSON(): Object;
```

Serialize the kernel, settings and fitted state.

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(json): GaussianProcessRegressor;
```

Rebuild a regressor from `toJSON()` output.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `json` | `Object` | - |

***

### GradientBoostingRegressor

Gradient boosting for regression (squared-error loss)

Inherited from `Regressor`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Example

```ts
const gbr = new GradientBoostingRegressor({ nEstimators: 200, learningRate: 0.05 });
gbr.fit(X, y);
const predictions = gbr.predict(Xnew);
```

#### Extends

- `Regressor`

#### Constructors

##### Constructor

```ts
new GradientBoostingRegressor(opts?): GradientBoostingRegressor;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `opts` | \{ \} |

#### Accessors

##### featureImportances

###### Get Signature

```ts
get featureImportances(): any[] | null;
```

###### Returns

`any`[] \| `null`

##### lossHistory

###### Get Signature

```ts
get lossHistory(): any[];
```

Per-stage training loss (MSE)

###### Returns

`any`[]

#### Methods

##### fit()

```ts
fit(X, y?): GradientBoostingRegressor;
```

Fit the regressor on training data.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `number`[][] | `undefined` | Feature matrix (n samples × p features) |
| `y?` | `number`[] | `null` | Target values |

###### Returns

[`GradientBoostingRegressor`](#gradientboostingregressor)

The fitted estimator (for chaining)

##### predict()

```ts
predict(X): number[];
```

Predict target values for samples in X.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Feature matrix (n samples × p features) |

###### Returns

`number`[]

Predicted target values

***

### GradientBoostingClassifier

Gradient boosting for classification (logistic / multinomial deviance)

Inherited from `Classifier`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Example

```ts
const gbc = new GradientBoostingClassifier({ nEstimators: 100 });
gbc.fit({ X: ['bill_length', 'bill_depth'], y: 'species', data });
const labels = gbc.predict({ data: newData });
```

#### Extends

- `Classifier`

#### Constructors

##### Constructor

```ts
new GradientBoostingClassifier(opts?): GradientBoostingClassifier;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `opts` | \{ \} |

#### Accessors

##### featureImportances

###### Get Signature

```ts
get featureImportances(): any[] | null;
```

###### Returns

`any`[] \| `null`

##### lossHistory

###### Get Signature

```ts
get lossHistory(): any[];
```

Per-stage training loss (deviance)

###### Returns

`any`[]

#### Methods

##### fit()

```ts
fit(X, y?): GradientBoostingClassifier;
```

Fit the classifier on training data.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `number`[][] | `undefined` | Feature matrix (n samples × p features) |
| `y?` | `number`[] \| `string`[] | `null` | Class labels |

###### Returns

[`GradientBoostingClassifier`](#gradientboostingclassifier)

The fitted estimator (for chaining)

##### predict()

```ts
predict(X): number[] | string[];
```

Predict class labels for samples in X.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Feature matrix (n samples × p features) |

###### Returns

`number`[] \| `string`[]

Predicted class labels

##### predictProba()

```ts
predictProba(X): Object[];
```

Predict class probabilities

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `X` | `any` |

###### Returns

`Object`[]

One object per row keyed by class label

***

### HCA

Inherited from `Estimator`: `load()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`, `transform()`.

#### Extends

- `Estimator`

#### Constructors

##### Constructor

```ts
new HCA(params?): HCA;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `params` | \{ \} |

#### Methods

##### fit()

```ts
fit(X, opts?): HCA;
```

Fit the hierarchical clustering model.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix (n observations × p features), or a declarative options object ({ data, columns/X, ... }). |
| `opts?` | \{ `linkage?`: `string`; `omit_missing?`: `boolean`; `k?`: `number`; \} | Optional fitting overrides. |
| `opts.linkage?` | `string` | Linkage method (e.g. 'average', 'single', 'complete'). |
| `opts.omit_missing?` | `boolean` | Whether to drop rows with missing values. |
| `opts.k?` | `number` | Optional number of clusters to cut the dendrogram into after fitting. |

###### Returns

[`HCA`](#hca)

The fitted estimator (for chaining).

##### cut()

```ts
cut(k): number[];
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `k` | `any` |

###### Returns

`number`[]

##### cutHeight()

```ts
cutHeight(height): number[];
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `height` | `any` |

###### Returns

`number`[]

##### summary()

```ts
summary(): object;
```

###### Returns

`object`

###### linkage

```ts
linkage: any;
```

###### n

```ts
n: any;
```

###### merges

```ts
merges: any = dendrogram.length;
```

###### maxDistance

```ts
maxDistance: any;
```

##### toJSON()

```ts
toJSON(): object;
```

Serialize minimal model metadata.
Subclasses may override to include learned parameters.

###### Returns

`object`

###### \_\_class\_\_

```ts
__class__: string = 'HCA';
```

###### params

```ts
params: Object;
```

###### fitted

```ts
fitted: boolean;
```

###### model

```ts
model: 
  | {
  omit_missing: boolean;
}
  | null;
```

###### labels

```ts
labels: number[] | null;
```

##### fromJSON()

```ts
static fromJSON(obj?): HCA;
```

Basic deserialization. Subclasses should override if they need
to restore learned arrays / matrices.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | \{ \} | - |

***

### HDBSCAN

Hierarchical density-based clustering, matching scikit-learn's
`sklearn.cluster.HDBSCAN` (1.3): same labels, same membership
probabilities, same single-linkage and condensed trees.

Points are linked by mutual reachability distance (the larger of the two
core distances and the distance itself); clusters are the most stable
branches of the resulting hierarchy. Noise is labelled -1. Memory and time
grow as n².

```js
const model = new HDBSCAN({ minClusterSize: 10 });
model.fit({ data: penguins, columns: ['bill_length_mm', 'flipper_length_mm'] });
model.labels;        // cluster per row, -1 for noise
model.probabilities; // strength of each row's membership, in [0, 1]
```

After `fit`: `labels`, `probabilities`, `nClusters`, `nNoise`,
`coreDistances`, `singleLinkageTree` (rows `{ left, right, distance, size }`,
scipy linkage order), `condensedTree` (rows `{ parent, child, lambdaVal,
childSize }`), `stabilities` (`{ clusterId, node, stability }` per cluster).
The `plot.plotHDBSCAN*` helpers take the fitted estimator.

Inherited from `Estimator`: `load()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `getParams()`, `save()`, `predict()`, `transform()`.

#### Extends

- `Estimator`

#### Constructors

##### Constructor

```ts
new HDBSCAN(params?): HDBSCAN;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params?` | \{ `minClusterSize?`: `number`; `minSamples?`: `number` \| `null`; `metric?`: `string`; `alpha?`: `number`; `clusterSelectionMethod?`: `string`; `clusterSelectionEpsilon?`: `number`; `allowSingleCluster?`: `boolean`; `maxClusterSize?`: `number` \| `null`; \} | - |
| `params.minClusterSize?` | `number` | Smallest group counted as a cluster. |
| `params.minSamples?` | `number` \| `null` | Neighbours defining a point's core distance, the point itself included; null means `minClusterSize`. |
| `params.metric?` | `string` | 'euclidean', 'manhattan' or 'chebyshev'. |
| `params.alpha?` | `number` | Distances are divided by alpha in the mutual reachability. |
| `params.clusterSelectionMethod?` | `string` | 'eom' (excess of mass) or 'leaf'. |
| `params.clusterSelectionEpsilon?` | `number` | Clusters split below this distance are merged. |
| `params.allowSingleCluster?` | `boolean` | Whether all points may form one cluster. |
| `params.maxClusterSize?` | `number` \| `null` | Largest cluster 'eom' may select (null: no limit). |

#### Methods

##### setParams()

```ts
setParams(params?): HDBSCAN;
```

Change options; they are checked as in the constructor and apply to the next `fit`.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | `Object` | Options to change. |

###### Returns

[`HDBSCAN`](#hdbscan)

The estimator.

##### fit()

```ts
fit(X): HDBSCAN;
```

Fit the model.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Numeric rows (n samples × p features), an array of records, or a declarative `{ data, columns, omit_missing }` object (rows with missing values in `columns` are dropped by default). |

###### Returns

[`HDBSCAN`](#hdbscan)

The fitted estimator.

##### fitPredict()

```ts
fitPredict(X): number[];
```

Fit the model and return its labels.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data, as for `fit`. |

###### Returns

`number`[]

Cluster labels, -1 for noise.

##### summary()

```ts
summary(): Object;
```

Summary of the fitted model.

###### Returns

`Object`

Options, cluster and noise counts, and cluster sizes.

##### toJSON()

```ts
toJSON(): Object;
```

Serialize the estimator (options and fitted results) to plain JSON.

###### Returns

`Object`

JSON-safe object; restore it with `HDBSCAN.fromJSON`.

##### fromJSON()

```ts
static fromJSON(obj?): HDBSCAN;
```

Restore an estimator saved with `toJSON`.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | `Object` | Output of `toJSON` (or its JSON text, parsed). |

###### Returns

[`HDBSCAN`](#hdbscan)

The restored estimator.

***

### KMeans

Inherited from `Estimator`: `load()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `transform()`.

#### Extends

- `Estimator`

#### Constructors

##### Constructor

```ts
new KMeans(params?): KMeans;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | `Object` | { k, maxIter, tol, seed } |

#### Methods

##### fit()

```ts
fit(X, opts?): KMeans;
```

Fit the KMeans model.

Accepts:
 - numeric input: fit(Xarray, { k, maxIter, tol, seed })
 - declarative input: fit({ data: tableLike, columns: ['c1','c2'], k, ... })

Returns this.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix (n samples × p features), or a declarative options object ({ data, columns, k, ... }). |
| `opts?` | \{ `k?`: `number`; `maxIter?`: `number`; `tol?`: `number`; `seed?`: `number` \| `null`; \} | Optional fitting overrides for the positional numeric form. |
| `opts.k?` | `number` | Number of clusters. |
| `opts.maxIter?` | `number` | Maximum number of iterations. |
| `opts.tol?` | `number` | Convergence tolerance. |
| `opts.seed?` | `number` \| `null` | Random seed for centroid initialization. |

###### Returns

[`KMeans`](#kmeans)

The fitted estimator (for chaining).

##### predict()

```ts
predict(X): number[];
```

Predict cluster labels for new data.

Accepts:
 - numeric array: predict([[x1,x2], [x1,x2], ...])
 - declarative: predict({ data: tableLike, columns: ['c1','c2'], omit_missing: true })

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix to assign, or a declarative options object ({ data, columns, ... }). |

###### Returns

`number`[]

Predicted cluster labels (one integer index per sample).

##### silhouetteScore()

```ts
silhouetteScore(X, labels?): number;
```

Compute silhouette score for given X and labels (or use fitted labels if omitted).

Accepts:
 - numeric X array, and optional labels array
 - declarative object { data, columns } will be prepared

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `X` | `any` | `undefined` |
| `labels` | `null` | `null` |

###### Returns

`number`

##### summary()

```ts
summary(): object;
```

Convenience: return summary stats for fitted model

###### Returns

`object`

###### k

```ts
k: any;
```

###### iterations

```ts
iterations: any;
```

###### inertia

```ts
inertia: any;
```

###### converged

```ts
converged: any;
```

###### centroids

```ts
centroids: any;
```

##### toJSON()

```ts
toJSON(): object;
```

Serialization helper

###### Returns

`object`

###### \_\_class\_\_

```ts
__class__: string = 'KMeans';
```

###### params

```ts
params: Object;
```

###### fitted

```ts
fitted: boolean;
```

###### model

```ts
model: Object | null;
```

##### fromJSON()

```ts
static fromJSON(obj?): KMeans;
```

Basic deserialization. Subclasses should override if they need
to restore learned arrays / matrices.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | \{ \} | - |

***

### KNNClassifier

Inherited from `Classifier`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Extends

- `Classifier`

#### Constructors

##### Constructor

```ts
new KNNClassifier(opts?): KNNClassifier;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `opts` | \{ \} |

#### Methods

##### fit()

```ts
fit(X, y?): KNNClassifier;
```

Fit the classifier by storing the training data.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `number`[][] | `undefined` | Feature matrix (n samples × p features) |
| `y?` | `number`[] \| `string`[] | `null` | Class labels |

###### Returns

[`KNNClassifier`](#knnclassifier)

The fitted estimator (for chaining)

##### predict()

```ts
predict(X, options?): number[] | string[];
```

Predict class labels for samples in X by majority (weighted) vote.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Feature matrix (n samples × p features) |
| `options?` | \{ `decode?`: `boolean`; \} | Prediction options |
| `options.decode?` | `boolean` | Decode numeric predictions back to original labels (defaults to true when a label encoder is present) |

###### Returns

`number`[] \| `string`[]

Predicted class labels

##### predictProba()

```ts
predictProba(X, __namedParameters?): object[];
```

Predict probabilities - subclasses should override
Ensures model is fitted before prediction

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `X` | `any` |
| `__namedParameters` | \{ `decode?`: `boolean`; \} |
| `__namedParameters.decode?` | `boolean` |

###### Returns

`object`[]

##### radiusNeighbors()

```ts
radiusNeighbors(X, radius): any[][];
```

Find neighbors within a given radius

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[] | Query points |
| `radius` | `number` | Radius within which to find neighbors |

###### Returns

`any`[][]

Indices of neighbors for each query point

##### kneighbors()

```ts
kneighbors(X, nNeighbors?): Object;
```

Find K nearest neighbors

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `any`[] | `undefined` | Query points |
| `nNeighbors` | `number` | `null` | Number of neighbors (default: this.k) |

###### Returns

`Object`

{distances, indices}

***

### KNNRegressor

Inherited from `Regressor`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Extends

- `Regressor`

#### Constructors

##### Constructor

```ts
new KNNRegressor(opts?): KNNRegressor;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `opts` | \{ \} |

#### Methods

##### fit()

```ts
fit(X, y?): KNNRegressor;
```

Fit the regressor by storing the training data.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `number`[][] | `undefined` | Feature matrix (n samples × p features) |
| `y?` | `number`[] | `null` | Target values |

###### Returns

[`KNNRegressor`](#knnregressor)

The fitted estimator (for chaining)

##### predict()

```ts
predict(X): number[];
```

Predict target values for samples in X by (weighted) neighbor averaging.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Feature matrix (n samples × p features) |

###### Returns

`number`[]

Predicted target values

##### radiusNeighbors()

```ts
radiusNeighbors(X, radius): any[][];
```

Find neighbors within a given radius

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[] | Query points |
| `radius` | `number` | Radius within which to find neighbors |

###### Returns

`any`[][]

Indices of neighbors for each query point

##### kneighbors()

```ts
kneighbors(X, nNeighbors?): Object;
```

Find K nearest neighbors

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `any`[] | `undefined` | Query points |
| `nNeighbors` | `number` | `null` | Number of neighbors (default: this.k) |

###### Returns

`Object`

{distances, indices}

***

### MLPRegressor

Inherited from `Regressor`: `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `transform()`.

#### Extends

- `Regressor`

#### Constructors

##### Constructor

```ts
new MLPRegressor(params?): MLPRegressor;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params?` | \{ `layerSizes?`: `number`[] \| `null`; `activation?`: `string`; `optimizer?`: `"adam"` \| `"sgd"` \| `"momentum"` \| `"rmsprop"` \| `"lbfgs"`; `learningRate?`: `number`; `epochs?`: `number`; `batchSize?`: `number`; `dropout?`: `number`; `normalizeY?`: `boolean`; `seed?`: `number` \| `null`; `verbose?`: `boolean`; \} | - |
| `params.layerSizes?` | `number`[] \| `null` | `[inputs, ...hidden, outputs]`; by default one hidden layer of `max(4, 2 · inputs)` units and one output |
| `params.activation?` | `string` | of the hidden layers |
| `params.optimizer?` | `"adam"` \| `"sgd"` \| `"momentum"` \| `"rmsprop"` \| `"lbfgs"` | - |
| `params.learningRate?` | `number` | - |
| `params.epochs?` | `number` | iterations, for L-BFGS |
| `params.batchSize?` | `number` | - |
| `params.dropout?` | `number` | rate, applied after each hidden layer |
| `params.normalizeY?` | `boolean` | standardize the targets for training |
| `params.seed?` | `number` \| `null` | for initialization, shuffles and masks |
| `params.verbose?` | `boolean` | - |

#### Methods

##### fit()

```ts
fit(
   X, 
   y?, 
   opts?): MLPRegressor;
```

Fit on `(X, y)`, or on a declarative spec `{ X, columns, y, data, omit_missing }`.

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `X` | `any` | `undefined` |
| `y` | `null` | `null` |
| `opts` | \{ \} | `{}` |

###### Returns

[`MLPRegressor`](#mlpregressor)

##### predict()

```ts
predict(X, options): any;
```

Predict: a flat array for one output, rows otherwise. With
`{ samples: k }` and a dropout rate, Monte Carlo dropout's
`{ mean, std, epistemic, aleatoric }`.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `X` | `any` |
| `options` | `any` |

###### Returns

`any`

##### predictGradient()

```ts
predictGradient(x): any;
```

d prediction / d x at one row, on the target scale.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `x` | `any` |

###### Returns

`any`

##### evaluate()

```ts
evaluate(X, y): number;
```

Mean squared error on the target scale.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `X` | `any` |
| `y` | `any` |

###### Returns

`number`

##### summary()

```ts
summary(): object;
```

###### Returns

`object`

###### epochs

```ts
epochs: any;
```

###### layerSizes

```ts
layerSizes: number[] | null;
```

###### finalLoss

```ts
finalLoss: any;
```

###### initialLoss

```ts
initialLoss: any;
```

###### losses

```ts
losses: any = loss;
```

###### stopped

```ts
stopped: any;
```

###### network

```ts
network: any;
```

##### toJSON()

```ts
toJSON(): object;
```

Serialize minimal model metadata.
Subclasses may override to include learned parameters.

###### Returns

`object`

###### \_\_class\_\_

```ts
__class__: string = 'MLPRegressor';
```

###### params

```ts
params: Object;
```

###### fitted

```ts
fitted: boolean;
```

###### model

```ts
model: any;
```

###### history

```ts
history: any;
```

##### fromJSON()

```ts
static fromJSON(obj?): MLPRegressor;
```

Basic deserialization. Subclasses should override if they need
to restore learned arrays / matrices.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | \{ \} | - |

***

### PolynomialRegressor

Inherited from `Regressor`: `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `transform()`.

#### Extends

- `Regressor`

#### Constructors

##### Constructor

```ts
new PolynomialRegressor(params?): PolynomialRegressor;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `params` | \{ \} |

#### Methods

##### fit()

```ts
fit(
   X, 
   y?, 
   opts?): PolynomialRegressor;
```

Fit the polynomial regression model on training data.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | Feature matrix (n samples × p features), or a declarative options object ({ data, X/columns, y, ... }). |
| `y?` | `number`[] | `null` | Continuous target values; omitted when using the declarative form. |
| `opts?` | \{ `degree?`: `number`; `intercept?`: `boolean`; `omit_missing?`: `boolean`; \} | `{}` | Optional fitting overrides. |
| `opts.degree?` | `number` | `undefined` | Polynomial degree. |
| `opts.intercept?` | `boolean` | `undefined` | Whether to include an intercept term. |
| `opts.omit_missing?` | `boolean` | `undefined` | Whether to drop rows with missing values (declarative form). |

###### Returns

[`PolynomialRegressor`](#polynomialregressor)

The fitted estimator (for chaining).

##### predict()

```ts
predict(X, options?): number[];
```

Predict continuous target values for each sample.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix, or a declarative options object ({ data, X/columns, ... }). |
| `options?` | \{ `intercept?`: `boolean`; \} | Optional prediction overrides. |
| `options.intercept?` | `boolean` | Whether to include the intercept term; defaults to the value used at fit time. |

###### Returns

`number`[]

Predicted values (one per sample).

##### summary()

```ts
summary(): object;
```

###### Returns

`object`

##### toJSON()

```ts
toJSON(): object;
```

Serialize minimal model metadata.
Subclasses may override to include learned parameters.

###### Returns

`object`

###### \_\_class\_\_

```ts
__class__: string = 'PolynomialRegressor';
```

###### params

```ts
params: Object;
```

###### fitted

```ts
fitted: boolean;
```

###### model

```ts
model: Object | null;
```

###### coefficients

```ts
coefficients: any;
```

##### fromJSON()

```ts
static fromJSON(obj?): PolynomialRegressor;
```

Basic deserialization. Subclasses should override if they need
to restore learned arrays / matrices.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | \{ \} | - |

***

### RandomForestClassifier

Inherited from `Classifier`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Extends

- `Classifier`

#### Constructors

##### Constructor

```ts
new RandomForestClassifier(opts?): RandomForestClassifier;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `opts` | \{ \} |

#### Accessors

##### featureImportances

###### Get Signature

```ts
get featureImportances(): any[] | number[] | null;
```

Get feature importances (MDI - Mean Decrease in Impurity)

###### Returns

`any`[] \| `number`[] \| `null`

##### oobScore

###### Get Signature

```ts
get oobScore(): number | null;
```

Get out-of-bag score (accuracy for classification)

###### Returns

`number` \| `null`

#### Methods

##### fit()

```ts
fit(
   X, 
   y?, 
   sampleWeight?): RandomForestClassifier;
```

Fit the classifier on training data.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `number`[][] | `undefined` | Feature matrix (n samples × p features) |
| `y?` | `number`[] \| `string`[] | `null` | Class labels |
| `sampleWeight?` | `number`[] \| `null` | `null` | Optional per-sample weights |

###### Returns

[`RandomForestClassifier`](#randomforestclassifier)

The fitted estimator (for chaining)

##### predict()

```ts
predict(X): number[] | string[];
```

Predict class labels for samples in X.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Feature matrix (n samples × p features) |

###### Returns

`number`[] \| `string`[]

Predicted class labels

##### predictProba()

```ts
predictProba(X): object[];
```

Predict probabilities - subclasses should override
Ensures model is fitted before prediction

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `X` | `any` |

###### Returns

`object`[]

##### apply()

```ts
apply(X): any[][];
```

Apply trees in forest to X, return leaf indices

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `X` | `any` |

###### Returns

`any`[][]

##### decisionPath()

```ts
decisionPath(X): any[][][];
```

Return decision path through the forest

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `X` | `any` |

###### Returns

`any`[][][]

***

### RandomForestRegressor

Inherited from `Regressor`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Extends

- `Regressor`

#### Constructors

##### Constructor

```ts
new RandomForestRegressor(opts?): RandomForestRegressor;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `opts` | \{ \} |

#### Accessors

##### featureImportances

###### Get Signature

```ts
get featureImportances(): any[] | number[] | null;
```

Get feature importances (MDI - Mean Decrease in Impurity)

###### Returns

`any`[] \| `number`[] \| `null`

##### oobScore

###### Get Signature

```ts
get oobScore(): number | null;
```

Get out-of-bag score (R^2 score for regression)

###### Returns

`number` \| `null`

#### Methods

##### fit()

```ts
fit(
   X, 
   y?, 
   sampleWeight?): RandomForestRegressor;
```

Fit the regressor on training data.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `number`[][] | `undefined` | Feature matrix (n samples × p features) |
| `y?` | `number`[] | `null` | Target values |
| `sampleWeight?` | `number`[] \| `null` | `null` | Optional per-sample weights |

###### Returns

[`RandomForestRegressor`](#randomforestregressor)

The fitted estimator (for chaining)

##### predict()

```ts
predict(X): number[];
```

Predict target values for samples in X.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Feature matrix (n samples × p features) |

###### Returns

`number`[]

Predicted target values

##### apply()

```ts
apply(X): any[][];
```

Apply trees in forest to X, return leaf indices

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `X` | `any` |

###### Returns

`any`[][]

##### decisionPath()

```ts
decisionPath(X): any[][][];
```

Return decision path through the forest

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `X` | `any` |

###### Returns

`any`[][][]

***

### SimpleImputer

Simple imputation strategies for missing values
Compatible with sklearn.impute.SimpleImputer

#### Example

```ts
const imputer = new SimpleImputer({ strategy: 'mean' });
imputer.fit(X_train);
const X_filled = imputer.transform(X_test);
```

#### Constructors

##### Constructor

```ts
new SimpleImputer(options?): SimpleImputer;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `strategy`: `string`; `fill_value`: `string` \| `number`; `copy`: `boolean`; \} | - |
| `options.strategy` | `string` | 'mean', 'median', 'most_frequent', or 'constant' (default: 'mean') |
| `options.fill_value` | `string` \| `number` | Value to use for 'constant' strategy |
| `options.copy` | `boolean` | If true, create copy of X (default: true) |

#### Methods

##### fit()

```ts
fit(X): SimpleImputer;
```

Fit the imputer on training data

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Training data, table object, or {data, columns, group} format |

###### Returns

[`SimpleImputer`](#simpleimputer)

this

##### transform()

```ts
transform(X): number[][] | Object[];
```

Transform data by filling missing values

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data to transform, table object, or {data, columns, group} format |

###### Returns

`number`[][] \| `Object`[]

Transformed data (array if input was table)

##### fit\_transform()

```ts
fit_transform(X): number[][];
```

Fit and transform in one step

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data to fit and transform |

###### Returns

`number`[][]

Transformed data

***

### KNNImputer

Imputation using k-Nearest Neighbors
Compatible with sklearn.impute.KNNImputer

Missing values are imputed using the mean value from the k nearest
neighbors found in the training set.

#### Example

```ts
const imputer = new KNNImputer({ n_neighbors: 5 });
imputer.fit(X_train);
const X_filled = imputer.transform(X_test);
```

#### Constructors

##### Constructor

```ts
new KNNImputer(options?): KNNImputer;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `n_neighbors`: `number`; `weights`: `string`; `metric`: `Function`; `copy`: `boolean`; \} | - |
| `options.n_neighbors` | `number` | Number of neighbors to use (default: 5) |
| `options.weights` | `string` | 'uniform' or 'distance' (default: 'uniform') |
| `options.metric` | `Function` | Distance function (default: euclidean) |
| `options.copy` | `boolean` | If true, create copy of X (default: true) |

#### Methods

##### fit()

```ts
fit(X): KNNImputer;
```

Fit the imputer on training data

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Training data, table object, or {data, columns} format |

###### Returns

[`KNNImputer`](#knnimputer)

this

##### transform()

```ts
transform(X, exclude_indices?): number[][] | Object[];
```

Transform data by filling missing values using KNN

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | Data to transform, table object, or {data, columns} format |
| `exclude_indices` | `number`[] | `[]` | Row indices to exclude from neighbors (for fit_transform) |

###### Returns

`number`[][] \| `Object`[]

Transformed data (array if input was table)

##### fit\_transform()

```ts
fit_transform(X): number[][] | Object[];
```

Fit and transform in one step

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data to fit and transform |

###### Returns

`number`[][] \| `Object`[]

Transformed data

***

### IterativeImputer

Multivariate imputation using chained equations (MICE algorithm)
Compatible with sklearn.impute.IterativeImputer

Models each feature with missing values as a function of other features,
and uses that estimate for imputation. It does so in an iterated round-robin
fashion: at each step, a feature column is designated as output y and the other
feature columns are treated as inputs X. A regressor is fit on (X, y) for known
values and used to predict missing values of y.

#### Example

```ts
const imputer = new IterativeImputer({ max_iter: 10 });
imputer.fit(X_train);
const X_filled = imputer.transform(X_test);
```

#### Constructors

##### Constructor

```ts
new IterativeImputer(options?): IterativeImputer;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `initial_strategy`: `string`; `max_iter`: `number`; `tol`: `number`; `min_value`: `number`; `max_value`: `number`; `verbose`: `boolean`; `copy`: `boolean`; \} | - |
| `options.initial_strategy` | `string` | Initial imputation strategy (default: 'mean') |
| `options.max_iter` | `number` | Maximum number of imputation rounds (default: 10) |
| `options.tol` | `number` | Tolerance for convergence (default: 1e-3) |
| `options.min_value` | `number` | Minimum possible imputed value (default: -Infinity) |
| `options.max_value` | `number` | Maximum possible imputed value (default: Infinity) |
| `options.verbose` | `boolean` | Print progress (default: false) |
| `options.copy` | `boolean` | If true, create copy of X (default: true) |

#### Methods

##### fit()

```ts
fit(X): IterativeImputer;
```

Fit the imputer on training data

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Training data, table object, or {data, columns} format |

###### Returns

[`IterativeImputer`](#iterativeimputer)

this

##### transform()

```ts
transform(X): number[][] | Object[];
```

Transform data by filling missing values using MICE

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data to transform, table object, or {data, columns} format |

###### Returns

`number`[][] \| `Object`[]

Transformed data (array if input was table)

##### fit\_transform()

```ts
fit_transform(X): number[][];
```

Fit and transform in one step

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data to fit and transform |

###### Returns

`number`[][]

Transformed data

***

### Kernel

Abstract base class for GP kernels

#### Extended by

- [`RBF`](#rbf)
- [`Periodic`](#periodic)
- [`RationalQuadratic`](#rationalquadratic)
- [`ConstantKernel`](#constantkernel)
- [`SumKernel`](#sumkernel)
- [`Matern`](#matern)
- [`DotProduct`](#dotproduct)
- [`WhiteKernel`](#whitekernel)

#### Constructors

##### Constructor

```ts
new Kernel(): Kernel;
```

#### Methods

##### compute()

```ts
compute(_x1, _x2): number;
```

Compute covariance between two points

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `_x1` | `any` |
| `_x2` | `any` |

###### Returns

`number`

Covariance value

##### call()

```ts
call(X1, X2?): Matrix;
```

Compute covariance matrix between sets of points

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X1` | `any` | `undefined` | First set of points (n1 x d) |
| `X2?` | `any` | `null` | Second set of points (n2 x d). If omitted, computes K(X1, X1) |

###### Returns

`Matrix`

Covariance matrix (n1 x n2)

##### getParams()

```ts
getParams(): Object;
```

Get kernel hyperparameters

###### Returns

`Object`

Hyperparameters

##### setParams()

```ts
setParams(_params): void;
```

Set kernel hyperparameters

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `_params` | `any` |

###### Returns

`void`

##### clone()

```ts
clone(): Kernel;
```

Clone the kernel with the same parameters

###### Returns

[`Kernel`](#kernel)

New kernel instance

***

### ConstantKernel

Abstract base class for GP kernels

Inherited from `Kernel`: `call()`, `clone()`.

#### Extends

- [`Kernel`](#kernel)

#### Constructors

##### Constructor

```ts
new ConstantKernel(valueOrOpts?): ConstantKernel;
```

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `valueOrOpts` | `number` \| `Object` | `1.0` | Constant value or options object |

#### Methods

##### compute()

```ts
compute(): any;
```

Compute covariance between two points

###### Returns

`any`

Covariance value

##### getParams()

```ts
getParams(): object;
```

Get kernel hyperparameters

###### Returns

`object`

Hyperparameters

###### value

```ts
value: any;
```

##### setParams()

```ts
setParams(params): void;
```

Set kernel hyperparameters

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `value`: `any`; `amplitude`: `any`; \} | New parameters |
| `params.value` | `any` | - |
| `params.amplitude` | `any` | - |

###### Returns

`void`

***

### DotProduct

Abstract base class for GP kernels

Inherited from `Kernel`: `call()`, `clone()`.

#### Extends

- [`Kernel`](#kernel)

#### Constructors

##### Constructor

```ts
new DotProduct(sigma0OrOpts?): DotProduct;
```

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `sigma0OrOpts` | `number` \| `Object` | `1.0` | Inhomogeneity term, or `{ sigma0 }`. |

###### Returns

[`DotProduct`](#dotproduct)

###### Example

```ts
new DotProduct(1.0)
new DotProduct({ sigma0: 1.0 })
```

#### Methods

##### compute()

```ts
compute(x1, x2): number;
```

Compute covariance between two points

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x1` | `any` | First point |
| `x2` | `any` | Second point |

###### Returns

`number`

Covariance value

##### getParams()

```ts
getParams(): object;
```

Get kernel hyperparameters

###### Returns

`object`

Hyperparameters

###### sigma0

```ts
sigma0: any;
```

##### setParams()

```ts
setParams(params?): void;
```

Set kernel hyperparameters

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ \} | New parameters |

###### Returns

`void`

***

### Matern

Abstract base class for GP kernels

Inherited from `Kernel`: `call()`, `clone()`.

#### Extends

- [`Kernel`](#kernel)

#### Constructors

##### Constructor

```ts
new Matern(
   lengthScaleOrOpts?, 
   nu?, 
   variance?): Matern;
```

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `lengthScaleOrOpts?` | `number` \| `Object` \| `number`[] | `1.0` | a length scale, one per input dimension (ARD), or an options object |
| `nu?` | `number` | `1.5` | - |
| `variance?` | `number` | `1.0` | - |

#### Methods

##### compute()

```ts
compute(x1, x2): any;
```

Compute covariance between two points

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x1` | `any` | First point |
| `x2` | `any` | Second point |

###### Returns

`any`

Covariance value

##### getParams()

```ts
getParams(): object;
```

Get kernel hyperparameters

###### Returns

`object`

Hyperparameters

###### lengthScale

```ts
lengthScale: any;
```

###### nu

```ts
nu: any;
```

###### variance

```ts
variance: any;
```

##### setParams()

```ts
setParams(params): void;
```

Set kernel hyperparameters

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `lengthScale`: `any`; `nu`: `any`; `variance`: `any`; `amplitude`: `any`; \} | New parameters |
| `params.lengthScale` | `any` | - |
| `params.nu` | `any` | - |
| `params.variance` | `any` | - |
| `params.amplitude` | `any` | - |

###### Returns

`void`

***

### Periodic

Abstract base class for GP kernels

Inherited from `Kernel`: `call()`, `clone()`.

#### Extends

- [`Kernel`](#kernel)

#### Constructors

##### Constructor

```ts
new Periodic(
   lengthScale?, 
   period?, 
   variance?): Periodic;
```

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `lengthScale` | `number` | `1.0` | Length scale (default: 1.0) |
| `period` | `number` | `1.0` | Period length (default: 1.0) |
| `variance` | `number` | `1.0` | Signal variance (default: 1.0) |

#### Methods

##### compute()

```ts
compute(x1, x2): number;
```

Compute covariance between two points

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x1` | `any` | First point |
| `x2` | `any` | Second point |

###### Returns

`number`

Covariance value

##### getParams()

```ts
getParams(): object;
```

Get kernel hyperparameters

###### Returns

`object`

Hyperparameters

###### lengthScale

```ts
lengthScale: number;
```

###### period

```ts
period: number;
```

###### variance

```ts
variance: number;
```

##### setParams()

```ts
setParams(params): void;
```

Set kernel hyperparameters

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `lengthScale`: `any`; `period`: `any`; `variance`: `any`; \} | New parameters |
| `params.lengthScale` | `any` | - |
| `params.period` | `any` | - |
| `params.variance` | `any` | - |

###### Returns

`void`

***

### RationalQuadratic

Abstract base class for GP kernels

Inherited from `Kernel`: `call()`, `clone()`.

#### Extends

- [`Kernel`](#kernel)

#### Constructors

##### Constructor

```ts
new RationalQuadratic(
   lengthScaleOrOpts?, 
   alpha?, 
   variance?): RationalQuadratic;
```

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `lengthScaleOrOpts` | `number` \| `Object` | `1.0` | Length scale or options object |
| `alpha` | `number` | `1.0` | Scale mixture parameter (default: 1.0) |
| `variance` | `number` | `1.0` | Signal variance (default: 1.0) |

#### Methods

##### compute()

```ts
compute(x1, x2): number;
```

Compute covariance between two points

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x1` | `any` | First point |
| `x2` | `any` | Second point |

###### Returns

`number`

Covariance value

##### getParams()

```ts
getParams(): object;
```

Get kernel hyperparameters

###### Returns

`object`

Hyperparameters

###### lengthScale

```ts
lengthScale: any;
```

###### alpha

```ts
alpha: any;
```

###### variance

```ts
variance: any;
```

##### setParams()

```ts
setParams(params): void;
```

Set kernel hyperparameters

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `lengthScale`: `any`; `alpha`: `any`; `variance`: `any`; `amplitude`: `any`; \} | New parameters |
| `params.lengthScale` | `any` | - |
| `params.alpha` | `any` | - |
| `params.variance` | `any` | - |
| `params.amplitude` | `any` | - |

###### Returns

`void`

***

### RBF

Abstract base class for GP kernels

Inherited from `Kernel`: `call()`, `clone()`.

#### Extends

- [`Kernel`](#kernel)

#### Constructors

##### Constructor

```ts
new RBF(lengthScaleOrOpts?, variance?): RBF;
```

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `lengthScaleOrOpts?` | `number` \| `Object` \| `number`[] | `1.0` | a length scale, one per input dimension (ARD), or an options object with `lengthScale`, `variance`, and optionally `blocks` (ARD by block, see Matern), `lengthScaleBounds` and `varianceBounds` (`[low, high]`, honoured by hyperparameter optimization) |
| `variance?` | `number` | `1.0` | - |

#### Methods

##### compute()

```ts
compute(x1, x2): number;
```

Compute covariance between two points

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x1` | `any` | First point |
| `x2` | `any` | Second point |

###### Returns

`number`

Covariance value

##### getParams()

```ts
getParams(): object;
```

Get kernel hyperparameters

###### Returns

`object`

Hyperparameters

###### lengthScale

```ts
lengthScale: any;
```

###### variance

```ts
variance: any;
```

##### setParams()

```ts
setParams(params): void;
```

Set kernel hyperparameters

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `lengthScale`: `any`; `variance`: `any`; `amplitude`: `any`; \} | New parameters |
| `params.lengthScale` | `any` | - |
| `params.variance` | `any` | - |
| `params.amplitude` | `any` | - |

###### Returns

`void`

***

### SumKernel

Abstract base class for GP kernels

Inherited from `Kernel`: `clone()`.

#### Extends

- [`Kernel`](#kernel)

#### Constructors

##### Constructor

```ts
new SumKernel(opts?): SumKernel;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts` | \{ `kernels`: [`Kernel`](#kernel)[]; \} | - |
| `opts.kernels` | [`Kernel`](#kernel)[] | Array of kernel instances to sum |

#### Methods

##### compute()

```ts
compute(x1, x2): number;
```

Compute covariance between two points

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x1` | `any` | First point |
| `x2` | `any` | Second point |

###### Returns

`number`

Covariance value

##### call()

```ts
call(X1, X2?): Matrix;
```

Sum the children's covariance MATRICES rather than their pointwise
`compute()` values. Identical numbers for kernels that are plain functions
of the input values, but a WhiteKernel is not one: it must know whether the
matrix being built is K(X, X) or a cross-covariance K(X1, X2), which only
`call()` can tell it. Delegating per element would silently drop the noise
term (or, worse, leak it into the train/test block).

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `X1` | `any` | `undefined` |
| `X2` | `null` | `null` |

###### Returns

`Matrix`

##### getParams()

```ts
getParams(): object;
```

Get kernel hyperparameters

###### Returns

`object`

Hyperparameters

###### kernels

```ts
kernels: object[];
```

##### setParams()

```ts
setParams(params): void;
```

Set kernel hyperparameters

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `kernels`: `any`; \} | New parameters |
| `params.kernels` | `any` | - |

###### Returns

`void`

***

### WhiteKernel

Abstract base class for GP kernels

Inherited from `Kernel`: `clone()`.

#### Extends

- [`Kernel`](#kernel)

#### Constructors

##### Constructor

```ts
new WhiteKernel(noiseLevelOrOpts?): WhiteKernel;
```

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `noiseLevelOrOpts` | `number` \| `Object` | `1.0` | Noise variance, or an options object `{ noiseLevel, noiseLevelBounds }` (aliases: `noise_level`, `variance`, `noise_level_bounds`). `noiseLevelBounds` is `[low, high]`, honoured by hyperparameter optimization; a floor is the usual reason to set it, since marginal likelihood with many ARD length scales can drive the noise to zero and explain everything through the kernel. |

###### Returns

[`WhiteKernel`](#whitekernel)

###### Example

```ts
new WhiteKernel(0.1)
new WhiteKernel({ noiseLevel: 0.1, noiseLevelBounds: [0.05, 2] })
```

#### Methods

##### compute()

```ts
compute(x1, x2): any;
```

Covariance between two observations. `noiseLevel` only when they are the
same observation — identified by reference, not by value, since the whole
point of white noise is that two readings of the same input are still
independent. Callers that mean "the variance at this point" pass the same
row twice (`compute(x, x)`), which is exactly the diagonal case.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `x1` | `any` |
| `x2` | `any` |

###### Returns

`any`

##### call()

```ts
call(X1, X2?): Matrix;
```

noiseLevel·I for K(X, X), all zeros for a cross-covariance K(X1, X2).
Overridden rather than left to the base pointwise loop so the distinction
rests on which matrix is being built, not on row identity.

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `X1` | `any` | `undefined` |
| `X2` | `null` | `null` |

###### Returns

[`Matrix`](/api/core/linalg#matrix)

##### getParams()

```ts
getParams(): object;
```

Get kernel hyperparameters

###### Returns

`object`

Hyperparameters

###### noiseLevel

```ts
noiseLevel: any;
```

##### setParams()

```ts
setParams(params): void;
```

Set kernel hyperparameters

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `noiseLevel`: `any`; `noise_level`: `any`; `variance`: `any`; \} | New parameters |
| `params.noiseLevel` | `any` | - |
| `params.noise_level` | `any` | - |
| `params.variance` | `any` | - |

###### Returns

`void`

***

### IsolationForest

Isolation Forest for outlier detection
Compatible with sklearn.ensemble.IsolationForest

Detects outliers using ensemble of isolation trees.
Outliers are isolated closer to the root of the tree.

#### Example

```ts
const iso = new IsolationForest({ contamination: 0.1, n_estimators: 100 });
iso.fit(X_train);
const predictions = iso.predict(X_test);  // -1 for outliers, 1 for inliers
const scores = iso.score_samples(X_test); // Anomaly scores
```

#### Constructors

##### Constructor

```ts
new IsolationForest(options?): IsolationForest;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `n_estimators`: `number`; `max_samples`: `number`; `contamination`: `number`; `max_features`: `number`; `random_state`: `number`; `label_column`: `string`; \} | - |
| `options.n_estimators` | `number` | Number of trees (default: 100) |
| `options.max_samples` | `number` | Samples to draw for each tree (default: 'auto' = min(256, n)) |
| `options.contamination` | `number` | Expected proportion of outliers (default: 0.1) |
| `options.max_features` | `number` | Features to draw for each tree (default: 1.0 = all) |
| `options.random_state` | `number` | Random seed (default: null) |
| `options.label_column` | `string` | Name of output column for predictions (default: 'outlier') |

#### Methods

##### fit()

```ts
fit(X): IsolationForest;
```

Fit the model

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Training data (2D array or {data, columns, group}) |

###### Returns

[`IsolationForest`](#isolationforest)

this

##### score\_samples()

```ts
score_samples(X): number[];
```

Compute anomaly scores for samples
Lower (more negative) scores indicate outliers
Scores range approximately from -1 to 0

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data (2D array, {data, columns}, or array of objects) |

###### Returns

`number`[]

Anomaly scores (negative values)

##### predict()

```ts
predict(X): number[] | Object[];
```

Predict if samples are outliers

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data (2D array or {data, columns, group}) |

###### Returns

`number`[] \| `Object`[]

Predictions: -1 for outliers, 1 for inliers (or table with outlier column)

##### transform()

```ts
transform(X): number[] | Object[];
```

Transform data by adding outlier labels
Alias for predict() - primary API for table-based workflows

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data (2D array or {data, columns, group}) |

###### Returns

`number`[] \| `Object`[]

Labels or table with outlier column

##### fit\_transform()

```ts
fit_transform(X): number[] | Object[];
```

Fit and transform in one step
Primary API for outlier detection with tables

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data (2D array or {data, columns, group}) |

###### Returns

`number`[] \| `Object`[]

Labels or table with outlier column

##### fit\_predict()

```ts
fit_predict(X): number[] | Object[];
```

Fit and predict in one step (sklearn compatibility)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data (2D array or {data, columns, group}) |

###### Returns

`number`[] \| `Object`[]

Predictions: -1 for outliers, 1 for inliers (or table with outlier column)

***

### LocalOutlierFactor

Local Outlier Factor for outlier detection
Compatible with sklearn.neighbors.LocalOutlierFactor

Detects outliers using local density deviation.
LOF > 1 indicates outlier (lower local density than neighbors).

#### Example

```ts
const lof = new LocalOutlierFactor({ n_neighbors: 20, contamination: 0.1 });
lof.fit(X_train);
const predictions = lof.predict(X_test);  // -1 for outliers, 1 for inliers
```

#### Constructors

##### Constructor

```ts
new LocalOutlierFactor(options?): LocalOutlierFactor;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `n_neighbors`: `number`; `algorithm`: `string`; `metric`: `Function`; `contamination`: `number`; `novelty`: `string`; \} | - |
| `options.n_neighbors` | `number` | Number of neighbors (default: 20) |
| `options.algorithm` | `string` | 'auto' (only option for now) |
| `options.metric` | `Function` | Distance function (default: euclidean) |
| `options.contamination` | `number` | Expected proportion of outliers (default: 0.1) |
| `options.novelty` | `string` | If true, can predict on new data (default: false) |

#### Accessors

##### negative\_outlier\_factor

###### Get Signature

```ts
get negative_outlier_factor(): number[];
```

Get negative outlier factor for each sample

###### Returns

`number`[]

Negative outlier factors

#### Methods

##### fit()

```ts
fit(X): LocalOutlierFactor;
```

Fit the model

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Training data (2D array, {data, columns}, or array of objects) |

###### Returns

[`LocalOutlierFactor`](#localoutlierfactor)

this

##### predict()

```ts
predict(X): number[];
```

Predict if samples are outliers

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data (must be training data if novelty=false) |

###### Returns

`number`[]

Predictions: -1 for outliers, 1 for inliers

##### transform()

```ts
transform(X): number[] | Object[];
```

Transform data by adding outlier labels (parity with IsolationForest).
Table or array-of-objects input -> original rows augmented with the label
column, realigned to every original row (rows dropped for missing values
default to inlier). 2D-array input -> bare -1/1 label array (sklearn-style).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] \| `Object`[] | Data |

###### Returns

`number`[] \| `Object`[]

Labels or table with outlier column

##### fit\_predict()

```ts
fit_predict(X): number[];
```

Fit and predict in one step

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data |

###### Returns

`number`[]

Predictions: -1 for outliers, 1 for inliers

##### fit\_transform()

```ts
fit_transform(X): number[] | Object[];
```

Fit and transform in one step (parity with IsolationForest).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] \| `Object`[] | Data |

###### Returns

`number`[] \| `Object`[]

Labels or table with outlier column

***

### MahalanobisDistance

Mahalanobis distance-based outlier detection
Compatible with sklearn.covariance.EllipticEnvelope approach

Detects outliers based on statistical distance from the mean,
accounting for covariance structure. Uses pseudoinverse to handle
singular/near-singular covariance matrices.

#### Example

```ts
const md = new MahalanobisDistance({ contamination: 0.1 });
md.fit(X_train);
const predictions = md.predict(X_test);
```

#### Constructors

##### Constructor

```ts
new MahalanobisDistance(options?): MahalanobisDistance;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `contamination`: `number`; `use_chi2`: `boolean`; \} | - |
| `options.contamination` | `number` | Expected proportion of outliers (default: 0.1) |
| `options.use_chi2` | `boolean` | Use chi-squared distribution for threshold (default: true) |

#### Accessors

##### mahalanobis\_distances

###### Get Signature

```ts
get mahalanobis_distances(): number[];
```

Get Mahalanobis distances for fitted data

###### Returns

`number`[]

Mahalanobis distances

#### Methods

##### fit()

```ts
fit(X): MahalanobisDistance;
```

Fit the detector on training data

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Training data (2D array, {data, columns}, or array of objects) |

###### Returns

[`MahalanobisDistance`](#mahalanobisdistance)

this

##### score\_samples()

```ts
score_samples(X): number[];
```

Compute Mahalanobis distances for samples

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data to score (2D array, {data, columns}, or array of objects) |

###### Returns

`number`[]

Negative Mahalanobis distances (outliers have lower scores)

##### predict()

```ts
predict(X): number[];
```

Predict if samples are outliers

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data |

###### Returns

`number`[]

Predictions: -1 for outliers, 1 for inliers

##### fit\_predict()

```ts
fit_predict(X): number[];
```

Fit and predict in one step

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data |

###### Returns

`number`[]

Predictions: -1 for outliers, 1 for inliers

##### transform()

```ts
transform(X): number[] | Object[];
```

Transform data by adding outlier labels (parity with IsolationForest).
Table or array-of-objects input -> original rows augmented with the label
column, realigned to every original row (rows dropped for missing values
default to inlier). 2D-array input -> bare -1/1 label array (sklearn-style).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] \| `Object`[] | Data |

###### Returns

`number`[] \| `Object`[]

Labels or table with outlier column

##### fit\_transform()

```ts
fit_transform(X): number[] | Object[];
```

Fit and transform in one step (parity with IsolationForest).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] \| `Object`[] | Data |

###### Returns

`number`[] \| `Object`[]

Labels or table with outlier column

***

### Pipeline

Pipeline class for chaining transformers and estimators

Inherited from `Estimator`: `load()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`.

#### Extends

- `Estimator`

#### Constructors

##### Constructor

```ts
new Pipeline(steps, options?): Pipeline;
```

Create a pipeline

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `steps` | `Object`[] | Array of transformers/estimators |
| `options?` | \{ `columns?`: `string`[]; \} | - |
| `options.columns?` | `string`[] | Ordered numeric features for named input rows |

#### Methods

##### fit()

```ts
fit(X, y?): Pipeline;
```

Fit all steps

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `any`[] | `undefined` | Feature matrix, or named rows when columns are configured |
| `y` | `any`[] | `null` | Target values (optional) |

###### Returns

[`Pipeline`](#pipeline)

this

##### transform()

```ts
transform(X): any[];
```

Transform data through all steps

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[] | Feature matrix, or named rows when columns are configured |

###### Returns

`any`[]

Transformed data

##### fitTransform()

```ts
fitTransform(X, y?): any[];
```

Fit and transform in one step

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `any`[] | `undefined` | Feature matrix, or named rows when columns are configured |
| `y` | `any`[] | `null` | Target values (optional) |

###### Returns

`any`[]

Transformed data

##### predict()

```ts
predict(X): any[];
```

Predict using final estimator

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[] | Feature matrix |

###### Returns

`any`[]

Predictions

##### getFinalEstimator()

```ts
getFinalEstimator(): Object;
```

Get final estimator

###### Returns

`Object`

Final step

##### toJSON()

```ts
toJSON(): object;
```

Export a fitted pipeline with the feature order needed at prediction time.
Supports StandardScaler, GLM and MLPRegressor steps.

###### Returns

`object`

###### format

```ts
format: string = 'ds/pipeline/1';
```

###### columns

```ts
columns: string[];
```

###### steps

```ts
steps: any[];
```

##### fromJSON()

```ts
static fromJSON(json): Pipeline;
```

Restore a fitted pipeline from its JSON representation.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `json` | `any` |

***

### GridSearchCV

Simple GridSearchCV for hyperparameter tuning

Inherited from `Estimator`: `fromJSON()`, `load()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Extends

- `Estimator`

#### Constructors

##### Constructor

```ts
new GridSearchCV(
   estimatorFn, 
   paramGrid, 
   scoreFn, 
   cv?, 
   options?): GridSearchCV;
```

Create grid search

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `estimatorFn` | `Function` | `undefined` | Function that creates estimator: (params) => estimator |
| `paramGrid` | `Object` | `undefined` | Grid of parameters: {param1: [val1, val2], ...} |
| `scoreFn` | `Function` | `undefined` | Scoring function: (yTrue, yPred) => score |
| `cv` | `number` \| `Object`[] | `5` | Number of cross-validation folds, or the folds |
| `options?` | \{ `workers?`: `number` \| `"auto"`; \} | `{}` | - |
| `options.workers?` | `number` \| `"auto"` | `undefined` | With an integer above 1 or 'auto', `fit` returns a Promise of `this` and the folds' nn-backed fits (MLPRegressor, also in a Pipeline) run in parallel through `nn.fitMany` (nn 0.2 or later; with an older nn, one after another here), each bit for bit the sequential fit. Other estimators fit in this thread as before. |

#### Methods

##### fit()

```ts
fit(X, y): GridSearchCV;
```

Perform grid search with cross-validation

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[] | Feature matrix |
| `y` | `any`[] | Target values |

###### Returns

[`GridSearchCV`](#gridsearchcv)

this

##### predict()

```ts
predict(X): any[];
```

Predict using best estimator

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[] | Feature matrix |

###### Returns

`any`[]

Predictions

##### getResults()

```ts
getResults(): Object[];
```

Get results sorted by score

###### Returns

`Object`[]

Results

***

### Recipe

Recipe class for building inspectable preprocessing workflows

A Recipe defines a sequence of data preprocessing steps that can be:
1. Defined declaratively through chainable methods
2. Executed with prep() to fit transformers on training data
3. Applied to new data with bake() using fitted transformers
4. Inspected at every step to understand transformations

Supported preprocessing operations:

Data Cleaning:
- parseNumeric(): Convert string columns to numbers
- clean(): Remove rows with invalid categorical values

Missing Value Imputation:
- imputeMean(): Impute with mean values
- imputeMedian(): Impute with median values
- imputeMode(): Impute with mode (most frequent)
- imputeKNN(): Impute using K-Nearest Neighbors
- imputeIterative(): Impute using iterative MICE algorithm

Outlier Handling:
- removeOutliers(): Remove outliers using isolation forest, LOF, or Mahalanobis distance
- clipOutliers(): Clip outliers using IQR method

Encoding:
- oneHot(): One-hot encode categorical columns

Scaling:
- scale(): Scale numeric columns (standard or minmax)

Feature Engineering:
- createInteractions(): Create pairwise interaction features
- createPolynomial(): Create polynomial features
- binContinuous(): Bin continuous variables into discrete categories

Dimensionality Reduction:
- pca(): Principal Component Analysis
- lda(): Linear Discriminant Analysis (supervised)
- rda(): Redundancy Analysis (constrained ordination)

Sampling:
- upsample(): Oversample minority class for imbalanced data
- downsample(): Undersample majority class for imbalanced data

Feature Selection:
- selectByVariance(): Remove low-variance features
- selectByCorrelation(): Remove highly correlated features

Data Splitting:
- split(): Split into train/test sets

#### Example

```ts
// Complete workflow
const recipe = new Recipe({ data: myData, X: features, y: 'target' })
  .parseNumeric(['age', 'price'])
  .clean({ category: ['A', 'B', 'C'] })
  .oneHot(['category'])
  .scale(['age', 'price'], { method: 'standard' })
  .split({ ratio: 0.7, seed: 42 });

const result = recipe.prep();
// result.train.data - training data
// result.test.data - test data
// result.transformers - fitted transformers (scale, oneHot, etc.)
// result.steps - intermediate outputs for inspection
```

#### Constructors

##### Constructor

```ts
new Recipe(__namedParameters): Recipe;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `__namedParameters` | \{ `data`: `any`; `X`: `any`; `y`: `any`; \} |
| `__namedParameters.data` | `any` |
| `__namedParameters.X` | `any` |
| `__namedParameters.y` | `any` |

#### Methods

##### parseNumeric()

```ts
parseNumeric(columns): Recipe;
```

Parse string columns as numeric

Converts string representations of numbers to actual numeric values.
Useful when CSV parsers incorrectly infer column types.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | Column names to parse |

###### Returns

[`Recipe`](#recipe-3)

this (for chaining)

###### Example

```ts
recipe.parseNumeric(['age', 'price', 'quantity']);
```

##### clean()

```ts
clean(validCategories): Recipe;
```

Clean categorical columns

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `validCategories` | `Object` | Map of column -> valid values |

###### Returns

[`Recipe`](#recipe-3)

this

##### oneHot()

```ts
oneHot(columns, options?): Recipe;
```

One-hot encode categorical columns

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | Columns to encode |
| `options` | \{ `dropFirst`: `boolean`; `prefix`: `boolean`; \} | Encoding options |
| `options.dropFirst` | `boolean` | Drop first category |
| `options.prefix` | `boolean` | Use column name prefix |

###### Returns

[`Recipe`](#recipe-3)

this

##### scale()

```ts
scale(columns, options?): Recipe;
```

Scale numeric columns

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | Columns to scale |
| `options` | \{ `method`: `string`; \} | Scaling options |
| `options.method` | `string` | 'standard' or 'minmax' |

###### Returns

[`Recipe`](#recipe-3)

this

##### pca()

```ts
pca(options?): Recipe;
```

Apply Principal Component Analysis for dimensionality reduction

Reduces the dimensionality of numeric features by projecting them onto
principal components. This is a feature extraction/transformation step.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `columns`: `string`[]; `nComponents?`: `number`; `scale?`: `boolean`; `center?`: `boolean`; \} | PCA options |
| `options.columns` | `string`[] | Columns to include in PCA |
| `options.nComponents?` | `number` | Number of components to keep (default: all) |
| `options.scale?` | `boolean` | Scale features before PCA |
| `options.center?` | `boolean` | Center features before PCA |

###### Returns

[`Recipe`](#recipe-3)

this (for chaining)

###### Example

```ts
recipe.pca({
  columns: ['feature1', 'feature2', 'feature3'],
  nComponents: 2,
  scale: true
});
```

##### lda()

```ts
lda(options?): Recipe;
```

Apply Linear Discriminant Analysis for supervised dimensionality reduction

Reduces dimensionality while maximizing class separation. Requires a target
variable. This is both feature extraction and supervised learning.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `columns`: `string`[]; `nComponents?`: `number`; `scale?`: `boolean`; \} | LDA options |
| `options.columns` | `string`[] | Columns to include in LDA |
| `options.nComponents?` | `number` | Number of discriminants to keep |
| `options.scale?` | `boolean` | Scale features before LDA |

###### Returns

[`Recipe`](#recipe-3)

this (for chaining)

###### Example

```ts
recipe.lda({
  columns: ['feature1', 'feature2', 'feature3'],
  nComponents: 2
});
```

##### rda()

```ts
rda(options?): Recipe;
```

Apply Redundancy Analysis for constrained ordination

RDA combines regression and PCA to find patterns in response variables
that are explained by predictor variables. Useful for ecological data.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `response`: `string`[]; `predictors`: `string`[]; `nComponents?`: `number`; `scale?`: `boolean`; \} | RDA options |
| `options.response` | `string`[] | Response variable columns |
| `options.predictors` | `string`[] | Predictor variable columns |
| `options.nComponents?` | `number` | Number of RDA axes to keep |
| `options.scale?` | `boolean` | Scale variables before RDA |

###### Returns

[`Recipe`](#recipe-3)

this (for chaining)

###### Example

```ts
recipe.rda({
  response: ['species1', 'species2', 'species3'],
  predictors: ['temperature', 'rainfall'],
  nComponents: 2
});
```

##### imputeMean()

```ts
imputeMean(columns): Recipe;
```

Impute missing values with mean

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | Columns to impute |

###### Returns

[`Recipe`](#recipe-3)

this

###### Example

```ts
recipe.imputeMean(['age', 'income']);
```

##### imputeMedian()

```ts
imputeMedian(columns): Recipe;
```

Impute missing values with median

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | Columns to impute |

###### Returns

[`Recipe`](#recipe-3)

this

###### Example

```ts
recipe.imputeMedian(['age', 'price']);
```

##### imputeMode()

```ts
imputeMode(columns): Recipe;
```

Impute missing values with mode (most frequent value)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | Columns to impute |

###### Returns

[`Recipe`](#recipe-3)

this

###### Example

```ts
recipe.imputeMode(['category', 'status']);
```

##### imputeKNN()

```ts
imputeKNN(columns, options?): Recipe;
```

Impute missing values using KNN

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | Columns to impute |
| `options` | \{ `k`: `number`; \} | KNN imputer options |
| `options.k` | `number` | Number of neighbors (default 5) |

###### Returns

[`Recipe`](#recipe-3)

this

###### Example

```ts
recipe.imputeKNN(['age', 'income'], { k: 3 });
```

##### imputeIterative()

```ts
imputeIterative(columns, options?): Recipe;
```

Impute missing values using iterative imputation (MICE)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | Columns to impute |
| `options` | \{ `maxIter`: `number`; `tol`: `number`; \} | Iterative imputer options |
| `options.maxIter` | `number` | Maximum iterations (default 10) |
| `options.tol` | `number` | Convergence tolerance (default 0.001) |

###### Returns

[`Recipe`](#recipe-3)

this

###### Example

```ts
recipe.imputeIterative(['age', 'income'], { maxIter: 20 });
```

##### removeOutliers()

```ts
removeOutliers(columns, options?): Recipe;
```

Remove outliers from the dataset

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | Columns to check for outliers |
| `options` | \{ `method`: `string`; `contamination`: `number`; \} | Outlier detection options |
| `options.method` | `string` | Detection method: 'isolation_forest', 'lof', or 'mahalanobis' |
| `options.contamination` | `number` | Expected proportion of outliers (default 0.1) |

###### Returns

[`Recipe`](#recipe-3)

this

###### Example

```ts
recipe.removeOutliers(['price', 'quantity'], { method: 'isolation_forest', contamination: 0.05 });
```

##### clipOutliers()

```ts
clipOutliers(columns, options?): Recipe;
```

Clip outliers using IQR method

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | Columns to clip |
| `options` | \{ `multiplier`: `number`; \} | Clipping options |
| `options.multiplier` | `number` | IQR multiplier (default 1.5) |

###### Returns

[`Recipe`](#recipe-3)

this

###### Example

```ts
recipe.clipOutliers(['price', 'age'], { multiplier: 1.5 });
```

##### createInteractions()

```ts
createInteractions(columns): Recipe;
```

Create pairwise interaction features

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | Columns to create interactions from |

###### Returns

[`Recipe`](#recipe-3)

this

###### Example

```ts
recipe.createInteractions(['feature1', 'feature2', 'feature3']);
// Creates: feature1_x_feature2, feature1_x_feature3, feature2_x_feature3
```

##### createPolynomial()

```ts
createPolynomial(columns, options?): Recipe;
```

Create polynomial features

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | Columns to create polynomials from |
| `options` | \{ `degree`: `number`; \} | Polynomial options |
| `options.degree` | `number` | Polynomial degree (default 2) |

###### Returns

[`Recipe`](#recipe-3)

this

###### Example

```ts
recipe.createPolynomial(['age', 'income'], { degree: 2 });
// Creates: age^2, income^2
```

##### binContinuous()

```ts
binContinuous(column, options?): Recipe;
```

Bin continuous variables into discrete categories

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `column` | `string` | Column to bin |
| `options` | \{ `bins`: `number`; `labels`: `string`[]; \} | Binning options |
| `options.bins` | `number` | Number of bins (default 5) |
| `options.labels` | `string`[] | Custom bin labels |

###### Returns

[`Recipe`](#recipe-3)

this

###### Example

```ts
recipe.binContinuous('age', { bins: 5, labels: ['child', 'teen', 'adult', 'middle', 'senior'] });
```

##### upsample()

```ts
upsample(options?): Recipe;
```

Upsample minority class for imbalanced classification

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `targetRatio`: `number`; `seed`: `number`; \} | Upsampling options |
| `options.targetRatio` | `number` | Target ratio of minority to majority (default 1.0 for balanced) |
| `options.seed` | `number` | Random seed |

###### Returns

[`Recipe`](#recipe-3)

this

###### Example

```ts
recipe.upsample({ targetRatio: 1.0, seed: 42 });
```

##### downsample()

```ts
downsample(options?): Recipe;
```

Downsample majority class for imbalanced classification

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `strategy`: `string`; `targetRatio`: `number`; `seed`: `number`; \} | Downsampling options |
| `options.strategy` | `string` | 'balance' (equal classes) or 'ratio' (custom ratio) |
| `options.targetRatio` | `number` | Target ratio of majority to minority (for 'ratio' strategy) |
| `options.seed` | `number` | Random seed |

###### Returns

[`Recipe`](#recipe-3)

this

###### Example

```ts
recipe.downsample({ strategy: 'balance', seed: 42 });
```

##### selectByVariance()

```ts
selectByVariance(options?): Recipe;
```

Remove low-variance features

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `threshold`: `number`; \} | Feature selection options |
| `options.threshold` | `number` | Variance threshold (default 0.0) |

###### Returns

[`Recipe`](#recipe-3)

this

###### Example

```ts
recipe.selectByVariance({ threshold: 0.01 });
```

##### selectByCorrelation()

```ts
selectByCorrelation(options?): Recipe;
```

Remove highly correlated features

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `threshold`: `number`; \} | Feature selection options |
| `options.threshold` | `number` | Correlation threshold (default 0.95) |

###### Returns

[`Recipe`](#recipe-3)

this

###### Example

```ts
recipe.selectByCorrelation({ threshold: 0.9 });
```

##### split()

```ts
split(options?): Recipe;
```

Split data into train/test sets

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `ratio`: `number`; `shuffle`: `boolean`; `seed`: `number`; \} | Split options |
| `options.ratio` | `number` | Training ratio (default 0.7) |
| `options.shuffle` | `boolean` | Shuffle before split |
| `options.seed` | `number` | Random seed |

###### Returns

[`Recipe`](#recipe-3)

this

##### prep()

```ts
prep(): Object;
```

Execute the recipe on the initial data
Returns train/test data and all fitted transformers

###### Returns

`Object`

Prepared data with train, test, transformers

##### bake()

```ts
bake(data): Object;
```

Apply fitted transformers to new data

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `Object`[] | New data to transform |

###### Returns

`Object`

Transformed data

##### summary()

```ts
summary(): string;
```

Get a summary of the recipe

###### Returns

`string`

Recipe summary

***

### BranchPipeline

Inherited from `Estimator`: `fromJSON()`, `load()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `transform()`.

#### Extends

- `Estimator`

#### Constructors

##### Constructor

```ts
new BranchPipeline(options?): BranchPipeline;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `branches`: \{ \}; `combiner`: `string` \| `Function`; `weights`: `number`[]; \} | - |
| `options.branches` | \{ \} | Named branches (estimators or pipelines) |
| `options.combiner` | `string` \| `Function` | How to combine results: 'vote', 'average', 'max', or custom function |
| `options.weights` | `number`[] | Optional weights for each branch (for weighted voting) |

#### Methods

##### fit()

```ts
fit(X, y?): BranchPipeline;
```

Fit all branches

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `any`[] | `undefined` | Training data |
| `y` | `any`[] | `null` | Target labels (optional) |

###### Returns

[`BranchPipeline`](#branchpipeline)

##### predict()

```ts
predict(X): any[];
```

Predict using all branches and combine results

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[] | Data to predict |

###### Returns

`any`[]

Combined predictions

##### predictAll()

```ts
predictAll(X): object;
```

Get predictions from all branches without combining

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[] | Data to predict |

###### Returns

`object`

Predictions keyed by branch name

##### agreementScore()

```ts
agreementScore(X): number;
```

Get agreement score (how often branches agree)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[] | Data |

###### Returns

`number`

Agreement score between 0 and 1

##### confidence()

```ts
confidence(X): number[];
```

Get per-sample confidence (based on branch agreement)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[] | Data |

###### Returns

`number`[]

Confidence scores between 0 and 1

##### summary()

```ts
summary(): Object;
```

Summary statistics

###### Returns

`Object`

##### toJSON()

```ts
toJSON(): object;
```

Serialization

###### Returns

`object`

###### \_\_class\_\_

```ts
__class__: string = 'BranchPipeline';
```

###### combiner

```ts
combiner: string;
```

###### weights

```ts
weights: number[];
```

###### fitted

```ts
fitted: boolean;
```

###### branches

```ts
branches: string[];
```

## Functions

### simpleImpute()

```ts
function simpleImpute(X, options?): number[][];
```

Simple imputation (functional interface)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Data with missing values |
| `options` | `Object` | Imputer options |

#### Returns

`number`[][]

Imputed data

***

### knnImpute()

```ts
function knnImpute(X, options?): number[][];
```

KNN imputation (functional interface)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Data with missing values |
| `options` | `Object` | Imputer options |

#### Returns

`number`[][]

Imputed data

***

### iterativeImpute()

```ts
function iterativeImpute(X, options?): number[][];
```

Iterative imputation (functional interface)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Data with missing values |
| `options` | `Object` | Imputer options |

#### Returns

`number`[][]

Imputed data

***

### isolationForest()

```ts
function isolationForest(X, options?): number[];
```

Isolation Forest (functional interface)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Data |
| `options` | `Object` | IsolationForest options |

#### Returns

`number`[]

Predictions: -1 for outliers, 1 for inliers

***

### localOutlierFactor()

```ts
function localOutlierFactor(X, options?): number[];
```

Local Outlier Factor (functional interface)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Data |
| `options` | `Object` | LOF options |

#### Returns

`number`[]

Predictions: -1 for outliers, 1 for inliers

***

### mahalanobisDistance()

```ts
function mahalanobisDistance(X, options?): number[];
```

Mahalanobis Distance (functional interface)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Data |
| `options` | `Object` | MahalanobisDistance options |

#### Returns

`number`[]

Predictions: -1 for outliers, 1 for inliers

***

### recipe()

```ts
function recipe(options): Recipe;
```

Create a preprocessing recipe

Factory function to create a new Recipe instance. The recipe defines a sequence
of preprocessing operations that will be applied to data.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `data`: `Object`[]; `X`: `string` \| `string`[]; `y`: `string`; \} | Initial data descriptor |
| `options.data` | `Object`[] | Input data as array of objects |
| `options.X` | `string` \| `string`[] | Feature column names |
| `options.y` | `string` | Target column name |

#### Returns

[`Recipe`](#recipe-3)

A recipe object for chaining preprocessing steps

#### Example

```ts
const recipe = ds.ml.recipe({
  data: penguins,
  X: ['bill_length', 'bill_depth', 'flipper_length'],
  y: 'species'
});
```
