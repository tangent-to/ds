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

Consensus of several clusterings by evidence accumulation (Fred & Jain 2005).

Each estimator is fitted to the same numeric rows: `fit(X)` on a matrix, or
on a table, `fit({ data, columns })` (rows or an Arquero table; without
`columns`, its numeric columns), rows with a missing value dropped. Pairs of
rows clustered together by at least a `threshold` share of them are linked,
and the connected groups are the consensus clusters. After `fit`: `labels`,
`coAssocMatrix`, `nClusters`, `agreementScore`, and `getConsensusStrength()`,
`getClusterStrength()`, `getEstimatorAgreement()`, `summary()`. Example
estimators: `[new ml.KMeans({ k: 3, seed: 1 }), new ml.HCA({ k: 3 })]`.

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
| `options.estimators` | `Object`[] | Clustering estimators (each with `labels` after `fit`, or `predict`) |
| `options.threshold?` | `number` | Share of estimators (0-1) that must cluster two rows together to link them |
| `options.linkage?` | `string` | Stored only; the final step is always connected components (single linkage) |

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
| `X` | `Object` \| `any`[] | Data to cluster: numeric rows, `{ data, columns }`, row objects or an Arquero table |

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

Each estimator's agreement with the consensus: `ari` is the adjusted Rand
index (Hubert & Arabie 1985, as scikit-learn's `adjusted_rand_score`),
noise (-1) counted as one more cluster; 1 is the same partition, 0 the
agreement expected by chance.

###### Returns

`object`[]

##### summary()

```ts
summary(): Object;
```

Counts and agreement of the fit.

###### Returns

`Object`

##### toJSON()

```ts
toJSON(): Object;
```

Labels, co-association matrix and each estimator's labels as a plain
object (the estimators themselves are not saved).

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(obj): ConsensusCluster;
```

Restore the results of `toJSON()`: labels, strengths, agreement and
summary work; `fit` does not, the estimators not being saved.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | `Object` | - |

***

### DBSCAN

Density-based clustering (DBSCAN, Euclidean distance): noise is labelled -1.

Fit on numeric rows, `fit(X)`, or on a table (an array of row objects, or an
Arquero table), `fit({ data, columns })`. After `fit`: `labels`,
`nClusters`, `nNoise`, `coreSampleIndices`, `coreSampleMask`, `components`
(the core points).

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
| `params?` | \{ `eps?`: `number`; `minSamples?`: `number`; \} | - |
| `params.eps?` | `number` | Neighbourhood radius |
| `params.minSamples?` | `number` | Points within `eps` (the point included) that make a core point |

#### Accessors

##### coreSampleMask

###### Get Signature

```ts
get coreSampleMask(): boolean[];
```

Per training row, whether it is a core point.

###### Returns

`boolean`[]

##### components

###### Get Signature

```ts
get components(): number[][];
```

The core points' rows.

###### Returns

`number`[][]

#### Methods

##### fit()

```ts
fit(X, opts?): DBSCAN;
```

Fit the model: `fit(X)` on numeric rows, or `fit({ data, columns })` on a table
(rows missing a value in `columns` are dropped).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Numeric rows, or `{ data, columns }` (may also override `eps`, `minSamples`) |
| `opts?` | \{ `eps?`: `number`; `minSamples?`: `number`; \} | Overrides, with numeric rows |
| `opts.eps?` | `number` | - |
| `opts.minSamples?` | `number` | - |

###### Returns

[`DBSCAN`](#dbscan)

##### predict()

```ts
predict(X): number[];
```

Assign new points to the cluster of their nearest core point within `eps`,
else noise (-1).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Numeric rows, or `{ data, columns }` |

###### Returns

`number`[]

Cluster labels, -1 for noise

##### summary()

```ts
summary(): object;
```

Counts of the fit.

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
nClusters: number;
```

###### nNoise

```ts
nNoise: number;
```

###### nSamples

```ts
nSamples: number;
```

###### nCore

```ts
nCore: number;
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
toJSON(): Object;
```

The fitted model, training rows included, as a plain object; `DBSCAN.fromJSON` restores it.

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(obj?): DBSCAN;
```

An estimator from `toJSON()`'s object: built with its parameters, then
given the saved fields. (An object from an older version, with `state`
instead of `fields`, restores the parameters and that state only.)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | \{ \} | - |

***

### DecisionTreeClassifier

CART classification tree (binary splits on numeric features).

Fit on arrays, `fit(X, y)`, or on a table (an array of row objects, or an
Arquero table), `fit({ X: ['x1', 'x2'], y: 'label', data })`; string labels
are encoded and decoded. `score(yTrue, yPred)` gives the accuracy.

Inherited from `Classifier`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Extends

- `Classifier`

#### Constructors

##### Constructor

```ts
new DecisionTreeClassifier(opts?): DecisionTreeClassifier;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts?` | \{ `maxDepth?`: `number`; `minSamplesSplit?`: `number`; `minSamplesLeaf?`: `number`; `minGain?`: `number`; `maxLeafNodes?`: `number` \| `null`; `criterion?`: `Function` \| `"gini"` \| `"entropy"` \| `"classification_error"`; `maxFeatures?`: `number` \| `null`; `random?`: () => `number`; \} | - |
| `opts.maxDepth?` | `number` | - |
| `opts.minSamplesSplit?` | `number` | Smallest node that is split |
| `opts.minSamplesLeaf?` | `number` | Smallest leaf |
| `opts.minGain?` | `number` | Smallest impurity decrease for a split |
| `opts.maxLeafNodes?` | `number` \| `null` | - |
| `opts.criterion?` | `Function` \| `"gini"` \| `"entropy"` \| `"classification_error"` | - |
| `opts.maxFeatures?` | `number` \| `null` | Features drawn at random per split (null: all) |
| `opts.random?` | () => `number` | Generator for `maxFeatures` |

#### Accessors

##### featureImportances

###### Get Signature

```ts
get featureImportances(): number[];
```

Impurity-decrease importance of each feature, summing to 1.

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
predictProba(X): object[];
```

Class distribution of each row's leaf.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix, or `{ data, X }` |

###### Returns

`object`[]

One object per row, keyed by class label in `classes_` order
  (0 for a class absent from the leaf)

##### apply()

```ts
apply(X): number[];
```

Leaf index of each row.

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

Nodes each row passes through.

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

CART regression tree (binary splits on numeric features, leaf means).

Fit on arrays, `fit(X, y)`, or on a table, `fit({ X: ['x1', 'x2'], y: 'y', data })`.
`score(yTrue, yPred)` or `score({ X, y, data })` gives R².

Inherited from `Regressor`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Extends

- `Regressor`

#### Constructors

##### Constructor

```ts
new DecisionTreeRegressor(opts?): DecisionTreeRegressor;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts?` | \{ `maxDepth?`: `number`; `minSamplesSplit?`: `number`; `minSamplesLeaf?`: `number`; `minGain?`: `number`; `maxLeafNodes?`: `number` \| `null`; `criterion?`: `Function` \| `"mse"` \| `"mae"` \| `"variance"`; `maxFeatures?`: `number` \| `null`; `random?`: () => `number`; \} | - |
| `opts.maxDepth?` | `number` | - |
| `opts.minSamplesSplit?` | `number` | Smallest node that is split |
| `opts.minSamplesLeaf?` | `number` | Smallest leaf |
| `opts.minGain?` | `number` | Smallest impurity decrease for a split |
| `opts.maxLeafNodes?` | `number` \| `null` | - |
| `opts.criterion?` | `Function` \| `"mse"` \| `"mae"` \| `"variance"` | - |
| `opts.maxFeatures?` | `number` \| `null` | Features drawn at random per split (null: all) |
| `opts.random?` | () => `number` | Generator for `maxFeatures` |

#### Accessors

##### featureImportances

###### Get Signature

```ts
get featureImportances(): number[];
```

Impurity-decrease importance of each feature, summing to 1.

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

Leaf index of each row.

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

Nodes each row passes through.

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

Each feature is a smooth `s(x)` unless listed in `linear`. Data: `fit(X, y)`
with numeric arrays, or `fit({ data, X: ['x1', 'x2'], y: 'y' })` with a
table (array of row objects or Arquero table; incomplete rows dropped).
Without `smoothMethod` or `lambda` the smooths are unpenalized.

Inherited from `Regressor`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Example

```ts
const gam = new ml.GAMRegressor({ nSplines: 10, smoothMethod: 'REML', linear: ['z'] });
gam.fit({ data: rows, X: ['x', 'z'], y: 'y' });
gam.summary().smoothTerms;  // [{ term: 's(x)', edf: 8.62, refDf: 8.96, F: 232.3, pValue: 0, sp: 0.519, ... }]
gam.predict({ data: rows }); // one number per row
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
| `opts?` | \{ `nSplines?`: `number` \| `number`[]; `basis?`: `"cr"` \| `"ps"` \| `"bs"` \| (`"cr"` \| `"ps"` \| `"bs"`)[]; `smoothMethod?`: `"GCV"` \| `"REML"` \| `null`; `lambda?`: `number` \| `number`[] \| `null`; `penaltyOrder?`: `number`; `knotPlacement?`: `"quantile"` \| `"uniform"`; `linear?`: (`string` \| `number`)[]; `maxIter?`: `number`; \} | - |
| `opts.nSplines?` | `number` \| `number`[] | Basis dimension of each smooth, mgcv's `k` (a smooth then has k - 1 coefficients); one value or one per feature |
| `opts.basis?` | `"cr"` \| `"ps"` \| `"bs"` \| (`"cr"` \| `"ps"` \| `"bs"`)[] | mgcv's `bs`: cubic regression spline, P-spline or B-spline; `'tp'` throws (ds has no thin-plate spline) |
| `opts.smoothMethod?` | `"GCV"` \| `"REML"` \| `null` | Smoothing parameters by GCV (UBRE for the binomial, mgcv's "GCV.Cp") or REML; null: unpenalized smooths (mgcv's `fx = TRUE`) unless `lambda` is set |
| `opts.lambda?` | `number` \| `number`[] \| `null` | Fixed smoothing parameters on mgcv's `sp` scale, one value or one per smooth; overrides `smoothMethod` |
| `opts.penaltyOrder?` | `number` | 'ps': difference order; 'bs': derivative order; 'cr': 2 only |
| `opts.knotPlacement?` | `"quantile"` \| `"uniform"` | 'cr' knots (mgcv: quantiles) |
| `opts.linear?` | (`string` \| `number`)[] | Features entered as linear terms, by index or column name, as `y ~ z + s(x)` |
| `opts.maxIter?` | `number` | Maximum P-IRLS / Newton iterations |

#### Methods

##### fit()

```ts
fit(X, y?): GAMRegressor;
```

Fit, as mgcv's `gam(y ~ s(x1) + ..., family = gaussian)`.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | \| `number`[][] \| \{ `data`: \| `Object`[] \| \{ `objects`: () => `Object`[]; \}; `X`: `string`[]; `y`: `string`; \} | `undefined` | Feature matrix, or a table with feature and response column names (`columns` is an alias of `X`) |
| `y?` | `number`[] \| `null` | `null` | Response, with a matrix |

###### Returns

[`GAMRegressor`](#gamregressor)

##### predict()

```ts
predict(X): number[];
```

Predicted mean for each row.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | \| `number`[][] \| \{ `data`: \| `Object`[] \| \{ `objects`: () => `Object`[]; \}; `X?`: `string`[]; \} | Feature matrix, or `{ data }` (the fit's columns; incomplete rows dropped) |

###### Returns

`number`[]

##### predictWithInterval()

```ts
predictWithInterval(X, level?): object[];
```

Predictions with standard errors from the Bayesian covariance Vp (as
mgcv's `predict.gam(se.fit = TRUE)`) and normal confidence bands.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | \| `number`[][] \| \{ `data`: \| `Object`[] \| \{ `objects`: () => `Object`[]; \}; `X?`: `string`[]; \} | `undefined` | As `predict` |
| `level?` | `number` | `0.95` | Confidence level |

###### Returns

`object`[]

##### summary()

```ts
summary(): Object;
```

Summary as mgcv's summary.gam, as an object: parametric coefficients
with t tests, smooth terms with edf, Ref.df, F and p-value, R-sq.(adj),
deviance explained and the scale estimate.

###### Returns

`Object`

`{ parametricTerms: [{ term, estimate, se, tValue, pValue }], smoothTerms: [{ term, edf,
  refDf, F, pValue, sp, nBasis, basis }], sp, criterion, scale, residualStdError, rSquared, adjRSquared,
  devExplained, edf, residualDf, n }`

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
| `opts?` | \{ `nSplines?`: `number` \| `number`[]; `basis?`: `"cr"` \| `"ps"` \| `"bs"` \| (`"cr"` \| `"ps"` \| `"bs"`)[]; `smoothMethod?`: `"GCV"` \| `"REML"` \| `null`; `lambda?`: `number` \| `number`[] \| `null`; `penaltyOrder?`: `number`; `knotPlacement?`: `"quantile"` \| `"uniform"`; `linear?`: (`string` \| `number`)[]; `maxIter?`: `number`; \} | The options of `GAMRegressor`; with more than two classes, `lambda` may also give one value per smooth and class |
| `opts.nSplines?` | `number` \| `number`[] | - |
| `opts.basis?` | `"cr"` \| `"ps"` \| `"bs"` \| (`"cr"` \| `"ps"` \| `"bs"`)[] | - |
| `opts.smoothMethod?` | `"GCV"` \| `"REML"` \| `null` | - |
| `opts.lambda?` | `number` \| `number`[] \| `null` | - |
| `opts.penaltyOrder?` | `number` | - |
| `opts.knotPlacement?` | `"quantile"` \| `"uniform"` | - |
| `opts.linear?` | (`string` \| `number`)[] | - |
| `opts.maxIter?` | `number` | - |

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
| `X` | \| `number`[][] \| \{ `data`: \| `Object`[] \| \{ `objects`: () => `Object`[]; \}; `X`: `string`[]; `y`: `string`; \} | `undefined` | Feature matrix, or a table with feature and label column names |
| `y?` | (`string` \| `number`)[] \| `null` | `null` | Class labels, with a matrix |

###### Returns

[`GAMClassifier`](#gamclassifier)

##### predictProba()

```ts
predictProba(X): object[];
```

Class probabilities for each row.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | \| `number`[][] \| \{ `data`: \| `Object`[] \| \{ `objects`: () => `Object`[]; \}; `X?`: `string`[]; \} | As `predict` |

###### Returns

`object`[]

One `{ [class]: probability }` per row

##### predict()

```ts
predict(X): (string | number)[];
```

The most probable class of each row.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | \| `number`[][] \| \{ `data`: \| `Object`[] \| \{ `objects`: () => `Object`[]; \}; `X?`: `string`[]; \} | Feature matrix, or `{ data }` (the fit's columns; incomplete rows dropped) |

###### Returns

(`string` \| `number`)[]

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

Gaussian process regression, scikit-learn style: posterior mean, standard
deviation, covariance and samples, with the kernel's hyperparameters
optionally fitted by maximum marginal likelihood.

Kernels: `RBF`, `Matern`, `RationalQuadratic`, `Periodic`, `DotProduct`,
`ConstantKernel`, `WhiteKernel` (noise to estimate), summed with
`SumKernel`. `alpha` is known noise, never tuned.

Inherited from `Regressor`: `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `transform()`.

#### Example

```ts
const gp = new ml.GaussianProcessRegressor({ kernel: 'rbf', optimize: true });
gp.fit([[0], [1], [2], [3]], [0, 0.8, 0.9, 0.1]);
gp.predict([[1.5]], { returnStd: true }); // { mean: [1.007], std: [0.033] }
gp.kernel.getParams();                    // { lengthScale: 1.195, variance: 0.394 }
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
| `opts?` | \{ `kernel?`: \| [`Kernel`](#kernel) \| `"rbf"` \| `"matern"` \| `"periodic"` \| `"rational_quadratic"` \| `"constant"`; `lengthScale?`: `number`; `variance?`: `number`; `period?`: `number`; `nu?`: `number`; `alpha?`: `number` \| `number`[]; `normalizeY?`: `boolean`; `optimize?`: `boolean`; `nRestarts?`: `number`; `randomState?`: `number`; \} | - |
| `opts.kernel?` | \| [`Kernel`](#kernel) \| `"rbf"` \| `"matern"` \| `"periodic"` \| `"rational_quadratic"` \| `"constant"` | A kernel, or a name built with the options below |
| `opts.lengthScale?` | `number` | Named kernel: length scale |
| `opts.variance?` | `number` | Named kernel: signal variance (alias `amplitude`) |
| `opts.period?` | `number` | `'periodic'`: period |
| `opts.nu?` | `number` | `'matern'`: 0.5, 1.5, 2.5 or Infinity |
| `opts.alpha?` | `number` \| `number`[] | Known noise variance on the diagonal of K, a scalar or one per observation (alias `noiseLevel`); a scalar is also `'rational_quadratic'`'s alpha |
| `opts.normalizeY?` | `boolean` | Standardize y for the fit; outputs on y's scale (alias `normalize_y`) |
| `opts.optimize?` | `boolean` | Fit the kernel's hyperparameters (also `optimizer` set to anything but false/null) |
| `opts.nRestarts?` | `number` | Random restarts of the optimizer (alias `nRestartsOptimizer`) |
| `opts.randomState?` | `number` | Seed of the restarts (alias `seed`) |

#### Methods

##### fit()

```ts
fit(
   X, 
   y?, 
   opts?): GaussianProcessRegressor;
```

Fit to `X` (n × d) and `y`, or to a table `{ X: columns, y: column, data }`.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | - |
| `y?` | `number`[] \| `null` | `null` | - |
| `opts?` | \{ `alpha?`: `number` \| `number`[]; \} | `{}` | - |
| `opts.alpha?` | `number` \| `number`[] | `undefined` | Known noise variance, replacing the constructor's |

###### Returns

[`GaussianProcessRegressor`](#gaussianprocessregressor)

##### logMarginalLikelihood()

```ts
logMarginalLikelihood(): number;
```

Log marginal likelihood of the training data at the current
hyperparameters (after `fit`), `log p(y | X)`.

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

Posterior mean at `X` (m × d), with standard deviations or covariance on request.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | - |
| `opts?` | \{ `returnStd?`: `boolean`; `returnCov?`: `boolean`; \} | - |
| `opts.returnStd?` | `boolean` | - |
| `opts.returnCov?` | `boolean` | The m × m posterior covariance |

###### Returns

  \| `number`[]
  \| \{
  `mean`: `number`[];
  `std?`: `number`[];
  `covariance?`: `number`[][];
\}

The means, or `{ mean, std, covariance }` when either option is set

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
   seed?): number[][];
```

Draws from the posterior at `X`.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `number`[][] | `undefined` | - |
| `nSamples?` | `number` | `1` | - |
| `seed?` | `number` \| `null` | `null` | Seed; `Math.random` without one |

###### Returns

`number`[][]

`nSamples` arrays, one value per row of `X`

##### samplePrior()

```ts
samplePrior(
   X, 
   nSamples?, 
   seed?): number[][];
```

Draws from the prior (the kernel alone, no fit needed) at `X`.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `number`[][] | `undefined` | - |
| `nSamples?` | `number` | `1` | - |
| `seed?` | `number` \| `null` | `null` | - |

###### Returns

`number`[][]

`nSamples` arrays, one value per row of `X`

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

Rebuild a regressor from `toJSON()` output, with any of ds's kernels
(sums included); a custom `Kernel` subclass cannot be rebuilt.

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

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts?` | \{ `nEstimators?`: `number`; `learningRate?`: `number`; `maxDepth?`: `number`; `minSamplesSplit?`: `number`; `minSamplesLeaf?`: `number`; `minGain?`: `number`; `subsample?`: `number`; `maxFeatures?`: `number` \| `null`; `seed?`: `number` \| `null`; \} | - |
| `opts.nEstimators?` | `number` | Boosting stages |
| `opts.learningRate?` | `number` | Shrinkage of each stage |
| `opts.maxDepth?` | `number` | Depth of each tree |
| `opts.minSamplesSplit?` | `number` | - |
| `opts.minSamplesLeaf?` | `number` | - |
| `opts.minGain?` | `number` | Smallest impurity decrease for a split |
| `opts.subsample?` | `number` | Fraction of rows drawn, without replacement, per stage |
| `opts.maxFeatures?` | `number` \| `null` | Features drawn per split (null: all) |
| `opts.seed?` | `number` \| `null` | Seed; `null` uses `Math.random` |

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
| `X` | `Object` \| `number`[][] | `undefined` | Feature matrix (n samples × p features), or `{ X, y, data }` |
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
| `X` | `Object` \| `number`[][] | Feature matrix, or `{ data }` |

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

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts?` | \{ `nEstimators?`: `number`; `learningRate?`: `number`; `maxDepth?`: `number`; `minSamplesSplit?`: `number`; `minSamplesLeaf?`: `number`; `minGain?`: `number`; `subsample?`: `number`; `maxFeatures?`: `number` \| `null`; `seed?`: `number` \| `null`; \} | - |
| `opts.nEstimators?` | `number` | Boosting stages |
| `opts.learningRate?` | `number` | Shrinkage of each stage |
| `opts.maxDepth?` | `number` | Depth of each tree |
| `opts.minSamplesSplit?` | `number` | - |
| `opts.minSamplesLeaf?` | `number` | - |
| `opts.minGain?` | `number` | Smallest impurity decrease for a split |
| `opts.subsample?` | `number` | Fraction of rows drawn, without replacement, per stage |
| `opts.maxFeatures?` | `number` \| `null` | Features drawn per split (null: all) |
| `opts.seed?` | `number` \| `null` | Seed; `null` uses `Math.random` |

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
| `X` | `Object` \| `number`[][] | `undefined` | Feature matrix (n samples × p features), or `{ X, y, data }` |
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
| `X` | `Object` \| `number`[][] | Feature matrix, or `{ data }` |

###### Returns

`number`[] \| `string`[]

Predicted class labels

##### predictProba()

```ts
predictProba(X): Object[];
```

Predict class probabilities

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix, or `{ data }` |

###### Returns

`Object`[]

One object per row keyed by class label

***

### HCA

Agglomerative hierarchical clustering on Euclidean distances.

Fit on numeric rows, `fit(X)`, or on a table (an array of row objects, or an
Arquero table), `fit({ data, columns })`. After `fit`: `model` (`{ dendrogram,
linkage, n }`, each merge `{ cluster1, cluster2, distance, size }`; pass it to
`plot.plotHCA`), and `labels` when `k` is set. Time grows as n³.

Inherited from `Estimator`: `load()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`, `transform()`.

#### Extends

- `Estimator`

#### Constructors

##### Constructor

```ts
new HCA(params?): HCA;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params?` | \{ `linkage?`: `"single"` \| `"average"` \| `"complete"` \| `"ward"`; `k?`: `number` \| `null`; `omit_missing?`: `boolean`; \} | - |
| `params.linkage?` | `"single"` \| `"average"` \| `"complete"` \| `"ward"` | - |
| `params.k?` | `number` \| `null` | Cut into `k` clusters after fitting, setting `labels` |
| `params.omit_missing?` | `boolean` | Table fits: drop rows missing a value in `columns` |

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
| `opts?` | \{ `linkage?`: `"single"` \| `"average"` \| `"complete"` \| `"ward"`; `omit_missing?`: `boolean`; `k?`: `number`; \} | Optional fitting overrides. |
| `opts.linkage?` | `"single"` \| `"average"` \| `"complete"` \| `"ward"` | Linkage method. |
| `opts.omit_missing?` | `boolean` | Whether to drop rows with missing values. |
| `opts.k?` | `number` | Optional number of clusters to cut the dendrogram into after fitting. |

###### Returns

[`HCA`](#hca)

The fitted estimator (for chaining).

##### cut()

```ts
cut(k): number[];
```

Flat clusters: the dendrogram cut into `k` clusters.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `k` | `number` | Number of clusters, 1 to n |

###### Returns

`number`[]

Cluster label per row

##### cutHeight()

```ts
cutHeight(height): number[];
```

Flat clusters: the merges up to distance `height`.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `height` | `number` | Merge distance threshold |

###### Returns

`number`[]

Cluster label per row

##### summary()

```ts
summary(): Object;
```

The fit in one object: `{ linkage, n, merges, maxDistance }`, and `k`, `nClusters` when `k` is set.

###### Returns

`Object`

##### toJSON()

```ts
toJSON(): Object;
```

The fitted model as a plain object; `HCA.fromJSON` restores it.

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(obj?): HCA;
```

An estimator from `toJSON()`'s object: built with its parameters, then
given the saved fields. (An object from an older version, with `state`
instead of `fields`, restores the parameters and that state only.)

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
| `params?` | \{ `minClusterSize?`: `number`; `minSamples?`: `number` \| `null`; `metric?`: `"euclidean"` \| `"manhattan"` \| `"chebyshev"`; `alpha?`: `number`; `clusterSelectionMethod?`: `"eom"` \| `"leaf"`; `clusterSelectionEpsilon?`: `number`; `allowSingleCluster?`: `boolean`; `maxClusterSize?`: `number` \| `null`; \} | - |
| `params.minClusterSize?` | `number` | Smallest group counted as a cluster. |
| `params.minSamples?` | `number` \| `null` | Neighbours defining a point's core distance, the point itself included; null means `minClusterSize`. |
| `params.metric?` | `"euclidean"` \| `"manhattan"` \| `"chebyshev"` | - |
| `params.alpha?` | `number` | Distances are divided by alpha in the mutual reachability. |
| `params.clusterSelectionMethod?` | `"eom"` \| `"leaf"` | Excess of mass, or the leaves. |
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

K-means clustering (Lloyd's algorithm, k-means++ start, Euclidean distance).

Fit on numeric rows, `fit(X)`, or on a table (an array of row objects, or an
Arquero table), `fit({ data, columns })`. After `fit`: `labels` (cluster per
row, 0 to k - 1), `centroids`, `inertia` (within-cluster sum of squares),
`iterations`, `converged` (all also in `model`).

Inherited from `Estimator`: `load()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `transform()`.

#### Example

```ts
const rows = [{ x: 1, y: 1.1 }, { x: 1.2, y: 0.9 }, { x: 1, y: 1.1 },
  { x: 5, y: 5.1 }, { x: 5.1, y: 4.9 }, { x: 5, y: 5.1 }];
const km = new ml.KMeans({ k: 2, seed: 1 });
km.fit({ data: rows, columns: ['x', 'y'] });
km.labels;                    // [0, 0, 0, 1, 1, 1]
km.centroids;                 // [[1.07, 1.03], [5.03, 5.03]]
km.predict([[1, 1], [5, 5]]); // [0, 1]
```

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
| `params?` | \{ `k?`: `number`; `maxIter?`: `number`; `tol?`: `number`; `seed?`: `number` \| `null`; \} | - |
| `params.k?` | `number` | Number of clusters |
| `params.maxIter?` | `number` | Maximum iterations |
| `params.tol?` | `number` | Stop when the inertia changes by less than this |
| `params.seed?` | `number` \| `null` | Seed of the k-means++ start; `null` uses `Math.random` |

#### Methods

##### fit()

```ts
fit(X, opts?): KMeans;
```

Fit the model: `fit(X)` on numeric rows, or `fit({ data, columns })` on a table
(rows missing a value in `columns` are dropped). One run from one k-means++ start.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Numeric rows, or `{ data, columns }` (may also override `k`, ...) |
| `opts?` | \{ `k?`: `number`; `maxIter?`: `number`; `tol?`: `number`; `seed?`: `number` \| `null`; \} | Overrides, with numeric rows |
| `opts.k?` | `number` | - |
| `opts.maxIter?` | `number` | - |
| `opts.tol?` | `number` | - |
| `opts.seed?` | `number` \| `null` | - |

###### Returns

[`KMeans`](#kmeans)

##### predict()

```ts
predict(X): number[];
```

Nearest centroid of each new row.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Numeric rows, or `{ data, columns }` |

###### Returns

`number`[]

Cluster labels

##### silhouetteScore()

```ts
silhouetteScore(X, labels?): number;
```

Mean silhouette width of a clustering of `X`, by default the fitted labels.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | Numeric rows, or `{ data, columns }` |
| `labels?` | `number`[] \| `null` | `null` | Cluster labels; defaults to `labels` |

###### Returns

`number`

Between -1 and 1; higher is better separated

##### summary()

```ts
summary(): object;
```

The fit in one object.

###### Returns

`object`

###### k

```ts
k: number;
```

###### iterations

```ts
iterations: number;
```

###### inertia

```ts
inertia: number;
```

###### converged

```ts
converged: boolean;
```

###### centroids

```ts
centroids: number[][];
```

##### toJSON()

```ts
toJSON(): Object;
```

The fitted model as a plain object; `KMeans.fromJSON` restores it.

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(obj?): KMeans;
```

An estimator from `toJSON()`'s object: built with its parameters, then
given the saved fields. (An object from an older version, with `state`
instead of `fields`, restores the parameters and that state only.)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | \{ \} | - |

***

### KNNClassifier

k-nearest-neighbours classifier: (weighted) vote of the k closest training rows.

Fit on arrays, `fit(X, y)`, or on a table (an array of row objects, or an
Arquero table), `fit({ X: ['x1', 'x2'], y: 'label', data })`;
`predict({ data })` then reads the same columns. String labels come back as
strings; `classes_` lists the classes in sorted order, as scikit-learn's,
and a tied vote goes to the first of them.

Inherited from `Classifier`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Extends

- `Classifier`

#### Constructors

##### Constructor

```ts
new KNNClassifier(opts?): KNNClassifier;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts?` | \{ `k?`: `number`; `weights?`: `"uniform"` \| `"distance"`; `algorithm?`: `"auto"` \| `"kd_tree"` \| `"brute"`; `metric?`: \| `Function` \| `"euclidean"` \| `"manhattan"` \| `"chebyshev"` \| `"minkowski"` \| `"cosine"` \| `"hamming"` \| `"canberra"` \| `"gower"`; `p?`: `number`; \} | - |
| `opts.k?` | `number` | Number of neighbours |
| `opts.weights?` | `"uniform"` \| `"distance"` | Neighbour weights; `'distance'` weighs by 1 / distance, and where some neighbours are at distance zero, only they count (weight 1 each), as scikit-learn |
| `opts.algorithm?` | `"auto"` \| `"kd_tree"` \| `"brute"` | `'auto'` uses a KD-tree for Euclidean distance and over 30 rows |
| `opts.metric?` | \| `Function` \| `"euclidean"` \| `"manhattan"` \| `"chebyshev"` \| `"minkowski"` \| `"cosine"` \| `"hamming"` \| `"canberra"` \| `"gower"` | Distance, or `(a, b) => number` |
| `opts.p?` | `number` | Minkowski power |

#### Methods

##### fit()

```ts
fit(X, y?): KNNClassifier;
```

Fit the classifier by storing the training data.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | Feature matrix (n samples × p features), or `{ X, y, data }` |
| `y?` | `number`[] \| `string`[] | `null` | Class labels |

###### Returns

[`KNNClassifier`](#knnclassifier)

The fitted estimator (for chaining)

##### predict()

```ts
predict(X, options?): number[] | string[];
```

Predict class labels for samples in X by majority (weighted) vote; a tie
goes to the first class of `classes_` (sorted order), as scikit-learn.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix, or `{ data }` |
| `options?` | \{ `decode?`: `boolean`; \} | Prediction options |
| `options.decode?` | `boolean` | Decode numeric predictions back to original labels (defaults to true when a label encoder is present) |

###### Returns

`number`[] \| `string`[]

Predicted class labels

##### predictProba()

```ts
predictProba(X, options?): object[];
```

Class probabilities: the neighbours' (weighted) vote shares.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix, or `{ data }` |
| `options?` | \{ `decode?`: `boolean`; \} | - |
| `options.decode?` | `boolean` | Key by original label (default when labels were encoded) |

###### Returns

`object`[]

One object per row, keyed by class in `classes_` order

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

k-nearest-neighbours regressor: (weighted) mean of the k closest training rows.

Fit on arrays, `fit(X, y)`, or on a table, `fit({ X: ['x1', 'x2'], y: 'y', data })`;
`predict({ data })` then reads the same columns.

Inherited from `Regressor`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Extends

- `Regressor`

#### Constructors

##### Constructor

```ts
new KNNRegressor(opts?): KNNRegressor;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts?` | \{ `k?`: `number`; `weights?`: `"uniform"` \| `"distance"`; `algorithm?`: `"auto"` \| `"kd_tree"` \| `"brute"`; `metric?`: \| `Function` \| `"euclidean"` \| `"manhattan"` \| `"chebyshev"` \| `"minkowski"` \| `"cosine"` \| `"hamming"` \| `"canberra"` \| `"gower"`; `p?`: `number`; \} | - |
| `opts.k?` | `number` | Number of neighbours |
| `opts.weights?` | `"uniform"` \| `"distance"` | Neighbour weights; `'distance'` weighs by 1 / distance, and where some neighbours are at distance zero, only they count (weight 1 each), as scikit-learn |
| `opts.algorithm?` | `"auto"` \| `"kd_tree"` \| `"brute"` | `'auto'` uses a KD-tree for Euclidean distance and over 30 rows |
| `opts.metric?` | \| `Function` \| `"euclidean"` \| `"manhattan"` \| `"chebyshev"` \| `"minkowski"` \| `"cosine"` \| `"hamming"` \| `"canberra"` \| `"gower"` | Distance, or `(a, b) => number` |
| `opts.p?` | `number` | Minkowski power |

#### Methods

##### fit()

```ts
fit(X, y?): KNNRegressor;
```

Fit the regressor by storing the training data.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | Feature matrix (n samples × p features), or `{ X, y, data }` |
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
| `X` | `Object` \| `number`[][] | Feature matrix, or `{ data }` |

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

Multilayer perceptron regressor (mean squared error), on `@tangent.to/nn`.

Fit on arrays, `fit(X, y)` (y a vector, or rows for several outputs), or on
a table (an array of row objects, or an Arquero table), `fit({ X: ['x1',
'x2'], y: 'y', data })`; give `predict` the columns too, `predict({ X, data })`.
Inside `crossValidate` or a search with `workers`, its fits run in workers.
After `fit`: `history` (losses), `summary()`, `model` (the nn model).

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
| `params.activation?` | `string` | of the hidden layers: an nn activation ('relu', 'tanh', 'sigmoid', ...) |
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

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | Feature matrix, or the spec (which may also override options) |
| `y?` | `number`[] \| `number`[][] \| `null` | `null` | Targets |
| `opts?` | `Object` | `{}` | Options overriding the constructor's for this fit |

###### Returns

[`MLPRegressor`](#mlpregressor)

##### predict()

```ts
predict(X, options?): any;
```

Predict: a flat array for one output, rows otherwise. With
`{ samples: k }` and a dropout rate, Monte Carlo dropout's
`{ mean, std, epistemic, aleatoric }`.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix, or `{ X: columns, data }` |
| `options?` | `Object` | Passed to the nn model's `predict`, e.g. `{ samples }` |

###### Returns

`any`

##### predictGradient()

```ts
predictGradient(x): any;
```

d prediction / d x at one row, on the target scale.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number`[] | - |

###### Returns

`any`

##### evaluate()

```ts
evaluate(X, y): number;
```

Mean squared error on the target scale.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | - |
| `y` | `number`[] \| `number`[][] | - |

###### Returns

`number`

##### summary()

```ts
summary(): Object;
```

The training run: `{ epochs, layerSizes, finalLoss, initialLoss, losses, stopped, network }`.

###### Returns

`Object`

##### toJSON()

```ts
toJSON(): Object;
```

The fitted network as a plain object; `MLPRegressor.fromJSON` restores it.

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(obj?): MLPRegressor;
```

An estimator from `toJSON()`'s object: built with its parameters, then
given the saved fields. (An object from an older version, with `state`
instead of `fields`, restores the parameters and that state only.)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | \{ \} | - |

***

### PolynomialRegressor

Polynomial regression of y on one predictor: least squares on x, x², ..., x^degree.

Fit on arrays, `fit(x, y)` (x a vector or one-column rows), or on a table,
`fit({ X: ['x'], y: 'y', data })`; give `predict` the column too,
`predict({ X: ['x'], data })`. After `fit`: `coef` (intercept first) and
`model` (`{ coefficients, degree, fitted, residuals, rSquared, adjRSquared, se }`).

Inherited from `Regressor`: `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `transform()`.

#### Extends

- `Regressor`

#### Constructors

##### Constructor

```ts
new PolynomialRegressor(params?): PolynomialRegressor;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params?` | \{ `degree?`: `number`; `intercept?`: `boolean`; `omit_missing?`: `boolean`; \} | - |
| `params.degree?` | `number` | - |
| `params.intercept?` | `boolean` | - |
| `params.omit_missing?` | `boolean` | Table fits: drop rows with a missing value |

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
summary(): Object;
```

A copy of `model`.

###### Returns

`Object`

##### toJSON()

```ts
toJSON(): Object;
```

The fitted model as a plain object; `PolynomialRegressor.fromJSON` restores it.

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(obj?): PolynomialRegressor;
```

An estimator from `toJSON()`'s object: built with its parameters, then
given the saved fields. (An object from an older version, with `state`
instead of `fields`, restores the parameters and that state only.)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | \{ \} | - |

***

### RandomForestClassifier

Random forest classifier: bootstrapped CART trees (Gini); `predictProba`
averages the trees' leaf class shares and `predict` takes its most
probable class (the first of `classes_` on a tie), as scikit-learn's.

Fit on arrays, `fit(X, y, sampleWeight)`, or on a table (an array of row
objects, or an Arquero table), `fit({ X: ['x1', 'x2'], y: 'label', data })`;
`predict({ data })` then reads the same columns. String labels come back as
strings. After `fit`: `featureImportances`, `classes_`, `oobScore`.

Inherited from `Classifier`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Example

```ts
const rows = [
  { bill: 39.1, flipper: 181, species: 'Adelie' }, { bill: 39.5, flipper: 186, species: 'Adelie' },
  { bill: 40.3, flipper: 195, species: 'Adelie' }, { bill: 46.1, flipper: 211, species: 'Gentoo' },
  { bill: 50.0, flipper: 230, species: 'Gentoo' }, { bill: 48.7, flipper: 210, species: 'Gentoo' },
];
const rf = new ml.RandomForestClassifier({ nEstimators: 100, seed: 1 });
rf.fit({ X: ['bill', 'flipper'], y: 'species', data: rows });
rf.predict({ data: [{ bill: 38, flipper: 185 }, { bill: 49, flipper: 220 }] }); // ['Adelie', 'Gentoo']
rf.featureImportances; // [0.61, 0.39]
```

#### Extends

- `Classifier`

#### Constructors

##### Constructor

```ts
new RandomForestClassifier(opts?): RandomForestClassifier;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts?` | \{ `nEstimators?`: `number`; `maxDepth?`: `number`; `minSamplesSplit?`: `number`; `maxFeatures?`: `number` \| `null`; `minImpurityDecrease?`: `number`; `maxSamples?`: `number` \| `null`; `classWeight?`: \| `"balanced"` \| \{ \} \| `null`; `warmStart?`: `boolean`; `oobScore?`: `boolean`; `seed?`: `number` \| `null`; \} | - |
| `opts.nEstimators?` | `number` | Number of trees |
| `opts.maxDepth?` | `number` | - |
| `opts.minSamplesSplit?` | `number` | Smallest node that is split |
| `opts.maxFeatures?` | `number` \| `null` | Features drawn per split; null: floor(sqrt(p)) |
| `opts.minImpurityDecrease?` | `number` | Smallest impurity decrease for a split |
| `opts.maxSamples?` | `number` \| `null` | Bootstrap sample size (null: n) |
| `opts.classWeight?` | \| `"balanced"` \| \{ \} \| `null` | Class weights in the bootstrap draws, keyed by class label |
| `opts.warmStart?` | `boolean` | Keep the trees of the previous fit and add up to `nEstimators` |
| `opts.oobScore?` | `boolean` | Compute the out-of-bag score (`oobScore` getter) |
| `opts.seed?` | `number` \| `null` | Seed; `null` uses `Math.random` |

#### Accessors

##### featureImportances

###### Get Signature

```ts
get featureImportances(): any[] | number[] | null;
```

Mean decrease in impurity of each feature, summing to 1.

###### Returns

`any`[] \| `number`[] \| `null`

##### oobScore

###### Get Signature

```ts
get oobScore(): number | null;
```

Out-of-bag accuracy; needs `oobScore: true`, else throws.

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
| `X` | `Object` \| `number`[][] | `undefined` | Feature matrix (n samples × p features), or `{ X, y, data }` |
| `y?` | `number`[] \| `string`[] | `null` | Class labels |
| `sampleWeight?` | `number`[] \| `null` | `null` | Per-sample weights of the bootstrap draws |

###### Returns

[`RandomForestClassifier`](#randomforestclassifier)

The fitted estimator (for chaining)

##### predict()

```ts
predict(X): number[] | string[];
```

Predict class labels for samples in X: the class of highest
`predictProba` (the first in `classes_` order on a tie), as
scikit-learn's RandomForestClassifier, so the two always agree.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix, or `{ data }` |

###### Returns

`number`[] \| `string`[]

Predicted class labels

##### predictProba()

```ts
predictProba(X): object[];
```

Class probabilities: the trees' leaf distributions, averaged.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix, or `{ data }` |

###### Returns

`object`[]

One object per row, keyed by class label in `classes_` order

##### apply()

```ts
apply(X): any[][];
```

Leaf index of each row in each tree (rows × trees).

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

Nodes each row passes through, per tree.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `X` | `any` |

###### Returns

`any`[][][]

***

### RandomForestRegressor

Random forest regressor: bootstrapped CART trees (MSE), mean prediction.

Fit on arrays, `fit(X, y, sampleWeight)`, or on a table, `fit({ X: ['x1', 'x2'],
y: 'y', data })`; `predict({ data })` then reads the same columns. `score`
gives R²; after `fit`: `featureImportances`, `oobScore`.

Inherited from `Regressor`: `fromJSON()`, `load()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Extends

- `Regressor`

#### Constructors

##### Constructor

```ts
new RandomForestRegressor(opts?): RandomForestRegressor;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts?` | \{ `nEstimators?`: `number`; `maxDepth?`: `number`; `minSamplesSplit?`: `number`; `maxFeatures?`: `number` \| `null`; `minImpurityDecrease?`: `number`; `maxSamples?`: `number` \| `null`; `warmStart?`: `boolean`; `oobScore?`: `boolean`; `seed?`: `number` \| `null`; \} | - |
| `opts.nEstimators?` | `number` | Number of trees |
| `opts.maxDepth?` | `number` | - |
| `opts.minSamplesSplit?` | `number` | Smallest node that is split |
| `opts.maxFeatures?` | `number` \| `null` | Features drawn per split; null: floor(p / 3) |
| `opts.minImpurityDecrease?` | `number` | Smallest impurity decrease for a split |
| `opts.maxSamples?` | `number` \| `null` | Bootstrap sample size (null: n) |
| `opts.warmStart?` | `boolean` | Keep the trees of the previous fit and add up to `nEstimators` |
| `opts.oobScore?` | `boolean` | Compute the out-of-bag score (`oobScore` getter) |
| `opts.seed?` | `number` \| `null` | Seed; `null` uses `Math.random` |

#### Accessors

##### featureImportances

###### Get Signature

```ts
get featureImportances(): any[] | number[] | null;
```

Mean decrease in impurity of each feature, summing to 1.

###### Returns

`any`[] \| `number`[] \| `null`

##### oobScore

###### Get Signature

```ts
get oobScore(): number | null;
```

Out-of-bag R²; needs `oobScore: true`, else throws.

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
| `X` | `Object` \| `number`[][] | `undefined` | Feature matrix (n samples × p features), or `{ X, y, data }` |
| `y?` | `number`[] | `null` | Target values |
| `sampleWeight?` | `number`[] \| `null` | `null` | Per-sample weights of the bootstrap draws |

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
| `X` | `Object` \| `number`[][] | Feature matrix, or `{ data }` |

###### Returns

`number`[]

Predicted target values

##### apply()

```ts
apply(X): any[][];
```

Leaf index of each row in each tree (rows × trees).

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

Nodes each row passes through, per tree.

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

Base class of the Gaussian-process kernels: `call(X1, X2)` gives the
covariance matrix; subclasses implement `compute(x1, x2)`.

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

Constant kernel: the same covariance `value` for every pair of inputs, a
constant offset when added with `SumKernel` (there is no product kernel;
other kernels scale with their `variance`).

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
| `valueOrOpts?` | \| `number` \| \{ `value?`: `number`; `amplitude?`: `number`; \} | `1.0` | The constant (`amplitude` is an alias) |

#### Methods

##### compute()

```ts
compute(): number;
```

###### Returns

`number`

##### getParams()

```ts
getParams(): Object;
```

###### Returns

`Object`

##### setParams()

```ts
setParams(params): void;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `value?`: `number`; `amplitude?`: `number`; \} | - |
| `params.value?` | `number` | - |
| `params.amplitude?` | `number` | - |

###### Returns

`void`

***

### DotProduct

Dot-product (linear) kernel, `sigma0² + x1 · x2`: added to a `Matern` or
`RBF` with `SumKernel`, it gives a global linear trend, as scikit-learn's
`DotProduct`.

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
| `sigma0OrOpts?` | \| `number` \| \{ `sigma0?`: `number`; `sigma_0?`: `number`; \} | `1.0` | Inhomogeneity `sigma0`, or `{ sigma0 }` |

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
getParams(): Object;
```

###### Returns

`Object`

##### setParams()

```ts
setParams(params?): void;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `sigma0?`: `number`; `sigma_0?`: `number`; \} | - |
| `params.sigma0?` | `number` | - |
| `params.sigma_0?` | `number` | - |

###### Returns

`void`

***

### Matern

Matérn kernel with smoothness `nu` of 0.5, 1.5, 2.5 or Infinity (the RBF),
as scikit-learn's `Matern`.

Inherited from `Kernel`: `call()`, `clone()`.

#### Example

```ts
new Matern(1.0, 2.5)                                              // lengthScale, nu
new Matern({ lengthScale: [1, 1, 3], blocks: [0, 0, 1, 1, 2], nu: 1.5 }) // 5 inputs, 3 length scales
```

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
| `lengthScaleOrOpts?` | `number` \| `Object` \| `number`[] | `1.0` | A length scale (an array: one per input dimension), or options |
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
getParams(): Object;
```

###### Returns

`Object`

##### setParams()

```ts
setParams(params): void;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `lengthScale?`: `number` \| `number`[]; `nu?`: `number`; `variance?`: `number`; `amplitude?`: `number`; \} | - |
| `params.lengthScale?` | `number` \| `number`[] | - |
| `params.nu?` | `number` | - |
| `params.variance?` | `number` | - |
| `params.amplitude?` | `number` | - |

###### Returns

`void`

***

### Periodic

Periodic kernel for repeating patterns:
`variance * exp(-2 sin²(π ||x1 - x2|| / period) / lengthScale²)`.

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
| `lengthScale?` | `number` | `1.0` | Smoothness within a period |
| `period?` | `number` | `1.0` | Distance between repetitions |
| `variance?` | `number` | `1.0` | Signal variance |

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
getParams(): Object;
```

###### Returns

`Object`

##### setParams()

```ts
setParams(params): void;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `lengthScale?`: `number`; `period?`: `number`; `variance?`: `number`; \} | - |
| `params.lengthScale?` | `number` | - |
| `params.period?` | `number` | - |
| `params.variance?` | `number` | - |

###### Returns

`void`

***

### RationalQuadratic

Rational quadratic kernel, a mixture of RBF length scales:
`variance * (1 + ||x1 - x2||² / (2 alpha lengthScale²))^(-alpha)`; the RBF as alpha → ∞.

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
| `lengthScaleOrOpts?` | \| `number` \| \{ `lengthScale?`: `number`; `alpha?`: `number`; `variance?`: `number`; `amplitude?`: `number`; \} | `1.0` | Length scale, or options (`amplitude` is `variance`) |
| `alpha?` | `number` | `1.0` | Mixture parameter |
| `variance?` | `number` | `1.0` | Signal variance |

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
getParams(): Object;
```

###### Returns

`Object`

##### setParams()

```ts
setParams(params): void;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `lengthScale?`: `number`; `alpha?`: `number`; `variance?`: `number`; `amplitude?`: `number`; \} | - |
| `params.lengthScale?` | `number` | - |
| `params.alpha?` | `number` | - |
| `params.variance?` | `number` | - |
| `params.amplitude?` | `number` | - |

###### Returns

`void`

***

### RBF

Radial basis function (squared exponential) kernel for
`GaussianProcessRegressor`: `variance * exp(-||x1 - x2||² / (2 lengthScale²))`.

Inherited from `Kernel`: `call()`, `clone()`.

#### Example

```ts
new RBF(1.0, 1.0)                               // lengthScale, variance
new RBF({ lengthScale: [1, 2], variance: 0.5 }) // one length scale per input (ARD)
```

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
| `lengthScaleOrOpts?` | \| `number` \| `number`[] \| \{ `lengthScale?`: `number` \| `number`[]; `variance?`: `number`; `amplitude?`: `number`; `blocks?`: `number`[]; `lengthScaleBounds?`: `number`[]; `varianceBounds?`: `number`[]; \} | `1.0` | Length scale (an array: one per input dimension), or options: `amplitude` is `variance`, `blocks` as in `Matern`, bounds `[low, high]` for `optimize` |
| `variance?` | `number` | `1.0` | Signal variance |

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
getParams(): Object;
```

###### Returns

`Object`

##### setParams()

```ts
setParams(params): void;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `lengthScale?`: `number` \| `number`[]; `variance?`: `number`; `amplitude?`: `number`; \} | - |
| `params.lengthScale?` | `number` \| `number`[] | - |
| `params.variance?` | `number` | - |
| `params.amplitude?` | `number` | - |

###### Returns

`void`

***

### SumKernel

Sum of kernels, such as `RBF` + `WhiteKernel` (learned noise) or `Matern` +
`DotProduct` (trend).

Inherited from `Kernel`: `clone()`.

#### Example

```ts
new SumKernel({ kernels: [new RBF(1, 1), new WhiteKernel(0.1)] })
```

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
| `opts.kernels` | [`Kernel`](#kernel)[] | Kernel instances, at least one |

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

The summed covariance matrix, `K(X1, X1)` when `X2` is omitted.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X1` | `number`[][] | `undefined` | - |
| `X2?` | `number`[][] \| `null` | `null` | - |

###### Returns

[`Matrix`](/api/core/linalg#matrix)

##### getParams()

```ts
getParams(): object;
```

###### Returns

`object`

###### kernels

```ts
kernels: object[];
```

##### setParams()

```ts
setParams(params): void;
```

Throws if given `kernels`: the children cannot be replaced.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | `Object` | - |

###### Returns

`void`

***

### WhiteKernel

White-noise kernel, `noiseLevel` on the diagonal of K(X, X) only: noise
estimated from the data (with `optimize: true`), where the regressor's
`alpha` is noise known and fixed, as scikit-learn's `WhiteKernel`.

Being in the kernel, the noise enters `predict(X, { returnStd: true })`:
the std is that of a new observation, not of the latent function.

Inherited from `Kernel`: `clone()`.

#### Example

```ts
new GaussianProcessRegressor({
  kernel: new SumKernel({ kernels: [new RBF(1.0, 1.0), new WhiteKernel(0.1)] }),
  optimize: true,
});
```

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
| `noiseLevelOrOpts?` | \| `number` \| \{ `noiseLevel?`: `number`; `noiseLevelBounds?`: `number`[]; \} | `1.0` | Noise variance, or options (aliases `noise_level`, `variance`, `noise_level_bounds`); `noiseLevelBounds` is `[low, high]` for `optimize`, a floor keeping many ARD length scales from driving the noise to zero |

#### Methods

##### compute()

```ts
compute(x1, x2): number;
```

`noiseLevel` when `x1` and `x2` are the same array (the same observation), else 0.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x1` | `number`[] | - |
| `x2` | `number`[] | - |

###### Returns

`number`

##### call()

```ts
call(X1, X2?): Matrix;
```

`noiseLevel · I` for K(X1, X1) (no `X2`), zeros for a cross-covariance.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X1` | `number`[][] | `undefined` | - |
| `X2?` | `number`[][] \| `null` | `null` | - |

###### Returns

[`Matrix`](/api/core/linalg#matrix)

##### getParams()

```ts
getParams(): Object;
```

###### Returns

`Object`

##### setParams()

```ts
setParams(params): void;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params` | \{ `noiseLevel?`: `number`; `noise_level?`: `number`; `variance?`: `number`; \} | - |
| `params.noiseLevel?` | `number` | - |
| `params.noise_level?` | `number` | - |
| `params.variance?` | `number` | - |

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

Chain of transformers ending in an estimator: `fit` fits and transforms
through each step in turn, `predict` transforms and predicts with the last.

Inherited from `Estimator`: `load()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`.

#### Example

```ts
const pipe = new ml.Pipeline([new ml.preprocessing.StandardScaler(), new stats.GLM()], { columns: ['x1', 'x2'] });
pipe.fit(rows, rows.map((r) => r.y));   // rows: [{ x1, x2, y }, ...]
pipe.predict(newRows);
const restored = ml.Pipeline.load(pipe.save());   // save(): a JSON string
```

#### Extends

- `Estimator`

#### Constructors

##### Constructor

```ts
new Pipeline(steps, options?): Pipeline;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `steps` | `Object`[] | Objects with `fit`, then `transform` (all but the last) or `predict` (the last) |
| `options?` | \{ `columns?`: `string`[] \| `null`; \} | - |
| `options.columns?` | `string`[] \| `null` | Feature order: `fit`, `transform` and `predict` then take row objects (any field order; a missing feature throws) |

#### Methods

##### fit()

```ts
fit(X, y?): Pipeline;
```

Fit every step, each on the output of the previous one.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `any`[] | `undefined` | Feature matrix, or row objects with `columns` |
| `y?` | `any`[] \| `null` | `null` | - |

###### Returns

[`Pipeline`](#pipeline)

##### transform()

```ts
transform(X): any[];
```

Run `X` through every step's `transform`.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[] | Feature matrix, or row objects with `columns` |

###### Returns

`any`[]

##### fitTransform()

```ts
fitTransform(X, y?): any[];
```

`fit`, then `transform`.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `any`[] | `undefined` | - |
| `y?` | `any`[] \| `null` | `null` | - |

###### Returns

`any`[]

##### predict()

```ts
predict(X): any[];
```

Transform `X` through the steps and predict with the last.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[] | Feature matrix, or row objects with `columns` |

###### Returns

`any`[]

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
toJSON(): Object;
```

The fitted pipeline and its feature order as a plain object (`save()` gives
it as a JSON string). Steps may be any of ds's estimators and transformers
with `toJSON`, not objects of other classes.

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(json): Pipeline;
```

A fitted pipeline from `toJSON()`'s object (`Pipeline.load(string)` reads `save()`'s string).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `json` | `Object` | - |

***

### GridSearchCV

Grid search as an estimator: cross-validates `estimatorFn(params)` for each
combination of `paramGrid` on the same unshuffled k folds, then refits the
best (highest mean score) on all the data. A table's label column is
decoded, so the candidates fit and are scored on the labels and `predict`
returns labels. After `fit`: `bestParams`,
`bestScore`, `bestEstimator`, `cvResults` (`[{ params, meanScore, scores }]`),
`getResults()` (sorted), `predict()`. See also `ml.tuning.GridSearchCV`.

Inherited from `Estimator`: `fromJSON()`, `load()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

#### Example

```ts
const search = new ml.GridSearchCV((p) => new ml.KNNRegressor(p), { k: [1, 3, 5] }, ml.metrics.r2, 5);
search.fit(X, y);
search.bestParams;   // e.g. { k: 3 }
```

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

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `estimatorFn` | (`params`) => `any` | `undefined` | Builds an unfitted estimator from one combination |
| `paramGrid` | \{ \} | `undefined` | `{ name: [values] }` |
| `scoreFn` | (`yTrue`, `yPred`) => `number` | `undefined` | Higher is better (e.g. `ml.metrics.r2`) |
| `cv?` | `number` \| `object`[] | `5` | Number of folds, or the folds |
| `options?` | \{ `workers?`: `number` \| `"auto"`; \} | `{}` | - |
| `options.workers?` | `number` \| `"auto"` | `undefined` | Above 1 or 'auto': `fit` returns a Promise of `this`, and MLPRegressor fold fits (also in a Pipeline) run in workers through `nn.fitMany`, as the sequential fits |

#### Methods

##### fit()

```ts
fit(X, y?):
  | GridSearchCV
| Promise<GridSearchCV>;
```

Run the search.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | \| `any`[][] \| \{ `data`: `Object`[]; `X`: `string`[]; `y`: `string`; \} | Feature matrix, or a table |
| `y?` | `any`[] | - |

###### Returns

  \| [`GridSearchCV`](#gridsearchcv)
  \| `Promise`\<[`GridSearchCV`](#gridsearchcv)\>

A Promise with `workers`

##### predict()

```ts
predict(X): any[];
```

Predict with the refit best estimator: labels, also when `fit` read them
from a table column. After a table fit, a table `{ data }` is read with
the fit's columns.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any` | - |

###### Returns

`any`[]

##### getResults()

```ts
getResults(): object[];
```

Every combination's `{ params, meanScore, scores }`, best first.

###### Returns

`object`[]

***

### Recipe

Preprocessing steps declared by chaining (impute, encode, scale, filter,
reduce, resample, select, split), run with `prep()` and applied to new data
with `bake()`; every step's output stays inspectable.

As R's recipes: with `split()`, `prep()` splits the rows first, fits the
steps (scaling, imputation, PCA, ...) on the training rows only, then
applies them to the test rows as `bake()` does. Row filters (`clean`,
`removeOutliers`) and resampling (`upsample`, `downsample`) apply to the
training rows only: `bake()` and the test rows skip them (recipes'
`skip = TRUE`).

#### Example

```ts
const r = ml.recipe({ data: rows, X: ['age', 'price', 'category'], y: 'target' })
  .oneHot(['category'])
  .scale(['age', 'price'])
  .split({ ratio: 0.7, seed: 42 });
const { train, test, transformers, steps } = r.prep(); // train: { data, X, y }
const baked = r.bake(newRows);                         // { data, X, y, steps }
```

#### Constructors

##### Constructor

```ts
new Recipe(spec): Recipe;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `spec` | \{ `data`: `Object`[]; `X`: `string` \| `string`[]; `y?`: `string`; \} | - |
| `spec.data` | `Object`[] | Row objects |
| `spec.X` | `string` \| `string`[] | Feature columns |
| `spec.y?` | `string` | Target column |

#### Methods

##### parseNumeric()

```ts
parseNumeric(columns): Recipe;
```

Convert string columns to numbers.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### clean()

```ts
clean(validCategories): Recipe;
```

Drop rows whose value in a column is missing or not among the valid ones
(training rows only: `bake()` and the test rows skip this step).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `validCategories` | \{ \} | `{ column: [valid values] }` |

###### Returns

[`Recipe`](#recipe-3)

this

##### oneHot()

```ts
oneHot(columns, options?): Recipe;
```

One-hot encode categorical columns (they are replaced in `X` by the dummies).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | - |
| `options?` | \{ `dropFirst?`: `boolean`; `prefix?`: `boolean`; \} | - |
| `options.dropFirst?` | `boolean` | Drop the first category's column |
| `options.prefix?` | `boolean` | Name the dummies `column_category` |

###### Returns

[`Recipe`](#recipe-3)

this

##### scale()

```ts
scale(columns, options?): Recipe;
```

Scale numeric columns.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | - |
| `options?` | \{ `method?`: `"standard"` \| `"minmax"`; \} | - |
| `options.method?` | `"standard"` \| `"minmax"` | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### pca()

```ts
pca(options?): Recipe;
```

Replace columns by their principal components.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `columns`: `string`[]; `nComponents?`: `number` \| `null`; `scale?`: `boolean`; `center?`: `boolean`; \} | - |
| `options.columns` | `string`[] | - |
| `options.nComponents?` | `number` \| `null` | All when null |
| `options.scale?` | `boolean` | - |
| `options.center?` | `boolean` | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### lda()

```ts
lda(options?): Recipe;
```

Replace columns by their linear discriminants of `y`.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `columns`: `string`[]; `nComponents?`: `number` \| `null`; `scale?`: `boolean`; \} | - |
| `options.columns` | `string`[] | - |
| `options.nComponents?` | `number` \| `null` | - |
| `options.scale?` | `boolean` | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### rda()

```ts
rda(options?): Recipe;
```

Redundancy analysis of response columns on predictor columns, as new axis columns.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `response`: `string`[]; `predictors`: `string`[]; `nComponents?`: `number` \| `null`; `scale?`: `boolean`; \} | - |
| `options.response` | `string`[] | - |
| `options.predictors` | `string`[] | - |
| `options.nComponents?` | `number` \| `null` | - |
| `options.scale?` | `boolean` | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### imputeMean()

```ts
imputeMean(columns): Recipe;
```

Fill missing values with the column mean.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### imputeMedian()

```ts
imputeMedian(columns): Recipe;
```

Fill missing values with the column median.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### imputeMode()

```ts
imputeMode(columns): Recipe;
```

Fill missing values with the most frequent value.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### imputeKNN()

```ts
imputeKNN(columns, options?): Recipe;
```

Fill missing values from the k nearest neighbours.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | - |
| `options?` | \{ `k?`: `number`; \} | - |
| `options.k?` | `number` | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### imputeIterative()

```ts
imputeIterative(columns, options?): Recipe;
```

Fill missing values by chained equations (MICE).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | - |
| `options?` | \{ `maxIter?`: `number`; `tol?`: `number`; \} | - |
| `options.maxIter?` | `number` | - |
| `options.tol?` | `number` | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### removeOutliers()

```ts
removeOutliers(columns, options?): Recipe;
```

Drop the rows detected as outliers on these columns (training rows only:
`bake()` and the test rows skip this step).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | - |
| `options?` | \{ `method?`: `"isolation_forest"` \| `"lof"` \| `"mahalanobis"`; `contamination?`: `number`; \} | - |
| `options.method?` | `"isolation_forest"` \| `"lof"` \| `"mahalanobis"` | - |
| `options.contamination?` | `number` | Expected share of outliers |

###### Returns

[`Recipe`](#recipe-3)

this

##### clipOutliers()

```ts
clipOutliers(columns, options?): Recipe;
```

Clip values outside the quartiles ± `multiplier` × IQR.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | - |
| `options?` | \{ `multiplier?`: `number`; \} | - |
| `options.multiplier?` | `number` | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### createInteractions()

```ts
createInteractions(columns): Recipe;
```

Add the pairwise products of the columns (`a_x_b`).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### createPolynomial()

```ts
createPolynomial(columns, options?): Recipe;
```

Add powers of each column up to `degree` (`age^2`, ...).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `columns` | `string`[] | - |
| `options?` | \{ `degree?`: `number`; \} | - |
| `options.degree?` | `number` | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### binContinuous()

```ts
binContinuous(column, options?): Recipe;
```

Bin a numeric column into categories.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `column` | `string` | - |
| `options?` | \{ `bins?`: `number`; `labels?`: `string`[] \| `null`; \} | - |
| `options.bins?` | `number` | - |
| `options.labels?` | `string`[] \| `null` | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### upsample()

```ts
upsample(options?): Recipe;
```

Oversample minority classes of `y` by duplicating rows (training rows only:
`bake()` and the test rows skip this step).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options?` | \{ `targetRatio?`: `number`; `seed?`: `number` \| `null`; \} | - |
| `options.targetRatio?` | `number` | Minority size as a share of the majority's |
| `options.seed?` | `number` \| `null` | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### downsample()

```ts
downsample(options?): Recipe;
```

Undersample the majority classes of `y` (training rows only: `bake()` and
the test rows skip this step).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options?` | \{ `strategy?`: `"balance"` \| `"ratio"`; `targetRatio?`: `number`; `seed?`: `number` \| `null`; \} | - |
| `options.strategy?` | `"balance"` \| `"ratio"` | - |
| `options.targetRatio?` | `number` | Majority size relative to the minority (`'ratio'`) |
| `options.seed?` | `number` \| `null` | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### selectByVariance()

```ts
selectByVariance(options?): Recipe;
```

Drop features of `X` whose variance is at most `threshold`.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options?` | \{ `threshold?`: `number`; \} | - |
| `options.threshold?` | `number` | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### selectByCorrelation()

```ts
selectByCorrelation(options?): Recipe;
```

Drop features of `X` whose absolute correlation with another exceeds `threshold`.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options?` | \{ `threshold?`: `number`; \} | - |
| `options.threshold?` | `number` | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### split()

```ts
split(options?): Recipe;
```

Split into train and test sets at `prep()`, before the other steps: they
are fitted on the training rows and applied to the test rows.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options?` | \{ `ratio?`: `number`; `shuffle?`: `boolean`; `seed?`: `number` \| `null`; \} | - |
| `options.ratio?` | `number` | Training share |
| `options.shuffle?` | `boolean` | - |
| `options.seed?` | `number` \| `null` | - |

###### Returns

[`Recipe`](#recipe-3)

this

##### prep()

```ts
prep(): object;
```

Split the recipe's data (if `split()` was called), fit the steps on the
training rows, then apply them to the test rows as `bake()` does (row
filters and resampling skipped). `steps` holds each step's output on the
training rows; `split.train.indices` and `split.test.indices` are the
rows of the recipe's data in each set.

###### Returns

`object`

###### train

```ts
train: object;
```

###### train.data

```ts
data: Object[];
```

###### train.X

```ts
X: string[];
```

###### train.y

```ts
y: string;
```

###### test

```ts
test:
  | {
  data: Object[];
  X: string[];
  y: string;
}
  | null;
```

###### transformers

```ts
transformers: Object;
```

###### steps

```ts
steps: object[];
```

###### split

```ts
split: Object | null;
```

##### bake()

```ts
bake(data): object;
```

Apply the steps to new data with the transformers fitted by `prep()`;
row filters and resampling are skipped (recipes' `skip = TRUE`), so every
new row comes back.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `Object`[] | - |

###### Returns

`object`

###### data

```ts
data: Object[];
```

###### X

```ts
X: string[];
```

###### y

```ts
y: string;
```

###### steps

```ts
steps: object[];
```

##### summary()

```ts
summary(): string;
```

The steps as text.

###### Returns

`string`

***

### BranchPipeline

Ensemble of named estimators fitted on the same data, their predictions combined per row.

`fit(X, y)` fits every branch; `predict(X)` combines their predictions;
`predictAll(X)` returns them by branch name, `agreementScore(X)` and
`confidence(X)` measure how much the branches agree. The vote combiners
return the branches' labels, strings or numbers; a tie goes to the first
label in sort order, as in scikit-learn's VotingClassifier.

Inherited from `Estimator`: `fromJSON()`, `load()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `toJSON()`, `save()`, `transform()`.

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
| `options?` | \{ `branches?`: \{ \}; `combiner?`: `Function` \| `"vote"` \| `"weighted_vote"` \| `"average"` \| `"max"` \| `"min"`; `weights?`: `number`[] \| `null`; \} | - |
| `options.branches?` | \{ \} | Named branches (estimators or pipelines) |
| `options.combiner?` | `Function` \| `"vote"` \| `"weighted_vote"` \| `"average"` \| `"max"` \| `"min"` | How to combine per row; a function receives `[{ name, predictions }]` and returns the combined array |
| `options.weights?` | `number`[] \| `null` | One weight per branch, for `'weighted_vote'` |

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

Create a preprocessing recipe: `new Recipe(spec)`.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `data`: `Object`[]; `X`: `string` \| `string`[]; `y?`: `string`; \} | - |
| `options.data` | `Object`[] | Row objects |
| `options.X` | `string` \| `string`[] | Feature columns |
| `options.y?` | `string` | Target column |

#### Returns

[`Recipe`](#recipe-3)
