---
layout: default
title: Multivariate Analysis
parent: API Reference
nav_order: 3
has_children: true
permalink: /api/multivariate
---
# mva

## Namespaces

- [cca](/api/multivariate/cca)
- [composition](/api/multivariate/composition)
- [lda](/api/multivariate/lda)
- [pca](/api/multivariate/pca)
- [rda](/api/multivariate/rda)

## Classes

### CCA

Canonical correlation analysis (not vegan's correspondence analysis): pairs
of variates of two variable sets X and Y with maximal correlation.

Fit a table with `fit({ data, X: ['a', 'b'], Y: ['c', 'd'] })` (rows with a
missing value dropped) or matrices with `fit(X, Y)`. After `fit`,
`cca.model` holds `correlations` (one per pair), `xWeights`, `yWeights`,
`xScores` and `yScores` (`{ cca1, cca2, ... }` per row).

Inherited from `Transformer`: `load()`, `fitTransform()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`.

#### Extends

- `Transformer`

#### Constructors

##### Constructor

```ts
new CCA(params?): CCA;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params?` | \{ `center?`: `boolean`; `scale?`: `boolean`; \} | - |
| `params.center?` | `boolean` | Center the columns |
| `params.scale?` | `boolean` | Scale the columns to unit variance |

#### Methods

##### fit()

```ts
fit(
   X, 
   Y?, 
   opts?): CCA;
```

Fit CCA: `fit({ data, X: columns, Y: columns })` on a table, or `fit(X, Y, opts)` on matrices.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | \| `number`[][] \| \{ `data`: `Object` \| `Object`[]; `X`: `string`[]; `Y`: `string`[]; `omit_missing?`: `boolean`; `center?`: `boolean`; `scale?`: `boolean`; \} | `undefined` | First data matrix (n samples × p features), or `{ data, X, Y }` |
| `Y?` | `number`[][] \| `null` | `null` | Second data matrix (n samples × q features), with a first matrix |
| `opts?` | \{ `center?`: `boolean`; `scale?`: `boolean`; `columnsX?`: `string`[]; `columnsY?`: `string`[]; \} | `{}` | With matrices |
| `opts.center?` | `boolean` | `undefined` | - |
| `opts.scale?` | `boolean` | `undefined` | - |
| `opts.columnsX?` | `string`[] | `undefined` | - |
| `opts.columnsY?` | `string`[] | `undefined` | - |

###### Returns

[`CCA`](#cca)

The fitted estimator (for chaining)

##### transformX()

```ts
transformX(X, opts?): Object[];
```

Project new X data onto the fitted X canonical variates.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | X data matrix, or `{ data, columns }` (columns default to the fitted X ones) |
| `opts?` | `Object` | Transform options |

###### Returns

`Object`[]

Canonical score objects, one per row (keyed `cca1`, `cca2`, ...)

##### transformY()

```ts
transformY(Y, opts?): Object[];
```

Project new Y data onto the fitted Y canonical variates.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `Y` | `Object` \| `number`[][] | Y data matrix, or `{ data, columns }` (columns default to the fitted Y ones) |
| `opts?` | `Object` | Transform options |

###### Returns

`Object`[]

Canonical score objects, one per row (keyed `cca1`, `cca2`, ...)

##### transform()

```ts
transform(
   X, 
   Y?,
   opts?): object;
```

Project new X and Y data onto their fitted canonical variates.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | X data matrix, or `{ data, columns }`; or `{ data, X, Y }` for both, as `fit` takes (then no `Y`) |
| `Y?` | `Object` \| `number`[][] | Y data matrix, or `{ data, columns }` |
| `opts?` | `Object` | Transform options |

###### Returns

`object`

###### xScores

```ts
xScores: Object[];
```

###### yScores

```ts
yScores: Object[];
```

##### summary()

```ts
summary(): Object;
```

The fit in brief.

###### Returns

`Object`

`{ nSamples, nComponents, correlations }`

##### toJSON()

```ts
toJSON(): Object;
```

The fitted estimator as a plain object; `CCA.fromJSON` restores it.

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(obj?): CCA;
```

Restore an instance from JSON produced by toJSON().

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj?` | `Object` | - |

***

### LDA

Linear discriminant analysis, as scikit-learn's SVD solver: discriminant
axes for ordination and nearest-class-mean classification.

Fit a table with `fit({ X: ['a', 'b'], y: 'species', data })` (rows with a
missing value dropped; string labels are encoded and decoded by `predict`)
or arrays with `fit(X, y)`. After `fit`, `lda.model` holds `scores`
(`{ class, ld1, ld2, ... }` per row), `loadings` (`{ variable, ld1, ... }`),
`eigenvalues`, `classMeans` and `featureNames`; pass it to `plot.ordiplot`.

Inherited from `Classifier`: `load()`, `predictProba()`, `score()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`.

#### Extends

- `Classifier`

#### Constructors

##### Constructor

```ts
new LDA(params?): LDA;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params?` | \{ `scale?`: `boolean`; `scaling?`: `1` \| `2`; \} | - |
| `params.scale?` | `boolean` | Scale the features to unit variance |
| `params.scaling?` | `1` \| `2` | Biplot scaling, as `PCA`'s |

#### Methods

##### fit()

```ts
fit(
   X, 
   y?, 
   opts?): LDA;
```

Fit LDA: `fit({ X: ['a', 'b'], y: 'label', data })` on a table, or `fit(X, y)` on arrays.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | \| `number`[][] \| \{ `X`: `string`[]; `y`: `string`; `data`: `Object` \| `Object`[]; `omit_missing?`: `boolean`; `scale?`: `boolean`; `scaling?`: `1` \| `2`; \} | `undefined` | Data matrix (n samples × p features), or `{ X, y, data }` |
| `y?` | `number`[] \| `string`[] | `null` | Class labels, one per sample (positional call form) |
| `opts?` | \{ `scale?`: `boolean`; `scaling?`: `1` \| `2`; \} | `{}` | The constructor's options, with arrays |
| `opts.scale?` | `boolean` | `undefined` | - |
| `opts.scaling?` | `1` \| `2` | `undefined` | - |

###### Returns

[`LDA`](#lda)

The fitted estimator (for chaining)

##### transform()

```ts
transform(X): Object[];
```

Project new data on the discriminant axes.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data matrix (n samples × p features), columns in the fitted order, or a table `{ X: columns, data }` (columns default to the fitted ones) |

###### Returns

`Object`[]

Discriminant score objects, one per row, keyed by axis (e.g. `ld1`, `ld2`, ...)

##### predict()

```ts
predict(X): number[] | string[];
```

Predict class labels for X.

Accepts a numeric array or a declarative object `{ X: cols, data: tableLike }` (columns default to the
fitted ones).
Returns decoded labels if a label encoder is present, otherwise numeric predictions.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data matrix (n samples × p features), or `{ X: columns, data }` |

###### Returns

`number`[] \| `string`[]

Predicted class label for each row

##### summary()

```ts
summary(): Object;
```

The fit in brief; `classes` are the encoded labels.

###### Returns

`Object`

`{ classes, nComponents, eigenvalues, scaling }`

##### getScores()

```ts
getScores(type?, scaled?): Object[];
```

Retrieve site or variable scores (scaled or raw).

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `type?` | `"sites"` \| `"samples"` \| `"variables"` \| `"loadings"` | `'sites'` | - |
| `scaled?` | `boolean` | `true` | - |

###### Returns

`Object`[]

`{ class, ld1, ... }` per row, or `{ variable, ld1, ... }` per variable

##### toJSON()

```ts
toJSON(): Object;
```

The fitted estimator as a plain object; `LDA.fromJSON` restores it.

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(obj?): LDA;
```

Restore an instance from JSON produced by toJSON().

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj?` | `Object` | - |

***

### PCA

Principal component analysis by SVD (eigenvalues on n - 1; `scale`
divides by the population SD).

Fit a table with `fit({ data, columns })` (an array of row objects or an
Arquero table; rows with a missing value are dropped) or a numeric matrix.
After `fit`, `pca.model` holds `eigenvalues`, `varianceExplained`
(proportions), `scores` (`{ pc1, pc2, ... }` per row), `loadings`
(`{ variable, pc1, ... }` per variable), `means`, `sds`, `components`
(unit eigenvectors) and `featureNames`; pass it to `plot.ordiplot`.

Inherited from `Transformer`: `load()`, `fitTransform()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`.

#### Example

```ts
const pca = new mva.PCA({ scale: true }).fit({ data: rows, columns: ['a', 'b', 'c'] });
pca.model.varianceExplained;  // [0.839, 0.161, 0.0002]
pca.model.scores[0];          // { pc1: -0.447, pc2: 0.641, pc3: 0.026 }
pca.transform({ data: newRows, columns: ['a', 'b', 'c'] }); // [{ pc1, pc2, pc3 }, ...]
```

#### Extends

- `Transformer`

#### Constructors

##### Constructor

```ts
new PCA(params?): PCA;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params?` | \{ `center?`: `boolean`; `scale?`: `boolean`; `columns?`: `string`[] \| `null`; `omit_missing?`: `boolean`; `scaling?`: `1` \| `2`; \} | - |
| `params.center?` | `boolean` | Center the columns |
| `params.scale?` | `boolean` | Scale the columns to unit variance (PCA on correlations) |
| `params.columns?` | `string`[] \| `null` | Columns to use, or names for a numeric matrix's columns |
| `params.omit_missing?` | `boolean` | Drop rows with a missing value |
| `params.scaling?` | `1` \| `2` | Biplot scaling as vegan's: 2 scales the loadings by sqrt(eigenvalue) (correlation biplot), 1 the scores (distance biplot) |

#### Methods

##### fit()

```ts
fit(X, opts?): PCA;
```

Fit PCA: `fit({ data, columns })` on a table, or `fit(X, opts)` on a numeric
matrix. The constructor's options can also be given here.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | \| `number`[][] \| \{ `data`: `Object` \| `Object`[]; `columns?`: `string`[]; `center?`: `boolean`; `scale?`: `boolean`; `omit_missing?`: `boolean`; `scaling?`: `1` \| `2`; \} | Data matrix (n samples × p features), or `{ data, columns }` |
| `opts?` | \{ `center?`: `boolean`; `scale?`: `boolean`; `columns?`: `string`[]; `omit_missing?`: `boolean`; `scaling?`: `1` \| `2`; \} | With a matrix; `columns` names its columns (else `var1`..`varN` in the loadings) |
| `opts.center?` | `boolean` | - |
| `opts.scale?` | `boolean` | - |
| `opts.columns?` | `string`[] | - |
| `opts.omit_missing?` | `boolean` | - |
| `opts.scaling?` | `1` \| `2` | - |

###### Returns

[`PCA`](#pca)

The fitted estimator (for chaining)

##### transform()

```ts
transform(X): Object[];
```

Scores of new data on the fitted components.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data matrix, or `{ data, columns }` (columns default to the fitted ones) |

###### Returns

`Object`[]

Score objects, one per row, keyed by component (e.g. `pc1`, `pc2`, ...)

##### cumulativeVariance()

```ts
cumulativeVariance(): number[];
```

Cumulative proportion of variance explained, per component.

###### Returns

`number`[]

##### summary()

```ts
summary(): Object;
```

The fit in brief.

###### Returns

`Object`

`{ nComponents, eigenvalues, varianceExplained, cumulativeVariance, centered, scaled,
  scaling, means, sds }`

##### getScores()

```ts
getScores(type?, scaled?): Object[];
```

Retrieve site or variable scores with optional scaling.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `type?` | `"sites"` \| `"samples"` \| `"variables"` \| `"loadings"` | `'sites'` | - |
| `scaled?` | `boolean` | `true` | return scaled or raw coordinates |

###### Returns

`Object`[]

`{ pc1, ... }` per row, or `{ variable, pc1, ... }` per variable

##### toJSON()

```ts
toJSON(): Object;
```

The fitted estimator as a plain object; `PCA.fromJSON` restores it.

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(obj?): PCA;
```

Restore PCA instance from JSON produced by toJSON().

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj?` | `Object` | - |

***

### RDA

Redundancy analysis: PCA of the responses' fitted values on the predictors,
as vegan's `rda(Y ~ X)`, with its permutation test (`anova.cca`).

Fit a table with `fit({ data, response: ['sp1', 'sp2'], predictors: ['pH',
'temp'] })` (rows with a missing value dropped) or matrices with
`fit(Y, X)`. After `fit`, `rda.model` holds `scores` (`{ rda1, ... }` per
row), `loadings` (responses, `{ variable, rda1, ... }`), `constraintScores`
(predictors), `eigenvalues`, `varianceExplained` (share of the constrained
variance per axis), `constrainedVariance` (proportion of the total
explained by the predictors) and `coefficients`; pass it to `plot.ordiplot`.

Inherited from `Transformer`: `load()`, `fitTransform()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`.

#### Extends

- `Transformer`

#### Constructors

##### Constructor

```ts
new RDA(params?): RDA;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params?` | \{ `scale?`: `boolean`; `scaling?`: `1` \| `2`; `constrained?`: `boolean`; `omit_missing?`: `boolean`; \} | - |
| `params.scale?` | `boolean` | Standardize the responses |
| `params.scaling?` | `1` \| `2` | Biplot scaling, as `PCA`'s |
| `params.constrained?` | `boolean` | Ordinate the fitted values (RDA); `false` the residuals |
| `params.omit_missing?` | `boolean` | Drop rows with a missing value (table fits) |

#### Methods

##### fit()

```ts
fit(
   Y, 
   X?, 
   opts?): RDA;
```

Fit RDA: `fit({ data, response, predictors })` on a table, or `fit(Y, X, opts)` on matrices.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `Y` | \| `number`[][] \| \{ `data`: `Object` \| `Object`[]; `response`: `string` \| `string`[]; `predictors`: `string` \| `string`[]; `scale?`: `boolean`; `scaling?`: `1` \| `2`; `constrained?`: `boolean`; `omit_missing?`: `boolean`; \} | `undefined` | Response matrix (n samples × q responses), or `{ data, response, predictors }` |
| `X?` | `number`[][] \| `null` | `null` | Predictor matrix (n samples × p predictors), with a response matrix |
| `opts?` | \{ `scale?`: `boolean`; `scaling?`: `1` \| `2`; `constrained?`: `boolean`; \} | `{}` | The constructor's options, with matrices |
| `opts.scale?` | `boolean` | `undefined` | - |
| `opts.scaling?` | `1` \| `2` | `undefined` | - |
| `opts.constrained?` | `boolean` | `undefined` | - |

###### Returns

[`RDA`](#rda)

The fitted estimator (for chaining)

##### transform()

```ts
transform(
   Y, 
   X?, 
   opts?): Object[];
```

Site scores of new data: `transform({ data, response, predictors })` or `transform(Y, X)`.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `Y` | `Object` \| `number`[][] | Response matrix, or `{ data, response, predictors }` |
| `X?` | `number`[][] | Predictor matrix, with a response matrix |
| `opts?` | \{ `omit_missing?`: `boolean`; \} | Transform options |
| `opts.omit_missing?` | `boolean` | Whether to drop rows with missing values (declarative inputs) |

###### Returns

`Object`[]

Canonical score objects, one per row (keyed `rda1`, `rda2`, ...)

##### summary()

```ts
summary(): Object;
```

The fit in brief.

###### Returns

`Object`

`{ constrainedVariance, eigenvalues, varianceExplained, samples, predictors, responses,
  scaling, constrained }`

##### permutationTest()

```ts
permutationTest(options?): Object;
```

Global permutation test of the constrained ordination (vegan `anova.cca`).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options?` | \{ `permutations?`: `number`; `seed?`: `number`; \} | - |
| `options.permutations?` | `number` | - |
| `options.seed?` | `number` | - |

###### Returns

`Object`

`{ pseudoF, pValue, permutations, dfModel, dfResidual, constrainedInertia,
  residualInertia, totalInertia, constrainedProportion, eigenvalues }`

##### anova()

```ts
anova(options?): Object;
```

Alias for [RDA#permutationTest](#permutationtest) mirroring R's `anova(rda_model)`.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options?` | \{ `permutations?`: `number`; `seed?`: `number`; \} | - |
| `options.permutations?` | `number` | - |
| `options.seed?` | `number` | - |

###### Returns

`Object`

##### getScores()

```ts
getScores(type?, scaled?): Object[];
```

Retrieve site (scores), response loadings, or predictor constraint scores.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `type?` | \| `"sites"` \| `"samples"` \| `"variables"` \| `"loadings"` \| `"responses"` \| `"constraints"` \| `"predictors"` | `'sites'` | - |
| `scaled?` | `boolean` | `true` | - |

###### Returns

`Object`[]

##### toJSON()

```ts
toJSON(): Object;
```

The fitted estimator as a plain object; `RDA.fromJSON` restores it.

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(obj?): RDA;
```

Restore an instance from JSON produced by toJSON().

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj?` | `Object` | - |

###### Returns

[`RDA`](#rda)

## References

### CompositionalOutlierDetector

Re-exports [CompositionalOutlierDetector](/api/multivariate/composition#compositionaloutlierdetector)

***

### CompositionalImputer

Re-exports [CompositionalImputer](/api/multivariate/composition#compositionalimputer)
