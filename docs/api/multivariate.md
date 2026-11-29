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

Inherited from `Transformer`: `load()`, `fitTransform()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`.

#### Extends

- `Transformer`

#### Constructors

##### Constructor

```ts
new CCA(params?): CCA;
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
   Y?, 
   opts?): CCA;
```

Fit the CCA model on paired data sets X and Y.

Accepts a positional numeric call (`fit(X, Y[, opts])`) or a declarative
`{ data, X, Y }` object (`fit({ data, X, Y, columnsX, columnsY })`).

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | First data matrix (n samples × p features), or a declarative `{ data, X, Y }` object |
| `Y?` | `number`[][] | `null` | Second data matrix (n samples × q features), for the positional call form |
| `opts?` | `Object` | `{}` | Fitting options (used for the positional call form) |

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
| `X` | `Object` \| `number`[][] | X data matrix (n samples × p features), or a declarative `{ data, columns }` object |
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
| `Y` | `Object` \| `number`[][] | Y data matrix (n samples × q features), or a declarative `{ data, columns }` object |
| `opts?` | `Object` | Transform options |

###### Returns

`Object`[]

Canonical score objects, one per row (keyed `cca1`, `cca2`, ...)

##### transform()

```ts
transform(
   X, 
   Y, 
   opts?): Object;
```

Project new X and Y data onto their fitted canonical variates.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | X data matrix (n samples × p features), or a declarative `{ data, columns }` object |
| `Y` | `Object` \| `number`[][] | Y data matrix (n samples × q features), or a declarative `{ data, columns }` object |
| `opts?` | `Object` | Transform options |

###### Returns

`Object`

Object with `xScores` and `yScores` arrays of canonical score objects

##### summary()

```ts
summary(): object;
```

###### Returns

`object`

###### nSamples

```ts
nSamples: any;
```

###### nComponents

```ts
nComponents: any;
```

###### correlations

```ts
correlations: any;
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
__class__: string = 'CCA';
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
static fromJSON(obj?): CCA;
```

Basic deserialization. Subclasses should override if they need
to restore learned arrays / matrices.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | \{ \} | - |

***

### LDA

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
| `params` | `Object` | optional hyperparameters (none required for basic LDA) |

#### Methods

##### fit()

```ts
fit(
   X, 
   y?, 
   opts?): LDA;
```

Fit the LDA model.

Supports a positional numeric call (`fit(Xarray, yarray)`) or a declarative
`{ X, y, data }` object (`fit({ X: 'col'|'[cols]', y: 'label', data: tableLike, omit_missing, encoders })`).

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | Data matrix (n samples × p features), or a declarative `{ data, X, y }` object |
| `y?` | `number`[] \| `string`[] | `null` | Class labels, one per sample (positional call form) |
| `opts?` | \{ `scale?`: `boolean`; `scaling?`: `number`; \} | `{}` | Fitting options (used for the positional call form) |
| `opts.scale?` | `boolean` | `undefined` | Whether to scale columns to unit variance |
| `opts.scaling?` | `number` | `undefined` | Ordination scaling convention |

###### Returns

[`LDA`](#lda)

The fitted estimator (for chaining)

##### transform()

```ts
transform(X): Object[];
```

Transform input X to discriminant scores (delegates to functional transform).

Accepts a numeric array or a declarative object `{ X: cols, data: tableLike }`.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data matrix (n samples × p features), or a declarative `{ data, X }` object |

###### Returns

`Object`[]

Discriminant score objects, one per row, keyed by axis (e.g. `ld1`, `ld2`, ...)

##### predict()

```ts
predict(X): number[] | string[];
```

Predict class labels for X.

Accepts a numeric array or a declarative object `{ X: cols, data: tableLike }`.
Returns decoded labels if a label encoder is present, otherwise numeric predictions.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data matrix (n samples × p features), or a declarative `{ data, X }` object |

###### Returns

`number`[] \| `string`[]

Predicted class label for each row

##### summary()

```ts
summary(): object;
```

Return a small summary of the fitted model.

###### Returns

`object`

###### classes

```ts
classes: any;
```

###### nComponents

```ts
nComponents: any;
```

###### eigenvalues

```ts
eigenvalues: any;
```

###### scaling

```ts
scaling: number;
```

##### getScores()

```ts
getScores(type?, scaled?): any;
```

Retrieve site or variable scores (scaled or raw).

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `type` | `"sites"` \| `"samples"` \| `"variables"` \| `"loadings"` | `'sites'` | - |
| `scaled?` | `boolean` | `true` | - |

###### Returns

`any`

##### toJSON()

```ts
toJSON(): object;
```

JSON serialization helper.

###### Returns

`object`

###### \_\_class\_\_

```ts
__class__: string = 'LDA';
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
static fromJSON(obj?): LDA;
```

Restore an instance from JSON produced by toJSON().

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `obj` | \{ \} |

***

### PCA

Inherited from `Transformer`: `load()`, `fitTransform()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`.

#### Extends

- `Transformer`

#### Constructors

##### Constructor

```ts
new PCA(params?): PCA;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `params` | \{ \} |

#### Methods

##### fit()

```ts
fit(X, opts?): PCA;
```

Fit PCA on the provided data.

Accepts either a numeric matrix (`fit(X[, opts])`) or a declarative
`{ data, columns }` object (`fit({ data, columns, center, scale, omit_missing })`).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data matrix (n samples × p features), or a declarative `{ data, columns }` object |
| `opts?` | \{ `center?`: `boolean`; `scale?`: `boolean`; `columns?`: `string`[]; `omit_missing?`: `boolean`; `scaling?`: `number`; \} | Fitting options (used for the numeric-matrix call form) |
| `opts.center?` | `boolean` | Whether to mean-center the columns |
| `opts.scale?` | `boolean` | Whether to scale columns to unit variance |
| `opts.columns?` | `string`[] | Column names. For a declarative `{ data, columns }` input these select the columns; for a bare numeric matrix they NAME them, which is what labels the loadings on a biplot — without them the variables come back as `var1`..`varN`. One name per column; a mismatched count warns and falls back to the generic names. |
| `opts.omit_missing?` | `boolean` | Whether to drop rows with missing values |
| `opts.scaling?` | `number` | Ordination scaling convention |

###### Returns

[`PCA`](#pca)

The fitted estimator (for chaining)

##### transform()

```ts
transform(X): Object[];
```

Transform new data into principal-component scores using the fitted model.

Accepts numeric arrays or declarative table objects { data, columns }.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data matrix (n samples × p features), or a declarative `{ data, columns }` object |

###### Returns

`Object`[]

Score objects, one per row, keyed by component (e.g. `pc1`, `pc2`, ...)

##### cumulativeVariance()

```ts
cumulativeVariance(): number[];
```

Helper to expose functional cumulative variance.

###### Returns

`number`[]

##### summary()

```ts
summary(): object;
```

Provide lightweight summary of the fitted model.

###### Returns

`object`

###### nComponents

```ts
nComponents: any;
```

###### eigenvalues

```ts
eigenvalues: any;
```

###### varianceExplained

```ts
varianceExplained: any;
```

###### cumulativeVariance

```ts
cumulativeVariance: number[];
```

###### centered

```ts
centered: boolean;
```

###### scaled

```ts
scaled: boolean;
```

###### scaling

```ts
scaling: number;
```

###### means

```ts
means: any;
```

###### sds

```ts
sds: any;
```

##### getScores()

```ts
getScores(type?, scaled?): any;
```

Retrieve site or variable scores with optional scaling.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `type` | `"sites"` \| `"samples"` \| `"variables"` \| `"loadings"` | `'sites'` | - |
| `scaled?` | `boolean` | `true` | return scaled or raw coordinates |

###### Returns

`any`

##### toJSON()

```ts
toJSON(): object;
```

Serialization helper for saving estimator state.

###### Returns

`object`

###### \_\_class\_\_

```ts
__class__: string = 'PCA';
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
static fromJSON(obj?): PCA;
```

Restore PCA instance from JSON produced by toJSON().

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `obj` | \{ \} |

***

### RDA

Inherited from `Transformer`: `load()`, `fitTransform()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`.

#### Extends

- `Transformer`

#### Constructors

##### Constructor

```ts
new RDA(params?): RDA;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `params` | \{ \} |

#### Methods

##### fit()

```ts
fit(
   Y, 
   X?, 
   opts?): RDA;
```

Fit the RDA model, constraining the response table Y by the predictor table X.

Accepts a positional numeric call (`fit(Y, X[, opts])`) or a declarative
`{ data, response, predictors }` object.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `Y` | `Object` \| `number`[][] | `undefined` | Response matrix (n samples × q responses), or a declarative `{ data, response, predictors }` object |
| `X?` | `number`[][] | `null` | Predictor/explanatory matrix (n samples × p predictors), for the positional call form |
| `opts?` | \{ `scale?`: `boolean`; `scaling?`: `number`; `constrained?`: `boolean`; `omit_missing?`: `boolean`; \} | `{}` | Fitting options |
| `opts.scale?` | `boolean` | `undefined` | Whether to scale columns to unit variance |
| `opts.scaling?` | `number` | `undefined` | Ordination scaling convention |
| `opts.constrained?` | `boolean` | `undefined` | Whether to fit the constrained (RDA) rather than unconstrained ordination |
| `opts.omit_missing?` | `boolean` | `undefined` | Whether to drop rows with missing values (declarative inputs) |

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

Transform new data into RDA canonical (site) scores using the fitted model.

Accepts positional numeric matrices (`transform(Y, X)`) or a declarative
`{ data, response, predictors }` object.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `Y` | `Object` \| `number`[][] | Response matrix (n samples × q responses), or a declarative `{ data, response, predictors }` object |
| `X?` | `number`[][] | Predictor/explanatory matrix (n samples × p predictors), for the positional call form |
| `opts?` | \{ `omit_missing?`: `boolean`; \} | Transform options |
| `opts.omit_missing?` | `boolean` | Whether to drop rows with missing values (declarative inputs) |

###### Returns

`Object`[]

Canonical score objects, one per row (keyed `rda1`, `rda2`, ...)

##### summary()

```ts
summary(): object;
```

###### Returns

`object`

###### constrainedVariance

```ts
constrainedVariance: any;
```

###### eigenvalues

```ts
eigenvalues: any;
```

###### varianceExplained

```ts
varianceExplained: any;
```

###### samples

```ts
samples: any = n;
```

###### predictors

```ts
predictors: any = p;
```

###### responses

```ts
responses: any = q;
```

###### scaling

```ts
scaling: any;
```

###### constrained

```ts
constrained: any;
```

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

pseudo-F, permutation p-value, df and inertia decomposition.

##### anova()

```ts
anova(options?): Object;
```

Alias for [RDA#permutationTest](#permutationtest) mirroring R's `anova(rda_model)`.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `options` | \{ \} |

###### Returns

`Object`

##### getScores()

```ts
getScores(type?, scaled?): any;
```

Retrieve site (scores), response loadings, or predictor constraint scores.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `type` | \| `"sites"` \| `"samples"` \| `"variables"` \| `"loadings"` \| `"predictors"` \| `"responses"` \| `"constraints"` | `'sites'` | - |
| `scaled?` | `boolean` | `true` | - |

###### Returns

`any`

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
__class__: string = 'RDA';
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

##### fromJSON()

```ts
static fromJSON(obj?): RDA;
```

Basic deserialization. Subclasses should override if they need
to restore learned arrays / matrices.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | \{ \} | - |

###### Returns

[`RDA`](#rda)

## References

### CompositionalOutlierDetector

Re-exports [CompositionalOutlierDetector](/api/multivariate/composition#compositionaloutlierdetector)

***

### CompositionalImputer

Re-exports [CompositionalImputer](/api/multivariate/composition#compositionalimputer)
