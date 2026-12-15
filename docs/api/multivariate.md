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

- [ca](/api/multivariate/ca)
- [cancor](/api/multivariate/cancor)
- [cca](/api/multivariate/cca)
- [composition](/api/multivariate/composition)
- [decostand](/api/multivariate/decostand)
- [lda](/api/multivariate/lda)
- [nmds](/api/multivariate/nmds)
- [pca](/api/multivariate/pca)
- [pcoa](/api/multivariate/pcoa)
- [rda](/api/multivariate/rda)

## Classes

### CA

Correspondence analysis of a table of non-negative counts or abundances
(rows: sites, columns: species), as vegan's unconstrained `cca(Y)`. It
preserves the chi-square distances between the row profiles, and is the
classic ordination of community tables. Negative values, and rows or
columns that sum to zero, are refused.

Fit a table with `fit({ data, columns })` (an array of row objects or an
Arquero table; rows with a missing value are dropped) or a numeric matrix.
After `fit`, `ca.model` holds `eigenvalues` (min(n, p) - 1 axes at most),
`totalInertia` (chi-square of the table / grand total), `varianceExplained`
(share of the inertia per axis), `scores` (sites, `{ ca1, ca2, ... }` per
row), `loadings` (species, `{ variable, ca1, ... }`), `rawScores` and
`rawLoadings` (vegan's `CA$u` and `CA$v`), `rowWeights`, `columnWeights` and
`featureNames`.

Scaling 1 preserves the distances between sites: sites sit at the weighted
averages of the species. Scaling 2 preserves the distances between species:
species sit at the weighted averages of the sites.

Not to be confused with `mva.CCA`, which is canonical *correlation*
analysis; vegan's `cca(Y ~ X)`, canonical correspondence analysis, isn't in
ds.

Inherited from `Transformer`: `load()`, `fitTransform()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`.

#### Example

```ts
const ca = new mva.CA({ scaling: 1 }).fit({ data: sites, columns: speciesNames });
ca.model.varianceExplained;   // share of the inertia on each axis
ca.model.scores[0];           // { ca1, ca2, ... } of the first site
ca.transform({ data: newSites, columns: speciesNames }); // supplementary sites
```

#### Extends

- `Transformer`

#### Constructors

##### Constructor

```ts
new CA(params?): CA;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params?` | \{ `scaling?`: `1` \| `2`; `omit_missing?`: `boolean`; \} | - |
| `params.scaling?` | `1` \| `2` | 1 preserves the distances between sites, 2 between species |
| `params.omit_missing?` | `boolean` | Table fits: drop rows with a missing value |

#### Methods

##### fit()

```ts
fit(Y, opts?): CA;
```

Fit CA: `fit({ data, columns })` on a table, or `fit(Y, opts)` on a
non-negative matrix. The constructor's options can also be given here.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `Y` | \| `number`[][] \| \{ `data`: `Object` \| `Object`[]; `columns?`: `string`[]; `scaling?`: `1` \| `2`; `omit_missing?`: `boolean`; \} | Table (n sites x p species), or `{ data, columns }` |
| `opts?` | \{ `scaling?`: `1` \| `2`; `columns?`: `string`[]; `omit_missing?`: `boolean`; \} | With a matrix; `columns` names its columns (else `var1`..`varN` in the loadings) |
| `opts.scaling?` | `1` \| `2` | - |
| `opts.columns?` | `string`[] | - |
| `opts.omit_missing?` | `boolean` | - |

###### Returns

[`CA`](#ca)

The fitted estimator (for chaining)

##### transform()

```ts
transform(Y): Object[];
```

Scores of new sites on the fitted axes (supplementary rows), by the
transition formula; a training row gets back its own score.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `Y` | `Object` \| `number`[][] | Rows on the fitted species, or `{ data, columns }` (columns default to the fitted ones) |

###### Returns

`Object`[]

`{ ca1, ca2, ... }` per row

##### summary()

```ts
summary(): Object;
```

The fit in brief.

###### Returns

`Object`

`{ nAxes, eigenvalues, totalInertia, varianceExplained, cumulativeVariance, scaling }`

##### getScores()

```ts
getScores(type?, scaled?): Object[];
```

Site or species scores, scaled or raw.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `type?` | `"sites"` \| `"samples"` \| `"variables"` \| `"loadings"` \| `"species"` | `'sites'` | - |
| `scaled?` | `boolean` | `true` | The chosen scaling, or the raw (weighted orthonormal) scores |

###### Returns

`Object`[]

`{ ca1, ... }` per site, or `{ variable, ca1, ... }` per species

##### toJSON()

```ts
toJSON(): Object;
```

The fitted estimator as a plain object; `CA.fromJSON` restores it.

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(obj?): CA;
```

Restore a CA instance from JSON produced by toJSON().

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj?` | `Object` | - |

***

### CCA

Canonical correspondence analysis (ter Braak, 1986), as vegan's
`cca(Y ~ X)`: a correspondence analysis of a species table constrained by
explanatory variables, what RDA is to PCA. It is **not** canonical
correlation analysis, which is `mva.CanCor` (R's `cancor`).

Fit a table with `fit({ data, response: ['sp1', 'sp2', ...], predictors:
['pH', 'N'] })` (rows with a missing value dropped) or matrices with
`fit(Y, X)`. The species table must be non-negative (counts, covers,
abundances) with no empty row or column; the predictors must be numeric
(code a factor as dummy columns). After `fit`, `cca.model` holds `scores`
(sites as weighted averages of the species, vegan's default "wa", `{ cca1,
... }` per row), `lcScores` (sites as linear combinations of the
predictors), `loadings` (species), `constraintScores` (predictor arrows),
`eigenvalues` (constrained) and `unconstrainedEigenvalues`, `totalInertia`,
`constrainedInertia` and `constrainedProportion`; pass it to
`plot.ordiplot` for a triplot.

Inherited from `Transformer`: `load()`, `transform()`, `fitTransform()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`.

#### Example

```ts
const cca = new mva.CCA().fit({ data: sites, response: species, predictors: ['N', 'P', 'pH'] });
cca.model.constrainedProportion;              // share of the inertia the predictors explain
cca.permutationTest({ permutations: 999 });   // as vegan's anova.cca
plot.ordiplot(cca.model).show(Plot);
```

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
| `params?` | \{ `scaling?`: `1` \| `2`; `omit_missing?`: `boolean`; \} | - |
| `params.scaling?` | `1` \| `2` | 1 preserves the distances between sites (sites and predictor arrows multiplied by sqrt(eigenvalue)), 2 between species (species multiplied by sqrt(eigenvalue)) |
| `params.omit_missing?` | `boolean` | Table fits: drop rows with a missing value |

#### Methods

##### fit()

```ts
fit(
   Y, 
   X?, 
   opts?): CCA;
```

Fit the CCA: `fit({ data, response, predictors })` on a table, or `fit(Y, X)` on matrices.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `Y` | \| `number`[][] \| \{ `data`: `Object` \| `Object`[]; `response`: `string` \| `string`[]; `predictors`: `string` \| `string`[]; `scaling?`: `1` \| `2`; `omit_missing?`: `boolean`; \} | `undefined` | Species table (n sites × p species), or `{ data, response, predictors }` |
| `X?` | `number`[][] \| `null` | `null` | Predictor matrix (n sites × q predictors), with a species table |
| `opts?` | \{ `scaling?`: `1` \| `2`; `responseNames?`: `string`[]; `predictorNames?`: `string`[]; \} | `{}` | With matrices |
| `opts.scaling?` | `1` \| `2` | `undefined` | - |
| `opts.responseNames?` | `string`[] | `undefined` | - |
| `opts.predictorNames?` | `string`[] | `undefined` | - |

###### Returns

[`CCA`](#cca)

##### summary()

```ts
summary(): object;
```

The fit in brief.

###### Returns

`object`

###### totalInertia

```ts
totalInertia: number;
```

###### constrainedInertia

```ts
constrainedInertia: number;
```

###### constrainedProportion

```ts
constrainedProportion: number;
```

###### eigenvalues

```ts
eigenvalues: number[];
```

###### unconstrainedEigenvalues

```ts
unconstrainedEigenvalues: number[];
```

###### varianceExplained

```ts
varianceExplained: number[];
```

###### samples

```ts
samples: number;
```

###### predictors

```ts
predictors: number;
```

###### species

```ts
species: number;
```

###### scaling

```ts
scaling: number;
```

##### permutationTest()

```ts
permutationTest(options?): Object;
```

Permutation test of the constrained inertia (vegan's `anova.cca`).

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

Alias of [CCA#permutationTest](#permutationtest), as R's `anova(cca_model)`.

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

Site, species or predictor scores.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `type?` | \| `"sites"` \| `"loadings"` \| `"constraints"` \| `"predictors"` \| `"wa"` \| `"lc"` \| `"species"` \| `"biplot"` | `'sites'` | 'sites' or 'wa' are the weighted averages, 'lc' the linear combinations |
| `scaled?` | `boolean` | `true` | In the fitted scaling, or raw (vegan's `CCA$wa`, `$u`, `$v`, `$biplot`) |

###### Returns

`Object`[]

##### toJSON()

```ts
toJSON(): Object;
```

The fitted estimator as a plain object; `CCA.fromJSON` restores it (without the permutation test's
working matrices).

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(obj?): CCA;
```

Restore an instance from `toJSON()`'s object.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj?` | `Object` | - |

***

### CanCor

Canonical correlation analysis (not vegan's correspondence analysis): pairs
of variates of two variable sets X and Y with maximal correlation.

Fit a table with `fit({ data, X: ['a', 'b'], Y: ['c', 'd'] })` (rows with a
missing value dropped) or matrices with `fit(X, Y)`. After `fit`,
`cancor.model` holds `correlations` (one per pair), `xWeights`, `yWeights`,
`xScores` and `yScores` (`{ cc1, cc2, ... }` per row).

Inherited from `Transformer`: `load()`, `fitTransform()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`.

#### Extends

- `Transformer`

#### Constructors

##### Constructor

```ts
new CanCor(params?): CanCor;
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
   opts?): CanCor;
```

Fit the canonical correlation analysis: `fit({ data, X: columns, Y: columns })` on a table, or `fit(X, Y, opts)` on matrices.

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

[`CanCor`](#cancor)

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

Canonical score objects, one per row (keyed `cc1`, `cc2`, ...)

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

Canonical score objects, one per row (keyed `cc1`, `cc2`, ...)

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

The fitted estimator as a plain object; `CanCor.fromJSON` restores it.

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(obj?): CanCor;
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

### NMDS

Non-metric multidimensional scaling, as vegan's `metaMDS`: places the
sites in `k` dimensions so that the order of their distances matches the
order of their dissimilarities (Bray-Curtis by default), minimizing
Kruskal's stress-1 by SMACOF with monotone regression. The first try starts
from classical scaling, the others at random; the lowest stress is kept.
The solution is centred, rotated to principal components and scaled so
that its squared distances sum to the squared dissimilarities (vegan
rescales to half-change units instead; the configurations agree up to
scale, as a Procrustes comparison shows).

Fit a table of abundances with `fit({ data, columns })` (rows with a
missing value are dropped), a numeric matrix with `fit(X)`, or a
precomputed dissimilarity matrix with `fit({ dissimilarity })`. After `fit`,
`nmds.model` holds `scores` (`{ nmds1, nmds2, ... }` per site), `stress`,
`stresses` (one per try), `converged`, `shepard` (dissimilarities,
distances and fitted disparities, for a Shepard plot) and, from abundances,
`loadings`: species scores as weighted averages of the site scores
(vegan's `wascores`, expanded). As a rule of thumb, a stress below 0.1 is a
good fit and above 0.2 a poor one.

Inherited from `Transformer`: `load()`, `transform()`, `fitTransform()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`.

#### Example

```ts
const nmds = new mva.NMDS({ seed: 1 }).fit({ data: rows, columns: species });
nmds.model.stress;     // 0.118
nmds.model.scores[0];  // { nmds1: -0.21, nmds2: 0.12 }
plot.ordiplot(nmds).show(Plot);
```

#### Extends

- `Transformer`

#### Constructors

##### Constructor

```ts
new NMDS(params?): NMDS;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params?` | \{ `k?`: `number`; `metric?`: `string` \| `Function`; `tries?`: `number`; `maxIter?`: `number`; `tol?`: `number`; `seed?`: `number` \| `null`; `columns?`: `string`[] \| `null`; `omit_missing?`: `boolean`; `expand?`: `boolean`; \} | - |
| `params.k?` | `number` | Number of dimensions |
| `params.metric?` | `string` \| `Function` | Dissimilarity between rows: a name of `ml.distances.getDistanceFunction` ('braycurtis', 'jaccard', 'euclidean', ...) or a function (a, b) => d |
| `params.tries?` | `number` | Starts: classical scaling, then random configurations |
| `params.maxIter?` | `number` | Iterations per try |
| `params.tol?` | `number` | Stop a try when the stress changes by less than this |
| `params.seed?` | `number` \| `null` | Seed of the random starts; `null` uses `Math.random` |
| `params.columns?` | `string`[] \| `null` | Columns of a table, or names for a matrix's columns |
| `params.omit_missing?` | `boolean` | Drop rows with a missing value (table fits) |
| `params.expand?` | `boolean` | Expand the species scores to the variance of the site scores |

#### Methods

##### fit()

```ts
fit(X, opts?): NMDS;
```

Fit: `fit({ data, columns })` on a table of abundances, `fit(X)` on a numeric matrix, or
`fit({ dissimilarity })` on a symmetric dissimilarity matrix. The constructor's options can also be
given here.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | \| `number`[][] \| \{ `data?`: `Object` \| `Object`[]; `columns?`: `string`[]; `dissimilarity?`: `number`[][]; \} | - |
| `opts?` | `Object` | The constructor's options, with a matrix |

###### Returns

[`NMDS`](#nmds)

##### summary()

```ts
summary(): object;
```

The fit in brief.

###### Returns

`object`

###### k

```ts
k: number;
```

###### stress

```ts
stress: number;
```

###### converged

```ts
converged: boolean;
```

###### tries

```ts
tries: number;
```

###### bestOf

```ts
bestOf: number[];
```

###### metric

```ts
metric: string;
```

##### getScores()

```ts
getScores(type?): Object[];
```

Site or species scores.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `type?` | `"sites"` \| `"loadings"` \| `"species"` | `'sites'` | - |

###### Returns

`Object`[]

`{ nmds1, ... }` per site, or `{ variable, nmds1, ... }` per species

##### toJSON()

```ts
toJSON(): Object;
```

The fitted estimator as a plain object; `NMDS.fromJSON` restores it.

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(obj?): NMDS;
```

Restore an NMDS from JSON produced by toJSON().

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

### PCoA

Principal coordinates analysis (PCoA, classical metric scaling), as R's
`cmdscale` and vegan's `wcmdscale`: an ordination from any dissimilarity,
such as Bray-Curtis between communities.

Fit rows with a `metric`, a table `fit({ data, columns })`, or a
precomputed matrix `fit({ dissimilarity })`. After `fit`, `pcoa.model`
holds `scores` (`{ pcoa1, pcoa2, ... }` per row), `eigenvalues` (the kept,
positive ones), `varianceExplained` (over the positive eigenvalues),
`allEigenvalues`, `negativeEigenvalues` and `negativeShare`: a
non-Euclidean dissimilarity such as Bray-Curtis gives negative eigenvalues,
whose axes can't be drawn. With rows, `loadings` correlate each column with
each axis (`{ variable, pcoa1, ... }`), for the arrows of `plot.ordiplot`.

Inherited from `Transformer`: `load()`, `transform()`, `fitTransform()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`.

#### Example

```ts
const pcoa = new mva.PCoA({ metric: 'braycurtis' }).fit({ data: sites, columns: species });
pcoa.model.varianceExplained;  // share of the positive eigenvalues, per axis
pcoa.model.negativeShare;      // |sum of negative eigenvalues| / sum of positive ones
plot.ordiplot(pcoa.model).show(Plot);
```

#### Extends

- `Transformer`

#### Constructors

##### Constructor

```ts
new PCoA(params?): PCoA;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params?` | \{ `metric?`: `string` \| `Function`; `k?`: `number` \| `null`; `omit_missing?`: `boolean`; \} | - |
| `params.metric?` | `string` \| `Function` | Dissimilarity between rows: 'braycurtis', 'jaccard', 'gower', 'manhattan'... (`ml.distances.getDistanceFunction`) or a function (a, b) => number |
| `params.k?` | `number` \| `null` | Axes to keep; null keeps every axis with a positive eigenvalue |
| `params.omit_missing?` | `boolean` | Table fits: drop rows with a missing value |

#### Methods

##### fit()

```ts
fit(X): PCoA;
```

Fit the ordination.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | \| `number`[][] \| \{ `data`: `Object` \| `Object`[]; `columns`: `string`[]; `omit_missing?`: `boolean`; \} \| \{ `dissimilarity`: `number`[][]; \} | Rows, a table, or `{ dissimilarity }` (a symmetric matrix) |

###### Returns

[`PCoA`](#pcoa)

##### summary()

```ts
summary(): object;
```

The fit in brief.

###### Returns

`object`

###### nAxes

```ts
nAxes: number;
```

###### eigenvalues

```ts
eigenvalues: number[];
```

###### varianceExplained

```ts
varianceExplained: number[];
```

###### negativeEigenvalues

```ts
negativeEigenvalues: number;
```

###### negativeShare

```ts
negativeShare: number;
```

###### metric

```ts
metric: string;
```

##### toJSON()

```ts
toJSON(): object;
```

The estimator, fitted or not, as a plain object for `JSON.stringify`;
the class's `fromJSON` restores it, predicting as before. Every field is
saved (nested estimators, trees and encoders included), as are numbers
JSON cannot hold (NaN, ±Infinity). A parameter that is a function (a
custom metric or criterion) cannot be saved and throws; `random`, used
only when fitting, is left out. Subclasses with their own format override
this and `fromJSON`.

###### Returns

`object`

###### \_\_class\_\_

```ts
__class__: string = 'PCoA';
```

###### params

```ts
params: object;
```

###### params.metric

```ts
metric: string | Function = 'euclidean';
```

###### params.k

```ts
k: number | null = null;
```

###### params.omit\_missing

```ts
omit_missing: boolean = true;
```

###### model

```ts
model: 
  | {
  scores: Object[];
  loadings: Object[] | null;
  eigenvalues: any;
  varianceExplained: any;
  allEigenvalues: any;
  negativeEigenvalues: any;
  negativeShare: any;
  points: any;
  featureNames: any;
  metric: any;
  n: any;
}
  | null;
```

###### fitted

```ts
fitted: boolean;
```

##### fromJSON()

```ts
static fromJSON(obj?): PCoA;
```

Restore a fitted PCoA from `toJSON()`'s object.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | `Object` | - |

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

Alias for [RDA#permutationTest](#permutationtest-1) mirroring R's `anova(rda_model)`.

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
