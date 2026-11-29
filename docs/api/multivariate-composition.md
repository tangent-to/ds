---
layout: default
title: composition
parent: Multivariate Analysis
grand_parent: API Reference
permalink: /api/multivariate/composition
---
# composition

## Classes

### CompositionalImputer

Fit/transform wrapper around [imputeMissing](#imputemissing), for leakage-free
cross-validation.

`fit()` learns the CLR mean of a training composition (zeros and missing
cells both treated as missing), `transform()` completes each row of new
data toward it, the observed parts kept.

#### Example

```ts
const imp = new CompositionalImputer().fit(trainComp);
const testZ = imp.transform(testComp); // completed with train-only stats
```

#### Constructors

##### Constructor

```ts
new CompositionalImputer(opts?): CompositionalImputer;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts?` | \{ `maxIter?`: `number`; `tol?`: `number`; \} | - |
| `opts.maxIter?` | `number` | EM iterations for the training fit. |
| `opts.tol?` | `number` | Convergence tolerance for the training fit. |

#### Methods

##### fit()

```ts
fit(mat): CompositionalImputer;
```

Learn the CLR mean of the (imputed) training composition.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `mat` | `number`[][] | Training composition with zeros/missing. |

###### Returns

[`CompositionalImputer`](#compositionalimputer)

this

##### transform()

```ts
transform(mat): number[][];
```

Complete each row of `mat` toward the learned CLR mean.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `mat` | `number`[][] | Composition with zeros/missing. |

###### Returns

`number`[][]

Strictly-positive completed composition.

##### fitTransform()

```ts
fitTransform(mat): number[][];
```

Convenience: fit then transform the same matrix.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `mat` | `number`[][] | Composition with zeros/missing values (n samples × D parts) |

###### Returns

`number`[][]

Strictly-positive completed composition

***

### CompositionalOutlierDetector

Detect compositional outliers via the Mahalanobis distance in log-ratio
space, tested as a chi-squared variable (Filzmoser & Hron; Parent & Dafir,
1992).

`fit(reference)` estimates the centroid and (pseudo-inverse) covariance of
CLR or ILR coordinates, e.g. on a high-yielding subpopulation; `test(mat)`
returns `{ distances, pValues, outliers, df }` (squared distances,
chi-squared with D - 1 df). `compositionalOutliers` does both in one call.

#### Constructors

##### Constructor

```ts
new CompositionalOutlierDetector(opts?): CompositionalOutlierDetector;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts?` | \{ `transform?`: `"clr"` \| `"ilr"`; `alpha?`: `number`; \} | - |
| `opts.transform?` | `"clr"` \| `"ilr"` | Log-ratio coordinates to use. |
| `opts.alpha?` | `number` | Significance level for the outlier flag. |

#### Methods

##### fit()

```ts
fit(mat): CompositionalOutlierDetector;
```

Estimate the centroid and (pseudo-inverse) covariance in log-ratio space
from a reference composition - e.g. a healthy / high-yielding subpopulation.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `mat` | `number`[][] | Strictly-positive reference composition. |

###### Returns

[`CompositionalOutlierDetector`](#compositionaloutlierdetector)

this

##### distance()

```ts
distance(mat): number[];
```

Squared Mahalanobis distance in log-ratio space for each row of `mat`.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `mat` | `any` |

###### Returns

`number`[]

##### pValue()

```ts
pValue(mat): number[];
```

Chi-squared p-value (upper tail, as R's `pchisq(D2, df, lower.tail =
FALSE)`) for each row's squared Mahalanobis distance.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `mat` | `number`[][] | Composition(s) to test |

###### Returns

`number`[]

One p-value per row

##### test()

```ts
test(mat): object;
```

Test rows for compositional outlyingness against the fitted reference.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `mat` | `number`[][] | Composition(s) to test (e.g. all experimental samples, or external standards to project). |

###### Returns

`object`

###### distances

```ts
distances: number[];
```

###### pValues

```ts
pValues: number[];
```

###### outliers

```ts
outliers: boolean[];
```

###### df

```ts
df: number;
```

## Variables

### centralize

```ts
const centralize: (mat) => any[] | any[][] = center;
```

Alias for center

Centers compositions by geometric mean

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `mat` | `any`[] \| `any`[][] | Input compositional data |

#### Returns

`any`[] \| `any`[][]

Centered composition

## Functions

### closure()

```ts
function closure(mat): any[] | any[][];
```

Normalizes rows to sum to 1 (closure operation)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `mat` | `any`[] \| `any`[][] | Input compositional data |

#### Returns

`any`[] \| `any`[][]

Closed composition (rows sum to 1)

***

### multiplicativeReplacement()

```ts
function multiplicativeReplacement(mat, delta?): any[] | any[][];
```

Multiplicative replacement of zeros (Martín-Fernández, Barceló-Vidal &
Pawlowsky-Glahn, 2003).

Rows are closed to sum to 1; a zero part becomes `δ_j`, the non-zero parts
are multiplied by `1 − Σ δ_k` over the zeros, so their ratios are kept. A
row without zeros is only closed.

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `mat` | `any`[] \| `any`[][] | `undefined` | Compositional data: non-negative, every row with a positive total. Rows need not be closed. |
| `delta?` | `number` \| `number`[] | `1e-6` | Threshold for the zeros, as a proportion of the row total: one number, or one per part. |

#### Returns

`any`[] \| `any`[][]

Closed composition with no zeros, in the shape
  of the input (vector or matrix).

#### Throws

On a negative value, a zero row total, a bad `delta`, or a
  row whose zeros' thresholds sum to 1 or more.

***

### power()

```ts
function power(mat, pow): any[] | any[][];
```

Raises components to a power and renormalizes

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `mat` | `any`[] \| `any`[][] | Input compositional data |
| `pow` | `any` | - |

#### Returns

`any`[] \| `any`[][]

Powered and renormalized composition

***

### center()

```ts
function center(mat): any[] | any[][];
```

Centers compositions by geometric mean

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `mat` | `any`[] \| `any`[][] | Input compositional data |

#### Returns

`any`[] \| `any`[][]

Centered composition

***

### clr()

```ts
function clr(
   mat, 
   handleZeros?, 
   delta?): any[] | any[][];
```

Centered log-ratio transformation (CLR)

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `mat` | `any`[] \| `any`[][] | `undefined` | Input compositional data (positive values) |
| `handleZeros` | `boolean` | `false` | If true, replace zeros before transform |
| `delta` | `number` \| `number`[] | `1e-6` | Threshold for zeros, passed to [multiplicativeReplacement](#multiplicativereplacement) |

#### Returns

`any`[] \| `any`[][]

CLR-transformed data

***

### clrInv()

```ts
function clrInv(mat): any[] | any[][];
```

Inverse centered log-ratio transformation

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `mat` | `any`[] \| `any`[][] | CLR-transformed data |

#### Returns

`any`[] \| `any`[][]

Composition (rows sum to 1)

***

### alr()

```ts
function alr(
   mat, 
   denomIdx?, 
   handleZeros?, 
   delta?): any[] | any[][];
```

Additive log-ratio transformation (ALR)
Uses the last component as the reference denominator

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `mat` | `any`[] \| `any`[][] | `undefined` | Input compositional data |
| `denomIdx` | `number` \| `null` | `null` | Index of denominator component (default: last) |
| `handleZeros` | `boolean` | `false` | If true, replace zeros before transform |
| `delta` | `number` \| `number`[] | `1e-6` | Threshold for zeros, passed to [multiplicativeReplacement](#multiplicativereplacement) |

#### Returns

`any`[] \| `any`[][]

ALR-transformed data (dimension reduced by 1)

***

### alrInv()

```ts
function alrInv(mat, denomIdx?): any[] | any[][];
```

Inverse additive log-ratio transformation

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `mat` | `any`[] \| `any`[][] | `undefined` | ALR-transformed data |
| `denomIdx` | `number` \| `null` | `null` | Index where denominator was (default: last) |

#### Returns

`any`[] \| `any`[][]

Composition (rows sum to 1)

***

### sbpBasis()

```ts
function sbpBasis(partition): any[][];
```

Constructs orthonormal basis from sequential binary partition

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `partition` | `any`[][] | Sequential binary partition matrix |

#### Returns

`any`[][]

Orthonormal basis for ILR

***

### ilr()

```ts
function ilr(
   mat, 
   basis?, 
   handleZeros?, 
   delta?): any[] | any[][];
```

Isometric log-ratio transformation (ILR)

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `mat` | `any`[] \| `any`[][] | `undefined` | Input compositional data |
| `basis` | `any`[][] \| `null` | `null` | Orthonormal basis (default: Gram-Schmidt basis) |
| `handleZeros` | `boolean` | `false` | If true, replace zeros before transform |
| `delta` | `number` \| `number`[] | `1e-6` | Threshold for zeros, passed to [multiplicativeReplacement](#multiplicativereplacement) |

#### Returns

`any`[] \| `any`[][]

ILR-transformed data

***

### ilrInv()

```ts
function ilrInv(mat, basis?): any[] | any[][];
```

Inverse isometric log-ratio transformation

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `mat` | `any`[] \| `any`[][] | `undefined` | ILR-transformed data |
| `basis` | `any`[][] \| `null` | `null` | Orthonormal basis used in forward transform |

#### Returns

`any`[] \| `any`[][]

Composition (rows sum to 1)

***

### inner()

```ts
function inner(x, y): number | any[];
```

Computes inner product in the Aitchison simplex

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `any`[] \| `any`[][] | First composition |
| `y` | `any`[] \| `any`[][] | Second composition |

#### Returns

`number` \| `any`[]

Inner product(s)

***

### imputeMissing()

```ts
function imputeMissing(mat, opts?): number[][];
```

Impute missing values in compositional data, respecting the simplex.

Missing cells (`null`, `undefined` or `NaN`) are filled by an EM-style
iteration in CLR space toward the CLR mean of the complete rows (all rows
when fewer than two), the observed parts kept; imputed values are strictly
positive. Zeros are not touched: see
[multiplicativeReplacement](#multiplicativereplacement).

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `mat` | `number`[][] | Composition with missing entries. |
| `opts?` | \{ `maxIter?`: `number`; `tol?`: `number`; \} | - |
| `opts.maxIter?` | `number` | Maximum EM iterations. |
| `opts.tol?` | `number` | Convergence tolerance on the CLR mean. |

#### Returns

`number`[][]

Completed, strictly-positive composition.

***

### compositionalOutliers()

```ts
function compositionalOutliers(mat, opts?): object;
```

Detect compositional outliers via the Mahalanobis distance in log-ratio
space, tested as a chi-squared variable (Filzmoser & Hron; Parent & Dafir,
1992). Convenience wrapper around [CompositionalOutlierDetector](#compositionaloutlierdetector) that
fits on `mat` (or a `reference` subset of it) and tests `mat`.

For testing *new* points against the fitted reference (e.g. external
standards), fit a detector once and call `.test(newComposition)` - no manual
projection needed.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `mat` | `number`[][] | Strictly-positive composition. |
| `opts?` | \{ `reference?`: `boolean`[]; `alpha?`: `number`; `transform?`: `"clr"` \| `"ilr"`; \} | - |
| `opts.reference?` | `boolean`[] | Mask selecting the rows that define the centroid/covariance (default: all rows). |
| `opts.alpha?` | `number` | - |
| `opts.transform?` | `"clr"` \| `"ilr"` | - |

#### Returns

`object`

##### distances

```ts
distances: number[];
```

##### pValues

```ts
pValues: number[];
```

##### outliers

```ts
outliers: boolean[];
```

##### df

```ts
df: number;
```

##### center

```ts
center: number[];
```

##### covInverse

```ts
covInverse: number[][];
```

##### detector

```ts
detector: CompositionalOutlierDetector;
```
