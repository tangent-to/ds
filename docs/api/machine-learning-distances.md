---
layout: default
title: distances
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/distances
---
# distances

## Functions

### euclidean()

```ts
function euclidean(a, b): number;
```

Euclidean distance (L2 norm)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `a` | `number`[] | First vector |
| `b` | `number`[] | Second vector |

#### Returns

`number`

Euclidean distance

***

### manhattan()

```ts
function manhattan(a, b): number;
```

Manhattan distance (L1 norm, taxicab distance)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `a` | `number`[] | First vector |
| `b` | `number`[] | Second vector |

#### Returns

`number`

Manhattan distance

***

### minkowski()

```ts
function minkowski(
   a, 
   b, 
   p?): number;
```

Minkowski distance (generalized Lp norm)

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `a` | `number`[] | `undefined` | First vector |
| `b` | `number`[] | `undefined` | Second vector |
| `p` | `number` | `2` | Order parameter (p=1: Manhattan, p=2: Euclidean, p=∞: Chebyshev) |

#### Returns

`number`

Minkowski distance

***

### chebyshev()

```ts
function chebyshev(a, b): number;
```

Chebyshev distance (L∞ norm, maximum metric)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `a` | `number`[] | First vector |
| `b` | `number`[] | Second vector |

#### Returns

`number`

Chebyshev distance

***

### cosine()

```ts
function cosine(a, b): number;
```

Cosine distance (1 - cosine similarity)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `a` | `number`[] | First vector |
| `b` | `number`[] | Second vector |

#### Returns

`number`

Cosine distance (0 = identical direction, 2 = opposite)

***

### hamming()

```ts
function hamming(a, b): number;
```

Hamming distance (for categorical/binary data)
Counts the number of positions where elements differ

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `a` | `any`[] | First vector |
| `b` | `any`[] | Second vector |

#### Returns

`number`

Hamming distance

***

### canberra()

```ts
function canberra(a, b): number;
```

Canberra distance (weighted version of Manhattan distance)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `a` | `number`[] | First vector |
| `b` | `number`[] | Second vector |

#### Returns

`number`

Canberra distance

***

### braycurtis()

```ts
function braycurtis(a, b): number;
```

Bray-Curtis dissimilarity, as vegan's `vegdist(x, "bray")`: the sum of the
absolute differences over the sum of the two rows. Meant for abundances
(counts, covers, biomasses): non-negative values, where a species absent
from both sites says nothing about their resemblance. Two empty rows give
NaN, as in vegan.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `a` | `number`[] | First row (non-negative) |
| `b` | `number`[] | Second row (non-negative) |

#### Returns

`number`

Dissimilarity between 0 and 1

***

### jaccard()

```ts
function jaccard(
   a, 
   b, 
   options?): number;
```

Jaccard dissimilarity. On presence-absence (`binary: true`, the default):
1 minus the species shared over the species present in either row. With
`binary: false`, vegan's quantitative Jaccard, 2B / (1 + B) where B is the
Bray-Curtis dissimilarity. Note that vegan's `vegdist(x, "jaccard")`
defaults to the quantitative form; this function defaults to the classic
presence-absence one. Two empty rows give NaN.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `a` | `number`[] | First row (non-negative) |
| `b` | `number`[] | Second row (non-negative) |
| `options?` | \{ `binary?`: `boolean`; \} | - |
| `options.binary?` | `boolean` | Presence-absence (any value above 0 is a presence) |

#### Returns

`number`

Dissimilarity between 0 and 1

***

### distanceMatrix()

```ts
function distanceMatrix(X, metric?): number[][];
```

Matrix of the distances between every pair of rows.

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `number`[][] | `undefined` | Rows |
| `metric?` | `string` \| `Function` | `"euclidean"` | A metric name of `getDistanceFunction`, or a function (a, b) => distance |

#### Returns

`number`[][]

Symmetric n x n matrix with zeros on the diagonal

***

### gower()

```ts
function gower(
   a, 
   b, 
   options?): number;
```

Gower distance for mixed-type data (numeric + categorical)
Handles missing values gracefully

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `a` | `any`[] | First vector (can contain numbers, strings, or null/undefined) |
| `b` | `any`[] | Second vector |
| `options` | \{ `types`: `string`[]; `ranges`: `number`[]; \} | Configuration |
| `options.types` | `string`[] | Array indicating type of each feature: 'numeric' or 'categorical' |
| `options.ranges` | `number`[] | Array of ranges for numeric features (max - min) |

#### Returns

`number`

Gower distance (0 = identical, 1 = maximally different)

***

### createGowerDistance()

```ts
function createGowerDistance(data, types?): Function;
```

Create a Gower distance function with pre-computed ranges
Useful for KNN when you want to compute ranges once from training data

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `data` | `any`[][] | `undefined` | Training data to compute ranges from |
| `types` | `string`[] | `null` | Feature types ('numeric' or 'categorical') |

#### Returns

`Function`

Configured Gower distance function

***

### getDistanceFunction()

```ts
function getDistanceFunction(metric): Function;
```

Get distance function by name

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `metric` | `string` \| `Function` | Metric name or custom function |

#### Returns

`Function`

Distance function
