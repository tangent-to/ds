---
layout: default
title: nmds
parent: Multivariate Analysis
grand_parent: API Reference
permalink: /api/multivariate/nmds
---
# nmds

## Functions

### isotonic()

```ts
function isotonic(y, w?): Float64Array<ArrayBufferLike>;
```

Isotonic (non-decreasing) least-squares fit by pool-adjacent-violators.

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `y` | `ArrayLike`\<`number`\> | `undefined` | Values, in the order the fit must follow |
| `w?` | `ArrayLike`\<`number`\> | `null` | Weights (default 1) |

#### Returns

`Float64Array`\<`ArrayBufferLike`\>

Fitted values, non-decreasing

***

### fit()

```ts
function fit(input, options?): object;
```

Fit non-metric multidimensional scaling.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `input` | \| `number`[][] \| \{ `dissimilarity`: `number`[][]; \} | Rows of non-negative values (abundances), whose dissimilarities are computed with `metric`, or `{ dissimilarity }`, a precomputed symmetric matrix |
| `options?` | \{ `k?`: `number`; `metric?`: `string` \| `Function`; `tries?`: `number`; `maxIter?`: `number`; `tol?`: `number`; `seed?`: `number` \| `null`; \} | - |
| `options.k?` | `number` | Number of dimensions |
| `options.metric?` | `string` \| `Function` | Dissimilarity for rows (a name of `ml.distances.getDistanceFunction`, or a function) |
| `options.tries?` | `number` | Starts: classical scaling, then random configurations |
| `options.maxIter?` | `number` | SMACOF iterations per try |
| `options.tol?` | `number` | Stop a try when the stress changes by less than this |
| `options.seed?` | `number` \| `null` | Seed of the random starts; null uses Math.random |

#### Returns

`object`

`stresses` holds each try's final stress; `shepard` the pairs sorted by dissimilarity

##### points

```ts
points: number[][];
```

##### stress

```ts
stress: number;
```

##### converged

```ts
converged: boolean;
```

##### tries

```ts
tries: number;
```

##### stresses

```ts
stresses: number[];
```

##### iterations

```ts
iterations: number;
```

##### k

```ts
k: number;
```

##### dissimilarity

```ts
dissimilarity: number[][];
```

##### shepard

```ts
shepard: object;
```

###### shepard.dissimilarity

```ts
dissimilarity: number[];
```

###### shepard.distance

```ts
distance: number[];
```

###### shepard.fitted

```ts
fitted: number[];
```

***

### wascores()

```ts
function wascores(
   points, 
   X, 
   options?): number[][];
```

Species scores as weighted averages of the site scores, as vegan's
`wascores(points, x, expand)`. With `expand`, each axis is stretched about
its weighted mean so that the weighted variance of the species scores
equals that of the site scores (weighted averages shrink towards the
centre).

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `points` | `number`[][] | Site scores (n x k) |
| `X` | `number`[][] | Abundances (n sites x p species), non-negative |
| `options?` | \{ `expand?`: `boolean`; \} | - |
| `options.expand?` | `boolean` | - |

#### Returns

`number`[][]

Species scores (p x k); NaN for a species absent from every site
