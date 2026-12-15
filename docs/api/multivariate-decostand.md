---
layout: default
title: decostand
parent: Multivariate Analysis
grand_parent: API Reference
permalink: /api/multivariate/decostand
---
# decostand

## Functions

### total()

```ts
function total(input): number[][] | Object[];
```

Relative abundances: each value divided by its row total, as vegan's
`decostand(x, "total")`. An empty row stays at zero.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `input` | \| `number`[][] \| \{ `data`: `Object`[]; `columns`: `string`[]; \} | - |

#### Returns

`number`[][] \| `Object`[]

Same shape as the input

***

### hellinger()

```ts
function hellinger(input): number[][] | Object[];
```

Hellinger transformation: the square root of the relative abundances, as
vegan's `decostand(x, "hellinger")`. Euclidean distances on the result are
Hellinger distances, so PCA, RDA and k-means can be run on species data
(Legendre and Gallagher, 2001).

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `input` | \| `number`[][] \| \{ `data`: `Object`[]; `columns`: `string`[]; \} | - |

#### Returns

`number`[][] \| `Object`[]

Same shape as the input

#### Example

```ts
mva.decostand.hellinger([[1, 3], [0, 4]]); // [[0.5, 0.866], [0, 1]]
```

***

### presenceAbsence()

```ts
function presenceAbsence(input): number[][] | Object[];
```

Presence-absence: 1 where the value is above zero, 0 elsewhere, as vegan's
`decostand(x, "pa")`.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `input` | \| `number`[][] \| \{ `data`: `Object`[]; `columns`: `string`[]; \} | - |

#### Returns

`number`[][] \| `Object`[]

Same shape as the input

***

### chiSquare()

```ts
function chiSquare(input): number[][] | Object[];
```

Chi-square transformation, as vegan's `decostand(x, "chi.square")`: each
value divided by its row total and by the square root of its column total,
times the square root of the grand total. Euclidean distances on the result
are the chi-square distances that correspondence analysis preserves.
Columns that sum to zero become zero.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `input` | \| `number`[][] \| \{ `data`: `Object`[]; `columns`: `string`[]; \} | - |

#### Returns

`number`[][] \| `Object`[]

Same shape as the input
