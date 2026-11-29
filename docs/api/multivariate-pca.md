---
layout: default
title: pca
parent: Multivariate Analysis
grand_parent: API Reference
permalink: /api/multivariate/pca
---
# pca

## Functions

### fit()

```ts
function fit(X, options?): Object;
```

Fit PCA model

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] \| [`Matrix`](/api/core/linalg#matrix) | Data matrix (n x p) |
| `options` | `Object` | {scale: boolean, center: boolean} |

#### Returns

`Object`

PCA model

***

### transform()

```ts
function transform(model, X): Object[];
```

Transform new data using fitted PCA model

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted PCA model |
| `X` | `Object` \| `number`[][] \| `Object`[] | New data: a matrix, row objects, or a table `{ data, columns }` (`X` an alias of `columns`; columns default to the fitted ones; rows missing a value dropped unless `naOmit: false`) |

#### Returns

`Object`[]

Transformed scores

***

### cumulativeVariance()

```ts
function cumulativeVariance(model): number[];
```

Get cumulative variance explained

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted PCA model |

#### Returns

`number`[]

Cumulative variance explained
