---
layout: default
title: hca
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/hca
---
# hca

## Functions

### fit()

```ts
function fit(X, options?): Object;
```

Fit hierarchical clustering

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Data matrix |
| `options` | `Object` | {linkage: 'single'|'complete'|'average'|'ward'} |

#### Returns

`Object`

{dendrogram, distances}

***

### cut()

```ts
function cut(model, k): number[];
```

Cut a hierarchical clustering dendrogram into k flat clusters

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted HCA model with { dendrogram, linkage, n } |
| `k` | `number` | Desired number of clusters (1 ≤ k ≤ n) |

#### Returns

`number`[]

Cluster label for each of the n samples

***

### cutHeight()

```ts
function cutHeight(model, height): number[];
```

Cut a hierarchical clustering dendrogram at a given merge height

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted HCA model with { dendrogram, linkage, n } |
| `height` | `number` | Non-negative distance threshold; merges with distance above it are not applied |

#### Returns

`number`[]

Cluster label for each of the n samples
