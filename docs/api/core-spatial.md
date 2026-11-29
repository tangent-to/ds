---
layout: default
title: spatial
parent: Core Utilities
grand_parent: API Reference
permalink: /api/core/spatial
---
# spatial

## Classes

### KDTree

KD-Tree for efficient spatial queries

#### Constructors

##### Constructor

```ts
new KDTree(points, metric?): KDTree;
```

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `points` | `any` | `undefined` |
| `metric` | `string` | `'euclidean'` |

#### Methods

##### knn()

```ts
knn(point, k): object[];
```

Find k nearest neighbors

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `point` | `number`[] | Query point |
| `k` | `number` | Number of neighbors |

###### Returns

`object`[]

##### radiusSearch()

```ts
radiusSearch(point, radius): object[];
```

Find all neighbors within radius

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `point` | `number`[] | Query point |
| `radius` | `number` | Search radius |

###### Returns

`object`[]

## Functions

### buildKDTree()

```ts
function buildKDTree(points, metric?): KDTree;
```

Build KD-tree from data

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `points` | `number`[][] | `undefined` | Data points |
| `metric` | `string` \| `Function` | `'euclidean'` | Distance metric |

#### Returns

[`KDTree`](#kdtree)
