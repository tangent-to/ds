---
layout: default
title: hdbscan
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/hdbscan
---
# hdbscan

## Functions

### fit()

```ts
function fit(X, options?): Object;
```

Fit HDBSCAN.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Numeric rows (n samples × p features), a Matrix, an array of records, or a declarative `{ data, columns, omit_missing }` object. |
| `options?` | \{ `minClusterSize?`: `number`; `minSamples?`: `number` \| `null`; `metric?`: `string`; `alpha?`: `number`; `clusterSelectionMethod?`: `string`; `clusterSelectionEpsilon?`: `number`; `allowSingleCluster?`: `boolean`; `maxClusterSize?`: `number` \| `null`; \} | HDBSCAN options. |
| `options.minClusterSize?` | `number` | Smallest group counted as a cluster. |
| `options.minSamples?` | `number` \| `null` | Neighbours (the point included) defining the core distance; null means `minClusterSize`. |
| `options.metric?` | `string` | 'euclidean', 'manhattan' or 'chebyshev'. |
| `options.alpha?` | `number` | Distances are divided by alpha in the mutual reachability. |
| `options.clusterSelectionMethod?` | `string` | 'eom' (excess of mass) or 'leaf'. |
| `options.clusterSelectionEpsilon?` | `number` | Clusters split below this distance are merged. |
| `options.allowSingleCluster?` | `boolean` | Whether the root may be the only cluster. |
| `options.maxClusterSize?` | `number` \| `null` | Largest cluster 'eom' may select (null: no limit). |

#### Returns

`Object`

`{ labels, probabilities, nClusters, nNoise, coreDistances, singleLinkageTree,
  condensedTree, stabilities, selectedClusters }`.

***

### fitPredict()

```ts
function fitPredict(X, options?): number[];
```

Fit HDBSCAN and return the labels only.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Data, as for `fit`. |
| `options?` | `Object` | HDBSCAN options, as for `fit`. |

#### Returns

`number`[]

Cluster labels, -1 for noise.
