---
layout: default
title: dbscan
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/dbscan
---
# dbscan

## Functions

### fit()

```ts
function fit(X, options?): Object;
```

Fit DBSCAN clustering model

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any` | Data matrix (n samples × d features) |
| `options` | `Object` | {eps: neighborhood radius, minSamples: min points for core} |

#### Returns

`Object`

{labels, nClusters, nNoise, coreSampleIndices}

***

### predict()

```ts
function predict(
   model, 
   X, 
   X_train, 
   eps): number[];
```

Predict cluster labels for new data points
Note: DBSCAN doesn't naturally support prediction on new points.
This implementation assigns new points to the cluster of their nearest core point
if within eps distance, otherwise marks as noise.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted model from fit() |
| `X` | `number`[][] | New data points |
| `X_train` | `number`[][] | Original training data |
| `eps` | `number` | Maximum distance for neighborhood |

#### Returns

`number`[]

Cluster labels
