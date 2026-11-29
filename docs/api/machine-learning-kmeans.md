---
layout: default
title: kmeans
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/kmeans
---
# kmeans

## Functions

### fit()

```ts
function fit(X, options?): Object;
```

Fit k-means clustering model

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any` | Data matrix (n samples × d features) |
| `options` | `Object` | {k: number of clusters, maxIter: max iterations, tol: tolerance} |

#### Returns

`Object`

{labels, centroids, inertia, iterations, converged}

***

### predict()

```ts
function predict(model, X): number[];
```

Predict cluster labels for new data

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted model from fit() |
| `X` | `number`[][] | New data points |

#### Returns

`number`[]

Cluster labels

***

### silhouetteScore()

```ts
function silhouetteScore(X, labels): number;
```

Silhouette score for clustering quality: the mean of
`silhouette.silhouetteSamples`, as scikit-learn's `silhouette_score` (a row
alone in its cluster counts 0). Labels may be any values; 0 when there are
no rows or one cluster (where sklearn raises an error).

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Data points |
| `labels` | `number`[] | Cluster assignments |

#### Returns

`number`

Silhouette score (range: -1 to 1, higher is better)
