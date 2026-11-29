---
layout: default
title: silhouette
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/silhouette
---
# silhouette

## Functions

### silhouetteSamples()

```ts
function silhouetteSamples(X, labels): object[];
```

Compute the silhouette value for each sample

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | \| `number`[][] \| \{ `data`: `number`[][]; `columns`: `string`[]; \} | Data matrix (n × p) or an options object with data/columns |
| `labels` | `number`[] \| `string`[] | Cluster label for each sample (length n) |

#### Returns

`object`[]

Per-sample silhouette records

***

### silhouetteByCluster()

```ts
function silhouetteByCluster(X, labels): object[];
```

Group per-sample silhouette values by cluster and compute cluster averages

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | \| `number`[][] \| \{ `data`: `number`[][]; `columns`: `string`[]; \} | Data matrix (n × p) or an options object with data/columns |
| `labels` | `number`[] \| `string`[] | Cluster label for each sample (length n) |

#### Returns

`object`[]

Clusters sorted by descending average silhouette
