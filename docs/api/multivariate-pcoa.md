---
layout: default
title: pcoa
parent: Multivariate Analysis
grand_parent: API Reference
permalink: /api/multivariate/pcoa
---
# pcoa

## Functions

### fit()

```ts
function fit(input, options?): Object;
```

Fit a principal coordinates analysis.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `input` | \| `number`[][] \| \{ `data`: `Object` \| `Object`[]; `columns`: `string`[]; `omit_missing?`: `boolean`; \} \| \{ `dissimilarity`: `number`[][]; \} | Rows (dissimilarities computed with `metric`), a table, or `{ dissimilarity }`, a symmetric matrix |
| `options?` | \{ `metric?`: `string` \| `Function`; `k?`: `number` \| `null`; \} | - |
| `options.metric?` | `string` \| `Function` | Dissimilarity between rows, a name of `ml.distances.getDistanceFunction` ('braycurtis', 'jaccard', 'gower'...) or a function (a, b) => number |
| `options.k?` | `number` \| `null` | Axes to keep; null keeps every axis with a positive eigenvalue |

#### Returns

`Object`

`{ points, eigenvalues, positiveEigenvalues, varianceExplained, negativeEigenvalues,
  negativeShare, correlations, featureNames, n, metric }`. `eigenvalues` are those of the
  Gower-centred matrix (R's `cmdscale(d, eig = TRUE)$eig`); `varianceExplained` is each kept
  eigenvalue over the sum of the positive ones; `negativeShare` is the sum of the negative eigenvalues
  over that of the positive ones, in absolute value; `correlations` (rows given) correlate each column
  with each axis.
