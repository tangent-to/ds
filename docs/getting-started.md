---
layout: default
title: Getting Started
nav_order: 2
description: "Install tangent/ds and run a first analysis"
permalink: /getting-started
---

# Getting started
{: .no_toc }

1. TOC
{:toc}

## Install

In the browser or an [Observable](https://observablehq.com) notebook, import
from a CDN:

```javascript
import * as ds from 'https://esm.sh/@tangent.to/ds';
```

Example notebooks: [Data science with tangent/ds](https://observablehq.com/collection/@essi/data-science-with-tangent).

For a bundler, Node or Deno:

```bash
npm install @tangent.to/ds
deno add jsr:@tangent/ds
```

```javascript
import * as ds from '@tangent.to/ds';
```

Deno also runs Jupyter notebooks: `deno jupyter --install`, then start `jupyter`.

## First analysis

Compare the body mass of two penguin species with a t-test:

```javascript
const response = await fetch('https://cdn.jsdelivr.net/npm/vega-datasets@2/data/penguins.json');
const penguins = await response.json();

const mass = (species) => penguins
  .filter((d) => d.Species === species && d['Body Mass (g)'] != null)
  .map((d) => d['Body Mass (g)']);

const ttest = ds.stats.hypothesis.twoSampleTTest(mass('Adelie'), mass('Gentoo'));
console.log(ttest.statistic, ttest.pValue);
```

## Inputs

Estimators accept numeric arrays, or a `{ data, ... }` object where `data` is
an array of row objects and columns are named:

```javascript
// Arrays
new ds.ml.KNNClassifier({ k: 1 }).fit([[1, 2], [2, 1], [3, 4], [4, 3]], [0, 0, 1, 1]);

// Named columns: X and y for supervised models, columns for PCA, k-means, HCA
knn.fit({ data, X: ['a', 'b'], y: 'label' });
pca.fit({ data, columns: ['a', 'b', 'c'] });

// Formula (GLM)
glm.fit({ formula: 'c ~ a + b', data });
```

With named columns or a formula, a GLM drops the rows that miss a value
(`null`, `undefined`, `NaN`) in one of its variables, as R's `na.omit` does;
`predict` returns `NaN` for a row with a missing predictor.

## Fit, transform, predict

```javascript
const features = ['Beak Length (mm)', 'Beak Depth (mm)', 'Flipper Length (mm)', 'Body Mass (g)'];
const complete = penguins.filter((d) => features.every((f) => d[f] != null));

const split = ds.ml.validation.trainTestSplit(
  { data: complete, X: features, y: 'Species' },
  { ratio: 0.7, shuffle: true, seed: 42 },
);

const scaler = new ds.ml.preprocessing.StandardScaler()
  .fit({ data: split.train.data, columns: features });
const train = scaler.transform({ data: split.train.data, columns: features });
const test = scaler.transform({ data: split.test.data, columns: features });

const knn = new ds.ml.KNNClassifier({ k: 5 });
knn.fit({ data: train.data, X: features, y: 'Species' });
const predicted = knn.predict({ data: test.data, X: features });
ds.ml.metrics.accuracy(test.data.map((d) => d.Species), predicted);
```

## Plot

`ds.plot` functions return a specification; pass Observable Plot to `.show()`
to render it:

```javascript
import * as Plot from '@observablehq/plot';

const pca = new ds.mva.PCA({ center: true, scale: true });
pca.fit({ data: complete, columns: features });
ds.plot.ordiplot(pca.model, { colorBy: complete.map((d) => d.Species), showLoadings: true }).show(Plot);
```

## Save a model

Estimators with `toJSON()` / `fromJSON()` (GLM, PCA, LDA, RDA, CA, CCA, PCoA, NMDS, CanCor, k-means,
DBSCAN, HCA, polynomial, Gaussian process, MLP, `Pipeline`, `StandardScaler`) round-trip
through JSON:

```javascript
const saved = JSON.stringify(pca.toJSON());
const restored = ds.mva.PCA.fromJSON(JSON.parse(saved));
```

## Next

- [Tutorials](tutorials)
- [API reference](api)
- [Issues](https://github.com/tangent-to/ds/issues)
