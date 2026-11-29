---
layout: default
title: Examples
nav_order: 5
permalink: /examples
---

# Examples

Short snippets. `myData` is an array of row objects and `features` a list of column names. For longer walkthroughs, see [Tutorials](tutorials).

## Statistical analysis

### T-test

```javascript
import * as ds from '@tangent.to/ds';

const group1 = [5.1, 4.9, 4.7, 4.6, 5.0];
const group2 = [7.0, 6.4, 6.9, 6.5, 6.3];

const result = ds.stats.hypothesis.twoSampleTTest(group1, group2);
console.log(`p-value: ${result.pValue}`);
```

### Linear regression

```javascript
const glm = new ds.stats.GLM({ family: 'gaussian' });
glm.fit({
  X: ['height', 'weight'],
  y: 'blood_pressure',
  data: healthData
});

console.log(glm.summary());
```

## Machine learning

### Classification

```javascript
const knn = new ds.ml.KNNClassifier({ k: 5 });
knn.fit({ data: trainData, X: features, y: 'species' });

const predictions = knn.predict({ data: testData, X: features });
```

### Cross-validation

```javascript
const cv = ds.ml.validation.crossValidate(
  (Xtr, ytr) => new ds.ml.KNNClassifier({ k: 5 }).fit(Xtr, ytr),
  (model, Xte, yte) => ds.ml.metrics.accuracy(yte, model.predict(Xte)),
  { data: myData, X: features, y: 'target' },
  { k: 5, shuffle: true }
);

console.log(`Mean accuracy: ${cv.meanScore}`);
```

With `workers` (a count or `'auto'`), `crossValidate`, `tuning.GridSearchCV`,
`tuning.RandomSearchCV` and the `GridSearchCV` estimator return a Promise, and
`MLPRegressor` fits (also inside a `Pipeline`) run in parallel through
`nn.fitMany` (needs `@tangent.to/nn` 0.2), with the same results as without.
Other estimators fit one after another as before.

```javascript
const cv = await ds.ml.validation.crossValidate(
  (Xtr, ytr) => new ds.ml.MLPRegressor({ epochs: 200, seed: 1 }).fit(Xtr, ytr),
  (model, Xte, yte) => -ds.ml.metrics.mse(yte, model.predict(Xte)),
  X, y, { folds, workers: 'auto' },
);
```

## Ordination

### PCA

```javascript
import * as Plot from '@observablehq/plot';

const pca = new ds.mva.PCA({ center: true, scale: true });
pca.fit({ data: myData, columns: features });

// Visualize
const biplot = ds.plot.ordiplot(pca.model);
document.body.appendChild(biplot.show(Plot));
```

### LDA

```javascript
const lda = new ds.mva.LDA();
lda.fit({
  data: myData,
  X: features,
  y: 'group'
});

const biplot = ds.plot.ordiplot(lda.model, {
  colorBy: myData.map(d => d.group)
});
```

## Clustering

### K-Means

```javascript
const kmeans = new ds.ml.KMeans({ k: 3, seed: 42 });
kmeans.fit({
  data: myData,
  columns: features
});

console.log(`Cluster labels: ${kmeans.labels}`);
```

### Hierarchical clustering

```javascript
const hca = new ds.ml.HCA({ linkage: 'ward' });
hca.fit({ data: myData, columns: features });

// Plot dendrogram
const dendrogram = ds.plot.plotHCA(hca.model);
```
