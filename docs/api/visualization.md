---
layout: default
title: Visualization
parent: API Reference
nav_order: 4
has_children: true
permalink: /api/visualization
---
# plot

## Functions

### plotROC()

```ts
function plotROC(
   yTrue, 
   yProb, 
   options?): Object;
```

ROC curve of a binary classifier, with its AUC, as a plot specification;
`.show(Plot)` renders it with Observable Plot.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `number`[] | True binary labels (0 or 1) |
| `yProb` | `number`[] | Predicted probabilities for positive class |
| `options?` | \{ `width?`: `number`; `height?`: `number`; `showDiagonal?`: `boolean`; \} | Defaults 500, 500, true |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |
| `options.showDiagonal?` | `boolean` | - |

#### Returns

`Object`

Plot specification with a `show(Plot)` method

***

### plotPrecisionRecall()

```ts
function plotPrecisionRecall(
   yTrue, 
   yProb, 
   options?): Object;
```

Precision-recall curve of a binary classifier, with its average precision,
as a plot specification; `.show(Plot)` renders it.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `number`[] | True binary labels (0 or 1) |
| `yProb` | `number`[] | Predicted probabilities for positive class |
| `options?` | \{ `width?`: `number`; `height?`: `number`; `showBaseline?`: `boolean`; \} | Defaults 500, 500, true |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |
| `options.showBaseline?` | `boolean` | - |

#### Returns

`Object`

Plot specification with a `show(Plot)` method

***

### plotConfusionMatrix()

```ts
function plotConfusionMatrix(
   yTrue, 
   yPred, 
   options?): Object;
```

Confusion matrix heatmap, as a plot specification; `.show(Plot)` renders it.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `any`[] | True labels |
| `yPred` | `any`[] | Predicted labels |
| `options?` | \{ `width?`: `number`; `height?`: `number`; `normalize?`: `boolean`; `labels?`: `any`[] \| `null`; \} | Defaults 500, 500, false (counts; true: proportions per true class); `labels` renames the sorted classes |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |
| `options.normalize?` | `boolean` | - |
| `options.labels?` | `any`[] \| `null` | - |

#### Returns

`Object`

Plot specification with a `show(Plot)` method

***

### plotCalibration()

```ts
function plotCalibration(
   yTrue, 
   yProb, 
   options?): Object;
```

Calibration curve: mean predicted probability against observed frequency
per bin, as a plot specification; `.show(Plot)` renders it.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `number`[] | True binary labels (0 or 1) |
| `yProb` | `number`[] | Predicted probabilities |
| `options?` | \{ `width?`: `number`; `height?`: `number`; `nBins?`: `number`; \} | Defaults 500, 500, 10 |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |
| `options.nBins?` | `number` | - |

#### Returns

`Object`

Plot specification with a `show(Plot)` method

***

### residualPlot()

```ts
function residualPlot(model, options?): Object;
```

Residuals against predicted values of a fitted `stats.GLM`, R's `plot.lm`
panel 1 for a `glm`: deviance residuals against the linear predictor
(the fitted values for a gaussian identity fit), as a plot specification;
`.show(Plot)` renders it with Observable Plot.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted `stats.GLM` |
| `options?` | `Object` | Merged into the specification: `width` (640), `height` (400), `title`, ... |

#### Returns

`Object`

Plot specification with a `show(Plot)` method; `data.points` holds
  `{ predicted, residual, index }` per row

***

### scaleLocationPlot()

```ts
function scaleLocationPlot(model, options?): Object;
```

Scale-location plot of a fitted `stats.GLM`, R's `plot.lm` panel 3 for a
`glm`: the square root of the absolute standardized deviance residuals
(`rstandard`) against the linear predictor, as a plot specification like
`residualPlot`'s.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted `stats.GLM` |
| `options?` | `Object` | Merged into the specification, as `residualPlot`'s |

#### Returns

`Object`

Plot specification with a `show(Plot)` method; `data.points` holds
  `{ predicted, sqrtAbsStdResid, index }` per row

***

### qqPlot()

```ts
function qqPlot(model, options?): Object;
```

Normal Q-Q plot of a fitted `stats.GLM`, R's `plot.lm` panel 2 for a `glm`:
the standardized deviance residuals (`rstandard`) against the normal
quantiles at R's `ppoints(n)`, as a plot specification like `residualPlot`'s.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted `stats.GLM` |
| `options?` | `Object` | Merged into the specification, as `residualPlot`'s |

#### Returns

`Object`

Plot specification with a `show(Plot)` method; `data.points` holds
  `{ theoretical, sample, index }` per row, in increasing order

***

### residualsLeveragePlot()

```ts
function residualsLeveragePlot(model, options?): Object;
```

Residuals against leverage of a fitted `stats.GLM`, as R's `plot.lm`
panel 5 (`which = 5`), as a plot specification like `residualPlot`'s:
standardized Pearson residuals (R's `rstandard(type = 'pearson')`) against
the hat values of the IRLS weights (R's `hatvalues()`), with the contours
of Cook's distance at 0.5 and 1 (`sqrt(c p (1 - h) / h)` for `p`
coefficients) and the three rows of largest Cook's distance (R's
`cooks.distance()`) labelled with their index. Rows with a hat value of 1
are left out, as R does. The values come from `model.influence()`.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted `stats.GLM` (fixed effects, one response) |
| `options?` | `Object` | Merged into the specification, as `residualPlot`'s |

#### Returns

`Object`

Plot specification with a `show(Plot)` method

***

### diagnosticDashboard()

```ts
function diagnosticDashboard(model, options?): Object[];
```

The four diagnostic plots of a fitted `stats.GLM`: residual, Q-Q,
scale-location and residuals-leverage (R's `plot.lm` panel 5)
descriptions, in that order.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted `stats.GLM` |
| `options?` | \{ `width?`: `number`; `height?`: `number`; \} | - |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |

#### Returns

`Object`[]

Four plot specifications, each with a `show(Plot)` method

***

### effectPlot()

```ts
function effectPlot(
   model, 
   variable, 
   data, 
   options?): Object;
```

Predicted response across one predictor, the others at their means, over
the observed data, as a plot specification like `residualPlot`'s.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted `stats.GLM` (numeric predictors) |
| `variable` | `string` | Predictor name |
| `data` | `Object`[] | Rows the model was fitted on |
| `options?` | `Object` | Merged into the specification, as `residualPlot`'s; `grid` (50) is the number of predictor values predicted |

#### Returns

`Object`

Plot specification with a `show(Plot)` method

***

### partialResidualPlot()

```ts
function partialResidualPlot(
   model, 
   variable, 
   X, 
   options?): Object;
```

Partial residual (component + residual) plot of one predictor of a fitted
`stats.GLM`, as a plot specification like `residualPlot`'s.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted `stats.GLM` |
| `variable` | `string` | Predictor name |
| `X` | `number`[][] | Predictor matrix the model was fitted on, columns in the model's order |
| `options?` | `Object` | Merged into the specification, as `residualPlot`'s |

#### Returns

`Object`

Plot specification with a `show(Plot)` method

***

### ordiplot()

```ts
function ordiplot(result, options?): Object;
```

Biplot of a fitted PCA, LDA or RDA (the estimator or its `.model`): scores as
points, loadings (and RDA predictors) as arrows. Returns a plot
specification; `.show(Plot)` renders it with Observable Plot.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `result` | `Object` | Fitted `mva.PCA`, `mva.LDA` or `mva.RDA`, or its `.model` |
| `options?` | \{ `type?`: `"pcoa"` \| `"nmds"` \| `"pca"` \| `"ca"` \| `"lda"` \| `"rda"` \| `null`; `colorBy?`: `string` \| `Object` \| `any`[] \| `Iterable`\<`any`, `any`, `any`\> \| `null`; `labels?`: `string` \| `Object` \| `any`[] \| `Iterable`\<`any`, `any`, `any`\> \| `null`; `showLoadings?`: `boolean`; `showCentroids?`: `boolean`; `showConvexHulls?`: `boolean`; `axis1?`: `number`; `axis2?`: `number`; `width?`: `number`; `height?`: `number`; `loadingScale?`: `number`; `loadingFactor?`: `number`; `predictorFactor?`: `number` \| `null`; `minLoadingContribution?`: `number`; `minPredictorContribution?`: `number` \| `null`; `labelNudge?`: `number`; `labelRepel?`: `boolean`; `color?`: `Object` \| `null`; `pointColor?`: `string`; `symbolBy?`: `boolean`; `loadingColor?`: `string` \| `null`; `loadingTextColor?`: `string` \| `null`; `predictorColor?`: `string` \| `null`; `predictorTextColor?`: `string` \| `null`; `pointRadius?`: `number`; \} | - |
| `options.type?` | `"pcoa"` \| `"nmds"` \| `"pca"` \| `"ca"` \| `"lda"` \| `"rda"` \| `null` | Detected from the result when null |
| `options.colorBy?` | `string` \| `Object` \| `any`[] \| `Iterable`\<`any`, `any`, `any`\> \| `null` | Group per point: an array, an iterable (an Arquero column), `{ data, column }`, or a column name of the table the model was fitted on |
| `options.labels?` | `string` \| `Object` \| `any`[] \| `Iterable`\<`any`, `any`, `any`\> \| `null` | Point labels, in the same forms as `colorBy` |
| `options.showLoadings?` | `boolean` | Draw loading arrows (PCA, RDA) |
| `options.showCentroids?` | `boolean` | Draw class centroids (LDA) |
| `options.showConvexHulls?` | `boolean` | Draw a hull around each group |
| `options.axis1?` | `number` | Horizontal axis |
| `options.axis2?` | `number` | Vertical axis |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |
| `options.loadingScale?` | `number` | Constant on the arrows; only matters with an explicit `loadingFactor` |
| `options.loadingFactor?` | `number` | Arrow multiplier; 0 fits the longest arrow to 90% of the score cloud |
| `options.predictorFactor?` | `number` \| `null` | RDA predictor arrows; null follows `loadingFactor` |
| `options.minLoadingContribution?` | `number` | Hide arrows whose share of the summed squared length on the two axes is below this fraction (e.g. 0.02); the others keep their length |
| `options.minPredictorContribution?` | `number` \| `null` | The same for RDA predictor arrows; null follows `minLoadingContribution` |
| `options.labelNudge?` | `number` | Distance of arrow labels past the tips |
| `options.labelRepel?` | `boolean` | Move arrow labels apart so they do not overlap |
| `options.color?` | `Object` \| `null` | Merged into Plot's `color` scale, e.g. `{ scheme: 'Observable10' }` |
| `options.pointColor?` | `string` | Point fill without `colorBy` |
| `options.symbolBy?` | `boolean` | Also encode groups by symbol |
| `options.loadingColor?` | `string` \| `null` | Arrow stroke; 'red' ('blue' for RDA responses) |
| `options.loadingTextColor?` | `string` \| `null` | Arrow label fill; 'darkred' ('darkblue' for RDA) |
| `options.predictorColor?` | `string` \| `null` | RDA predictor arrow stroke; 'red' |
| `options.predictorTextColor?` | `string` \| `null` | RDA predictor label fill; follows `predictorColor`, else 'darkred' |
| `options.pointRadius?` | `number` | - |

#### Returns

`Object`

Plot specification (`{ type, data, axes, marks, ... }`) with a `show(Plot, overrides?)` method

#### Example

```ts
plot.ordiplot(pca, { colorBy: 'species' }).show(Plot); // species: a column of the fitted table
```

***

### plotHCA()

```ts
function plotHCA(result): Object;
```

Dendrogram specification of a hierarchical clustering; render it with
`.show(createD3DendrogramRenderer(d3))`.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `result` | `Object` | `ml.HCA`'s `.model`, or `ml.hca.fit()`'s result |

#### Returns

`Object`

`{ type: 'dendrogram', data: { nodes, merges }, config }` with a `show(renderer)` method

***

### dendrogramLayout()

```ts
function dendrogramLayout(dendrogramData, options?): object;
```

x/y coordinates of a `plotHCA` dendrogram's nodes and links, for drawing it yourself.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `dendrogramData` | `Object` | Result from plotHCA |
| `options?` | \{ `width?`: `number`; `height?`: `number`; \} | Defaults 640 × 400 |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |

#### Returns

`object`

##### nodes

```ts
nodes: Object[];
```

##### links

```ts
links: Object[];
```

***

### plotCondensedTree()

```ts
function plotCondensedTree(model, options?): Object;
```

Condensed cluster tree as an Observable Plot specification: a box per
cluster spanning the lambda (1 / distance) range over which it exists, as
wide as its size at birth, with the selected clusters highlighted.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted HDBSCAN model (or result of `ml.hdbscan.fit`). |
| `options?` | \{ `width?`: `number`; `height?`: `number`; `showStability?`: `boolean`; \} | Visualization options. |
| `options.width?` | `number` | Plot width. |
| `options.height?` | `number` | Plot height. |
| `options.showStability?` | `boolean` | Label the selected clusters with their stability. |

#### Returns

`Object`

Plot specification; `.show(Plot)` renders it.

***

### plotHDBSCANDendrogram()

```ts
function plotHDBSCANDendrogram(model, options?): Object;
```

Single-linkage tree of the mutual reachability distances, as a dendrogram
specification for the dendrogram renderers (same shape as `plotHCA`).

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted HDBSCAN model (or result of `ml.hdbscan.fit`). |
| `options?` | \{ `width?`: `number`; `height?`: `number`; `orientation?`: `string`; \} | Visualization options. |
| `options.width?` | `number` | Plot width. |
| `options.height?` | `number` | Plot height. |
| `options.orientation?` | `string` | 'vertical' or 'horizontal'. |

#### Returns

`Object`

Dendrogram specification; `.show(renderer)` renders it.

***

### plotClusterMembership()

```ts
function plotClusterMembership(
   model, 
   data?, 
   options?): Object;
```

Cluster membership: a scatter of the first two coordinates coloured by
cluster, opacity the membership probability; without data, a bar per point.

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `model` | `Object` | `undefined` | Fitted HDBSCAN model (or result of `ml.hdbscan.fit`). |
| `data?` | `number`[][] \| `Object`[] | `null` | Data the model was fitted on (rows or records). |
| `options?` | \{ `width?`: `number`; `height?`: `number`; `showNoise?`: `boolean`; `columns?`: `string`[]; \} | `{}` | Visualization options. |
| `options.width?` | `number` | `720` | Plot width. |
| `options.height?` | `number` | `480` | Plot height. |
| `options.showNoise?` | `boolean` | `true` | Show noise points. |
| `options.columns?` | `string`[] | `...` | Record fields to plot. |

#### Returns

`Object`

Plot specification; `.show(Plot)` renders it.

***

### plotClusterStability()

```ts
function plotClusterStability(model, options?): Object;
```

Stability of each selected cluster, as bars.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted HDBSCAN model (or result of `ml.hdbscan.fit`). |
| `options?` | \{ `width?`: `number`; `height?`: `number`; \} | Visualization options. |
| `options.width?` | `number` | Plot width. |
| `options.height?` | `number` | Plot height. |

#### Returns

`Object`

Plot specification; `.show(Plot)` renders it.

***

### plotHDBSCANDashboard()

```ts
function plotHDBSCANDashboard(
   model, 
   data?, 
   options?): Object;
```

Membership, condensed tree and stability plots of one model together.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted HDBSCAN model. |
| `data?` | `number`[][] \| `Object`[] | Data the model was fitted on. |
| `options?` | `Object` | Options passed to each plot. |

#### Returns

`Object`

`{ type: 'hdbscanDashboard', plots: { membership, condensedTree, stability } }`.

***

### plotHDBSCAN()

```ts
function plotHDBSCAN(model, options?): Object;
```

HDBSCAN's default plot: the condensed tree (see `plotCondensedTree`).

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted HDBSCAN model. |
| `options?` | `Object` | Options for `plotCondensedTree`. |

#### Returns

`Object`

Plot specification; `.show(Plot)` renders it.

***

### plotScree()

```ts
function plotScree(result, options?): Object;
```

Scree plot: percent of variance explained per component, as a plot
specification; `.show(Plot)` renders it with Observable Plot.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `result` | \{ `varianceExplained`: `number`[]; \} | A fitted model's `.model`, e.g. `pca.model` |
| `result.varianceExplained` | `number`[] | - |
| `options?` | \{ `width?`: `number`; `height?`: `number`; `cumulative?`: `boolean`; \} | - |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |
| `options.cumulative?` | `boolean` | Also draw the cumulative percentage |

#### Returns

`Object`

Plot specification with a `show(Plot)` method

***

### plotSilhouette()

```ts
function plotSilhouette(options?, layout?): Object;
```

Silhouette plot: a bar per sample and the average per cluster, as a plot
specification; `.show(Plot)` renders it with Observable Plot.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `samples?`: `any`[]; `data?`: `any`[]; `labels?`: `any`[]; `sorted?`: `boolean`; `clusters?`: `any`[]; \} | `{ data, labels }`, or precomputed `{ samples }` |
| `options.samples?` | `any`[] | Output from ml.silhouette.silhouetteSamples() |
| `options.data?` | `any`[] | Data matrix used to compute silhouette scores |
| `options.labels?` | `any`[] | Cluster labels for each observation |
| `options.sorted?` | `boolean` | With `data`: sort samples by silhouette, descending |
| `options.clusters?` | `any`[] | Precomputed `ml.silhouette.silhouetteByCluster()` |
| `layout?` | \{ `width?`: `number`; `height?`: `number`; `minSilhouette?`: `number`; `maxSilhouette?`: `number`; `clusterInsetWidth?`: `number`; `clusterInsetHeight?`: `number`; `showAverageLines?`: `boolean`; \} | - |
| `layout.width?` | `number` | - |
| `layout.height?` | `number` | - |
| `layout.minSilhouette?` | `number` | Axis minimum |
| `layout.maxSilhouette?` | `number` | Axis maximum |
| `layout.clusterInsetWidth?` | `number` | - |
| `layout.clusterInsetHeight?` | `number` | - |
| `layout.showAverageLines?` | `boolean` | - |

#### Returns

`Object`

Plot specification with a `show(Plot)` method

***

### createD3DendrogramRenderer()

```ts
function createD3DendrogramRenderer(d3, options?): Function;
```

Build a dendrogram renderer that relies on user-supplied D3 modules for scaling.
The returned function is compatible with the `.show(renderer)` helper emitted by plotHCA.

Usage:
  import { plot } from '@tangent.to/ds';
  const { plotHCA, createD3DendrogramRenderer } = plot;
  const spec = plotHCA(model);
  const svg = spec.show(createD3DendrogramRenderer(d3));

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `d3` | `Object` | D3 namespace (only `scaleLinear` is used if available) |
| `options` | `Object` | Renderer options |

#### Returns

`Function`

Renderer function accepted by config.show()

***

### resolveGroupValues()

```ts
function resolveGroupValues(
   spec, 
   result?, 
   name?): any[] | null;
```

Normalize a colorBy (or labels) specification into a plain array of
per-observation values.

Accepted forms:
- an array (used as-is)
- any iterable, e.g. an Arquero column or a typed array (converted)
- a { data, column } descriptor (column extracted from table-like data)
- a column-name string, resolved against the source rows the model kept
  from a declarative fit (e.g. pca.fit({ data, columns }) stores the
  naOmit-filtered rows so values stay aligned with the scores)

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `spec` | `any` | `undefined` | colorBy specification |
| `result` | `Object` \| `null` | `null` | Fitted model (for string column lookup) |
| `name` | `string` | `'colorBy'` | Option name used in error messages |

#### Returns

`any`[] \| `null`

Array of values, or null when spec is null

***

### plotFeatureImportance()

```ts
function plotFeatureImportance(importances, options?): Object;
```

Bar plot of feature importances, as a plot specification; `.show(Plot)` renders it.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `importances` | `Object`[] | `ml.interpret.featureImportance()` or `coefficientImportance()`, sorted |
| `options?` | \{ `width?`: `number`; `height?`: `number`; `topN?`: `number`; \} | Defaults 640, 400, 10 |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |
| `options.topN?` | `number` | - |

#### Returns

`Object`

Plot specification with a `show(Plot)` method

***

### plotPartialDependence()

```ts
function plotPartialDependence(pdResult, options?): Object;
```

Partial dependence curve, as a plot specification; `.show(Plot)` renders it.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `pdResult` | `Object` | `ml.interpret.partialDependence()`'s result |
| `options?` | \{ `width?`: `number`; `height?`: `number`; `featureName?`: `string` \| `null`; \} | Defaults 640, 400, the feature |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |
| `options.featureName?` | `string` \| `null` | - |

#### Returns

`Object`

Plot specification with a `show(Plot)` method

***

### plotCorrelationMatrix()

```ts
function plotCorrelationMatrix(corrResult, options?): Object;
```

Correlation matrix heatmap, as a plot specification; `.show(Plot)` renders it.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `corrResult` | `Object` | `ml.interpret.correlationMatrix()`'s result |
| `options?` | \{ `width?`: `number`; `height?`: `number`; \} | Defaults 640, 600 |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |

#### Returns

`Object`

Plot specification with a `show(Plot)` method

***

### plotResiduals()

```ts
function plotResiduals(residualData, options?): Object;
```

Residuals against fitted values, as a plot specification; `.show(Plot)` renders it.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `residualData` | `Object` | `ml.interpret.residualPlotData()`'s result |
| `options?` | \{ `width?`: `number`; `height?`: `number`; `standardized?`: `boolean`; \} | Defaults 640, 400, false |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |
| `options.standardized?` | `boolean` | - |

#### Returns

`Object`

Plot specification with a `show(Plot)` method

***

### plotQQ()

```ts
function plotQQ(residualData, options?): Object;
```

Normal Q-Q plot of standardized residuals, as a plot specification; `.show(Plot)` renders it.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `residualData` | `Object` | `ml.interpret.residualPlotData()`'s result |
| `options?` | \{ `width?`: `number`; `height?`: `number`; \} | Defaults 400, 400 |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |

#### Returns

`Object`

Plot specification with a `show(Plot)` method

***

### plotLearningCurve()

```ts
function plotLearningCurve(lcResult, options?): Object;
```

Learning curve: train and test scores against training size, as a plot
specification; `.show(Plot)` renders it.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `lcResult` | `Object` | `ml.interpret.learningCurve()`'s result |
| `options?` | \{ `width?`: `number`; `height?`: `number`; \} | Defaults 640, 400 |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |

#### Returns

`Object`

Plot specification with a `show(Plot)` method
