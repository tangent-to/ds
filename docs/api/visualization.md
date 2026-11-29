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

Generate ROC curve plot configuration

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `number`[] | True binary labels (0 or 1) |
| `yProb` | `number`[] | Predicted probabilities for positive class |
| `options` | `Object` | {width, height, showDiagonal} |

#### Returns

`Object`

Plot configuration with ROC curve data and AUC

***

### plotPrecisionRecall()

```ts
function plotPrecisionRecall(
   yTrue, 
   yProb, 
   options?): Object;
```

Generate precision-recall curve plot configuration

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `number`[] | True binary labels (0 or 1) |
| `yProb` | `number`[] | Predicted probabilities for positive class |
| `options` | `Object` | {width, height, showBaseline} |

#### Returns

`Object`

Plot configuration with precision-recall curve and average precision

***

### plotConfusionMatrix()

```ts
function plotConfusionMatrix(
   yTrue, 
   yPred, 
   options?): Object;
```

Generate confusion matrix plot configuration

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `any`[] | True labels |
| `yPred` | `any`[] | Predicted labels |
| `options` | `Object` | {width, height, normalize, labels} |

#### Returns

`Object`

Plot configuration with confusion matrix

***

### plotCalibration()

```ts
function plotCalibration(
   yTrue, 
   yProb, 
   options?): Object;
```

Generate calibration curve plot configuration
Shows how well predicted probabilities match actual frequencies

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `number`[] | True binary labels (0 or 1) |
| `yProb` | `number`[] | Predicted probabilities |
| `options` | `Object` | {width, height, nBins} |

#### Returns

`Object`

Plot configuration with calibration curve

***

### residualPlot()

```ts
function residualPlot(model, options?): Object;
```

Generate residual vs fitted plot

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted GLM model |
| `options` | `Object` | Plot options |

#### Returns

`Object`

Observable Plot specification

***

### scaleLocationPlot()

```ts
function scaleLocationPlot(model, options?): Object;
```

Generate scale-location plot (sqrt of standardized residuals vs fitted)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted GLM model |
| `options` | `Object` | Plot options |

#### Returns

`Object`

Observable Plot specification

***

### qqPlot()

```ts
function qqPlot(model, options?): Object;
```

Generate Q-Q plot for normality check

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted GLM model |
| `options` | `Object` | Plot options |

#### Returns

`Object`

Observable Plot specification

***

### residualsLeveragePlot()

```ts
function residualsLeveragePlot(model, options?): Object;
```

Generate residuals vs leverage plot (Cook's distance)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted GLM model |
| `options` | `Object` | Plot options |

#### Returns

`Object`

Observable Plot specification

***

### diagnosticDashboard()

```ts
function diagnosticDashboard(model, options?): Object[];
```

Generate all diagnostic plots in a dashboard

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted GLM model |
| `options` | `Object` | Options for individual plots |

#### Returns

`Object`[]

Array of Plot specifications

***

### effectPlot()

```ts
function effectPlot(
   model, 
   variable, 
   data, 
   options?): Object;
```

Generate effect plot for a specific predictor

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted GLM model |
| `variable` | `string` | Variable name |
| `data` | `Object` | Original data |
| `options` | `Object` | Plot options |

#### Returns

`Object`

Observable Plot specification

***

### partialResidualPlot()

```ts
function partialResidualPlot(
   model, 
   variable, 
   X, 
   options?): Object;
```

Generate partial residual plot (component + residual plot)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted GLM model |
| `variable` | `string` | Variable name |
| `X` | `any`[] | Original predictor matrix |
| `options` | `Object` | Plot options |

#### Returns

`Object`

Observable Plot specification

***

### ordiplot()

```ts
function ordiplot(result, options?): Object;
```

Generate unified ordination plot configuration
Works with PCA, LDA, and RDA results

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `result` | `Object` | Ordination result (from PCA, LDA, or RDA) |
| `options` | \{ `type`: `string`; `colorBy`: `string` \| `Object` \| `any`[] \| `Iterable`\<`any`, `any`, `any`\> \| `null`; `labels`: `string` \| `Object` \| `any`[] \| `Iterable`\<`any`, `any`, `any`\> \| `null`; `showLoadings`: `boolean`; `showCentroids`: `boolean`; `showConvexHulls`: `boolean`; `axis1`: `number`; `axis2`: `number`; `width`: `number`; `height`: `number`; `loadingScale`: `number`; `loadingFactor`: `number`; `predictorFactor`: `number` \| `null`; `minLoadingContribution`: `number`; `minPredictorContribution`: `number` \| `null`; `labelNudge`: `number`; `labelRepel`: `boolean`; `color`: `Object` \| `null`; `pointColor`: `string`; `symbolBy`: `boolean`; `loadingColor`: `string` \| `null`; `loadingTextColor`: `string` \| `null`; `predictorColor`: `string` \| `null`; `predictorTextColor`: `string` \| `null`; `pointRadius`: `number`; \} | Configuration options |
| `options.type` | `string` | Type of ordination ('pca', 'lda', 'rda') - auto-detected if not specified |
| `options.colorBy` | `string` \| `Object` \| `any`[] \| `Iterable`\<`any`, `any`, `any`\> \| `null` | Group values for points: an array, any iterable (e.g. an Arquero column), a { data, column } descriptor, or the name of a column in the data the model was fit on (requires a declarative fit({ data, ... })) |
| `options.labels` | `string` \| `Object` \| `any`[] \| `Iterable`\<`any`, `any`, `any`\> \| `null` | Labels for points (same accepted forms as colorBy) |
| `options.showLoadings` | `boolean` | Show loading vectors (PCA/RDA only) |
| `options.showCentroids` | `boolean` | Show class centroids (LDA only) |
| `options.showConvexHulls` | `boolean` | Show convex hulls around groups (optional) |
| `options.axis1` | `number` | First axis to plot (default: 1) |
| `options.axis2` | `number` | Second axis to plot (default: 2) |
| `options.width` | `number` | Plot width (default: 640) |
| `options.height` | `number` | Plot height (default: 400) |
| `options.loadingScale` | `number` | Constant applied to loading vectors before `loadingFactor` (default: 3). Under the default auto-scaling it has no effect: the auto-fit normalizes by the longest vector, which cancels any constant prefactor. It only bites when `loadingFactor` is set explicitly. |
| `options.loadingFactor` | `number` | Multiplier applied to loading vectors. Default 0 = AUTO: fit the longest vector to 90% of the score cloud's radius, so arrows and points are readable against each other. Set a number to override — 1 draws the loadings at their raw length, which for PCA is usually far larger than the scores (site scores are normalized to unit column norm, hence of order 1/sqrt(n), while loadings stay of order 1) and leaves the points crushed into a dot at the origin. |
| `options.predictorFactor` | `number` \| `null` | Multiplier for predictor arrows (RDA only, default: inherits loadingFactor, so auto as well; set a number to override) |
| `options.minLoadingContribution` | `number` | Hide loading vectors whose contribution to the two displayed axes is below this fraction (0-1) of the total, i.e. squared vector length / summed squared length. Default 0 shows every vector at its true relative length. Use e.g. 0.02 to drop near-zero vectors that only clutter the plot, keeping magnitudes honest (vectors are NOT rescaled - negligible ones are removed, not inflated). On an RDA this governs the response arrows, and [minPredictorContribution](#ordiplot-2) the predictor ones. |
| `options.minPredictorContribution` | `number` \| `null` | Same filter for RDA predictor arrows (default: null, inherits minLoadingContribution). Each group is measured against its own summed length, and an RDA typically has a handful of responses against many predictors, so one threshold rarely suits both: a response competing with three others clears 2% easily, while the same arrow among twenty predictors may not. Set this to declutter the predictors while keeping every response visible - a response dropping out is usually a finding (these axes carry none of it), not clutter. |
| `options.labelNudge` | `number` | Multiplier on the radial distance a loading/ predictor label sits past its arrow tip (default 1). Larger pushes labels further out from the tips before de-collision. |
| `options.labelRepel` | `boolean` | Run ggrepel-style overlap removal on the arrow labels (default true). Set false to place each label at its tip with no de-collision. |
| `options.color` | `Object` \| `null` | Point color scale for grouped points, merged into the Plot `color` scale: `{ range, scheme, domain, legend, label }`. E.g. `{ range: ["#111","#888"] }` for greyscale, or `{ scheme: "Observable10" }`. |
| `options.pointColor` | `string` | Fill for points when there is no `colorBy` (default: 'steelblue'). |
| `options.symbolBy` | `boolean` | Also encode groups by symbol (shape), not colour alone - recommended for greyscale / colour-vision-deficiency safety. |
| `options.loadingColor` | `string` \| `null` | Stroke for loading arrows (default: 'red', or 'blue' for an RDA response triplot). |
| `options.loadingTextColor` | `string` \| `null` | Fill for loading labels (default: 'darkred', or 'darkblue' for RDA). |
| `options.predictorColor` | `string` \| `null` | Stroke for RDA predictor arrows (default: 'red'). Set e.g. '#111' for a greyscale triplot. |
| `options.predictorTextColor` | `string` \| `null` | Fill for RDA predictor labels (default: inherits predictorColor, else 'darkred'). |
| `options.pointRadius` | `number` | Point radius (default: 4). |

#### Returns

`Object`

Plot configuration

***

### plotHCA()

```ts
function plotHCA(result): Object;
```

Generate dendrogram data structure

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `result` | `Object` | HCA result from ml.hca.fit() |

#### Returns

`Object`

Dendrogram tree structure

***

### dendrogramLayout()

```ts
function dendrogramLayout(dendrogramData, options?): Object;
```

Convert dendrogram to layout coordinates

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `dendrogramData` | `Object` | Result from plotHCA |
| `options` | `Object` | {width, height, orientation} |

#### Returns

`Object`

Layout with coordinates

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

Generate scree plot configuration for PCA/ordination results
Shows variance explained by each component

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `result` | `Object` | PCA/LDA/RDA result with varianceExplained |
| `options` | `Object` | {width, height, cumulative} |

#### Returns

`Object`

Plot configuration

***

### plotSilhouette()

```ts
function plotSilhouette(options?, __namedParameters?): Object;
```

Generate silhouette plot configuration displaying per-sample scores.
Accepts either precomputed samples or raw data/labels for convenience.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `samples?`: `any`[]; `data?`: `any`[]; `labels?`: `any`[]; `sorted?`: `boolean`; `minSilhouette?`: `number`; `maxSilhouette?`: `number`; `clusterOptions?`: `Object`; \} | - |
| `options.samples?` | `any`[] | Output from ml.silhouette.silhouetteSamples() |
| `options.data?` | `any`[] | Data matrix used to compute silhouette scores |
| `options.labels?` | `any`[] | Cluster labels for each observation |
| `options.sorted?` | `boolean` | Whether to sort samples by silhouette desc |
| `options.minSilhouette?` | `number` | Minimum silhouette value displayed |
| `options.maxSilhouette?` | `number` | Maximum silhouette value displayed |
| `options.clusterOptions?` | `Object` | Options for cluster summary inset |
| `__namedParameters` | \{ `width?`: `number`; `height?`: `number`; `minSilhouette?`: `number`; `maxSilhouette?`: `number`; `clusterInsetWidth?`: `number`; `clusterInsetHeight?`: `number`; `showAverageLines?`: `boolean`; \} | - |
| `__namedParameters.width?` | `number` | - |
| `__namedParameters.height?` | `number` | - |
| `__namedParameters.minSilhouette?` | `number` | - |
| `__namedParameters.maxSilhouette?` | `number` | - |
| `__namedParameters.clusterInsetWidth?` | `number` | - |
| `__namedParameters.clusterInsetHeight?` | `number` | - |
| `__namedParameters.showAverageLines?` | `boolean` | - |

#### Returns

`Object`

Observable Plot-compatible configuration with `.show()`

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

Generate feature importance bar plot configuration

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `importances` | `Object`[] | Feature importance array |
| `options` | `Object` | {width, height, topN} |

#### Returns

`Object`

Plot configuration

***

### plotPartialDependence()

```ts
function plotPartialDependence(pdResult, options?): Object;
```

Generate partial dependence plot configuration

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `pdResult` | `Object` | Result from partialDependence() |
| `options` | `Object` | {width, height, featureName} |

#### Returns

`Object`

Plot configuration

***

### plotCorrelationMatrix()

```ts
function plotCorrelationMatrix(corrResult, options?): Object;
```

Generate correlation matrix heatmap configuration

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `corrResult` | `Object` | Result from correlationMatrix() |
| `options` | `Object` | {width, height} |

#### Returns

`Object`

Plot configuration

***

### plotResiduals()

```ts
function plotResiduals(residualData, options?): Object;
```

Generate residual plot configuration

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `residualData` | `Object` | Result from residualPlotData() |
| `options` | `Object` | {width, height, standardized} |

#### Returns

`Object`

Plot configuration

***

### plotQQ()

```ts
function plotQQ(residualData, options?): Object;
```

Generate Q-Q plot configuration for normality check

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `residualData` | `Object` | Result from residualPlotData() |
| `options` | `Object` | {width, height} |

#### Returns

`Object`

Plot configuration

***

### plotLearningCurve()

```ts
function plotLearningCurve(lcResult, options?): Object;
```

Generate learning curve plot configuration

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `lcResult` | `Object` | Result from learningCurve() |
| `options` | `Object` | {width, height} |

#### Returns

`Object`

Plot configuration
