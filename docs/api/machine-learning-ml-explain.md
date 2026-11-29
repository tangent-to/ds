---
layout: default
title: ml/explain
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/ml-explain
---
# ml/explain

SHAP (SHapley Additive exPlanations) for @tangent.to/ds

Model explanations based on Shapley values from cooperative game theory.
Every explainer is *additive*: for an instance x,

  f(x) = baseValue + Σ_j φ_j(x)

where `baseValue` is the model's expected output over a background/reference
distribution and `φ_j` is the contribution of feature j.

Three explainers are provided:

 - `KernelExplainer`  model-agnostic KernelSHAP (Lundberg & Lee, 2017).
                      Works with any model exposing a numeric `predict`,
                      e.g. a `GaussianProcessRegressor`, `MLPRegressor`, GLM…
 - `TreeExplainer`    exact, fast path-dependent TreeSHAP (Lundberg et al.,
                      2018) for `DecisionTreeRegressor` / `RandomForestRegressor`
                      (and bare `DecisionTreeBase`). Uses node coverage.
 - `PermutationExplainer`  model-agnostic Shapley estimation by sampling
                      feature permutations (Štrumbelj & Kononenko, 2014).

Plus tidy-data helpers `summaryData` / `importanceData` that turn SHAP values
into row arrays ready for Observable Plot (beeswarm / bar).

## Classes

### KernelExplainer

Model-agnostic SHAP via the KernelSHAP weighted-linear-regression estimator.

The "absent" features in a coalition are marginalised by substituting values
from a background dataset and averaging the model output (the interventional
expectation). Keep the background small (a sample or summary, ~20–100 rows)
for performance: cost ≈ nCoalitions × nBackground model evaluations.

#### Example

```ts
const ex = new KernelExplainer({ model: gp, background: Xref });
const { values, baseValue } = ex.shapValues(Xtest);
// values[i][j] is feature j's contribution for instance i
```

#### Constructors

##### Constructor

```ts
new KernelExplainer(opts?): KernelExplainer;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts` | \{ `model?`: `Object`; `predict?`: `Function`; `background`: `number`[][]; `featureNames?`: `string`[]; \} | - |
| `opts.model?` | `Object` | Fitted model with a numeric `predict(rows)`. |
| `opts.predict?` | `Function` | Alternatively, a predict function. |
| `opts.background` | `number`[][] | Reference rows used to marginalise absent features. Its mean prediction is the explanation `baseValue`. |
| `opts.featureNames?` | `string`[] | Optional feature labels. |

#### Methods

##### shapValues()

```ts
shapValues(X, opts?): object;
```

Compute SHAP values.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[] \| `number`[][] | Instance(s) to explain. |
| `opts?` | \{ `nSamples?`: `number` \| `"auto"`; `maxExact?`: `number`; `seed?`: `number`; \} | - |
| `opts.nSamples?` | `number` \| `"auto"` | Coalitions to evaluate when the feature count is large enough to require sampling. "auto" picks `2*M + 2048`. When `2^M` is below `maxExact`, all coalitions are used. |
| `opts.maxExact?` | `number` | Exhaustively enumerate coalitions when `nFeatures <= maxExact`. |
| `opts.seed?` | `number` | PRNG seed for the sampling path. |

###### Returns

`object`

###### values

```ts
values: number[][];
```

###### baseValue

```ts
baseValue: number;
```

###### expectedValue

```ts
expectedValue: number;
```

###### featureNames

```ts
featureNames: string[];
```

***

### TreeExplainer

Exact SHAP for tree models using the path-dependent algorithm of
Lundberg et al. (2018). Runs in O(T·L·D²) and uses each node's training
coverage (`nSamples`) as the conditional distribution.

Supports regression trees: `DecisionTreeRegressor`, `RandomForestRegressor`,
a bare `DecisionTreeBase`, or any object exposing a compatible root node.

#### Example

```ts
const ex = new TreeExplainer({ model: forest });
const { values, baseValue } = ex.shapValues(Xtest);
```

#### Constructors

##### Constructor

```ts
new TreeExplainer(opts?): TreeExplainer;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts` | \{ `model`: `Object`; `featureNames?`: `string`[]; \} | - |
| `opts.model` | `Object` | Fitted tree or forest regressor. |
| `opts.featureNames?` | `string`[] | - |

#### Methods

##### shapValues()

```ts
shapValues(X): object;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[] \| `number`[][] | - |

###### Returns

`object`

###### values

```ts
values: number[][];
```

###### baseValue

```ts
baseValue: number;
```

###### expectedValue

```ts
expectedValue: number;
```

###### featureNames

```ts
featureNames: string[];
```

***

### PermutationExplainer

Model-agnostic SHAP by sampling random feature orderings and accumulating
each feature's marginal contribution as it is "turned on" (its value swapped
from a background row to the instance's value). Uses antithetic pairs
(a permutation and its reverse) to reduce variance. Cheaper than KernelSHAP
for many features; converges to exact Shapley values as nPermutations grows.

#### Example

```ts
const ex = new PermutationExplainer({ model: gp, background: Xref });
const { values, baseValue } = ex.shapValues(Xtest, { nPermutations: 64 });
```

#### Constructors

##### Constructor

```ts
new PermutationExplainer(opts?): PermutationExplainer;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `opts` | `Object` | `{ model | predict, background, featureNames }` |

#### Methods

##### shapValues()

```ts
shapValues(X, opts?): object;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[] \| `number`[][] | - |
| `opts?` | \{ `nPermutations?`: `number`; `seed?`: `number`; \} | - |
| `opts.nPermutations?` | `number` | Antithetic permutation pairs. |
| `opts.seed?` | `number` | - |

###### Returns

`object`

###### values

```ts
values: number[][];
```

###### baseValue

```ts
baseValue: number;
```

###### expectedValue

```ts
expectedValue: number;
```

###### featureNames

```ts
featureNames: string[];
```

## Functions

### kernelShap()

```ts
function kernelShap(
   spec, 
   X, 
   opts): object;
```

Convenience: KernelSHAP in one call. See [KernelExplainer](#kernelexplainer).

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `spec` | \{ `model`: `Object`; `predict`: `Function`; `background`: `number`[][]; `featureNames`: `string`[]; \} | Explainer specification |
| `spec.model` | `Object` | Model object to explain (used when no predict function is supplied) |
| `spec.predict` | `Function` | Prediction function mapping instances to outputs |
| `spec.background` | `number`[][] | Background/reference dataset (n × p) |
| `spec.featureNames` | `string`[] | Feature names for each column |
| `X` | `number`[][] | Instances to explain (n × p) |
| `opts` | `Object` | Options forwarded to KernelExplainer.shapValues |

#### Returns

`object`

SHAP values per instance and feature

##### values

```ts
values: number[][];
```

##### featureNames?

```ts
optional featureNames?: string[];
```

***

### treeShap()

```ts
function treeShap(spec, X): object;
```

Convenience: TreeSHAP in one call. See [TreeExplainer](#treeexplainer).

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `spec` | \{ `model`: `Object`; `featureNames`: `string`[]; \} | Explainer specification |
| `spec.model` | `Object` | Tree model to explain |
| `spec.featureNames` | `string`[] | Feature names for each column |
| `X` | `number`[][] | Instances to explain (n × p) |

#### Returns

`object`

SHAP values per instance and feature

##### values

```ts
values: number[][];
```

##### featureNames?

```ts
optional featureNames?: string[];
```

***

### importanceData()

```ts
function importanceData(res): object[];
```

Global feature importance = mean(|SHAP|) per feature, sorted descending.
Plug into `Plot.barX(importanceData(res), { x: "importance", y: "feature" })`.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `res` | \{ `values`: `number`[][]; `featureNames?`: `string`[]; \} | shapValues() output. |
| `res.values` | `number`[][] | - |
| `res.featureNames?` | `string`[] | - |

#### Returns

`object`[]

***

### summaryData()

```ts
function summaryData(res, X): object[];
```

Tidy long-form rows for a beeswarm / summary plot: one row per
(instance, feature) carrying the SHAP value and the original feature value.
Plug into `Plot.dot(summaryData(res, X), { x: "shap", y: "feature", fill: "featureValue" })`.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `res` | \{ `values`: `number`[][]; `featureNames?`: `string`[]; \} | shapValues() output. |
| `res.values` | `number`[][] | - |
| `res.featureNames?` | `string`[] | - |
| `X` | `number`[][] | The explained instances (same order as res.values). |

#### Returns

`object`[]
