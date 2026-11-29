---
layout: default
title: rda
parent: Multivariate Analysis
grand_parent: API Reference
permalink: /api/multivariate/rda
---
# rda

## Functions

### fit()

```ts
function fit(
   Y, 
   X, 
   options?): Object;
```

Fit RDA model.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `Y` | `number`[][] | Response matrix (n x q) |
| `X` | `number`[][] | Explanatory matrix (n x p) |
| `options` | \{ `scale?`: `boolean`; `constrained?`: `boolean`; \} | - |
| `options.scale?` | `boolean` | Standardise response variables before regression. |
| `options.constrained?` | `boolean` | When true, perform PCA on fitted values (constrained ordination); when false, perform PCA on residuals (unconstrained ordination). |

#### Returns

`Object`

RDA model

***

### permutationTest()

```ts
function permutationTest(model, options?): Object;
```

Permutation test of the global RDA (equivalent to vegan's
`anova.cca(model)`): tests H0 that the constraints explain no more response
variance than expected by chance, by permuting the response rows.

pseudo-F is `(constrained inertia / dfModel) / (residual inertia /
dfResidual)`, `dfModel` the rank of the constraints, as vegan; the p-value
is `(1 + #{F* >= F}) / (permutations + 1)`; inertias use the n - 1 divisor,
as vegan's "Variance" column.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | A constrained RDA model from fit(). |
| `options?` | \{ `permutations?`: `number`; `seed?`: `number`; \} | - |
| `options.permutations?` | `number` | Number of row permutations. |
| `options.seed?` | `number` | Seed for reproducibility. |

#### Returns

`Object`

{ pseudoF, pValue, permutations, dfModel, dfResidual,
  constrainedInertia, residualInertia, totalInertia, constrainedProportion, eigenvalues }

***

### transform()

```ts
function transform(
   model, 
   Y, 
   X?): Object[];
```

Transform new data using fitted RDA model

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted RDA model |
| `Y` | `Object` \| `number`[][] | New response data, or a table `{ data, response, predictors }` as `fit` takes (rows missing a value dropped unless `naOmit: false`) |
| `X?` | `number`[][] | New explanatory data, with a response matrix |

#### Returns

`Object`[]

Canonical scores
