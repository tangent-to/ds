---
layout: default
title: cca
parent: Multivariate Analysis
grand_parent: API Reference
permalink: /api/multivariate/cca
---
# cca

## Functions

### fit()

```ts
function fit(
   Y, 
   X?, 
   options?): Object;
```

Fit a canonical correspondence analysis.

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `Y` | \| `number`[][] \| \{ `data`: `Object` \| `Object`[]; `response`: `string` \| `string`[]; `predictors`: `string` \| `string`[]; `scaling?`: `1` \| `2`; `omit_missing?`: `boolean`; \} | `undefined` | Non-negative species table (rows: sites), or `{ data, response, predictors }` |
| `X?` | `number`[][] \| `null` | `null` | Numeric predictor matrix (rows: sites), with a species matrix |
| `options?` | \{ `scaling?`: `1` \| `2`; `omit_missing?`: `boolean`; `responseNames?`: `string`[]; `predictorNames?`: `string`[]; \} | `{}` | - |
| `options.scaling?` | `1` \| `2` | `undefined` | 1 preserves the distances between sites, 2 between species |
| `options.omit_missing?` | `boolean` | `undefined` | Table fits: drop rows with a missing value |
| `options.responseNames?` | `string`[] | `undefined` | Species names, with matrices |
| `options.predictorNames?` | `string`[] | `undefined` | Predictor names, with matrices |

#### Returns

`Object`

The model: `scores` (sites as weighted averages, `{ cca1, ... }`), `lcScores` (sites as
  linear combinations of the predictors), `loadings` (species, `{ variable, cca1, ... }`), `constraintScores`
  (predictor arrows, `{ variable, cca1, ... }`), `eigenvalues` (constrained), `unconstrainedEigenvalues`,
  `varianceExplained` (share of the constrained inertia per axis), `totalInertia`, `constrainedInertia`,
  `residualInertia`, `constrainedProportion`, `dfModel`, `dfResidual`, `pseudoF`, the raw matrices
  (`rawScores` = vegan's `CCA$wa`, `rawLcScores` = `$u`, `rawLoadings` = `$v`, `rawConstraintScores` =
  `$biplot`, `unconstrained.rawScores` / `rawLoadings` = `CA$u` / `CA$v`) and `scaling`

#### Example

```ts
const model = mva.cca.fit({ data: sites, response: species, predictors: ['pH', 'N'] });
model.constrainedProportion;  // share of the total inertia the predictors explain
model.eigenvalues;            // one constrained axis per predictor (at most)
```

***

### permutationTest()

```ts
function permutationTest(model, options?): Object;
```

Permutation test of the constrained inertia, as vegan's `anova.cca` on a
CCA: the rows of Qbar are permuted, the weighted predictors are kept, and
pseudo-F = (constrained inertia / dfModel) / (residual inertia /
dfResidual). The p-value is `(1 + #{F* >= F}) / (permutations + 1)`.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | A model from `fit()` |
| `options?` | \{ `permutations?`: `number`; `seed?`: `number`; \} | - |
| `options.permutations?` | `number` | - |
| `options.seed?` | `number` | - |

#### Returns

`Object`

`{ pseudoF, pValue, permutations, dfModel, dfResidual, constrainedInertia,
  residualInertia, totalInertia, constrainedProportion, eigenvalues }`
