---
layout: default
title: ca
parent: Multivariate Analysis
grand_parent: API Reference
permalink: /api/multivariate/ca
---
# ca

## Functions

### fit()

```ts
function fit(Y, options?): Object;
```

Fit a correspondence analysis.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `Y` | `Object` \| `number`[][] | Non-negative table (rows: sites, columns: species), or `{ data, columns }` (an array of row objects or an Arquero table) |
| `options?` | \{ `scaling?`: `1` \| `2`; `columns?`: `string`[]; `omit_missing?`: `boolean`; \} | - |
| `options.scaling?` | `1` \| `2` | 1 preserves the distances between sites, 2 between species |
| `options.columns?` | `string`[] | Columns to use with a table, or names for a matrix's columns |
| `options.omit_missing?` | `boolean` | Table fits: drop rows with a missing value |

#### Returns

`Object`

`{ eigenvalues, totalInertia, varianceExplained, scores, loadings, rawScores, rawLoadings,
  rowWeights, columnWeights, singularValues, scaling, featureNames, nSamples }`; `scores` are the sites
  (`{ ca1, ca2, ... }` per row) and `loadings` the species (`{ variable, ca1, ... }`) in the chosen scaling,
  `rawScores` and `rawLoadings` the unscaled matrices (vegan's `CA$u` and `CA$v`)

#### Example

```ts
const model = mva.ca.fit([[10, 0, 5], [2, 8, 1], [0, 3, 9]]);
model.eigenvalues;   // two axes: min(3, 3) - 1
model.totalInertia;  // chi-square of the table / grand total
```

***

### transform()

```ts
function transform(model, Y): Object[];
```

Scores of new sites (supplementary rows) on the fitted axes, by the
transition formula: a new site lies at the weighted average of the species
scores of scaling 1, divided by sqrt(eigenvalue) in scaling 2. A training
row gets back its own score.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted CA model |
| `Y` | `Object` \| `number`[][] | New rows on the fitted species (same column order), or `{ data, columns }` (columns default to the fitted ones) |

#### Returns

`Object`[]

`{ ca1, ca2, ... }` per row
