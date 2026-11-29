---
layout: default
title: Core Utilities
parent: API Reference
nav_order: 5
has_children: true
permalink: /api/core
---
# core

## Namespaces

- [linalg](/api/core/linalg)
- [math](/api/core/math)
- [optimize](/api/core/optimize)
- [persistence](/api/core/persistence)
- [spatial](/api/core/spatial)
- [table](/api/core/table)

## Functions

### parseFormula()

```ts
function parseFormula(formula, _data?): Object;
```

Parse an R-style formula string

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `formula` | `string` | `undefined` | Formula string like 'y ~ x1 + x2' |
| `_data` | `null` | `null` | - |

#### Returns

`Object`

Parsed formula specification

***

### applyFormula()

```ts
function applyFormula(
   formula, 
   data, 
   options?): Object;
```

Apply formula to data to extract design matrix and response

Like R's default `na.action = na.omit`, rows with a missing value (null,
undefined or NaN) in any variable the formula uses, or whose model-frame
value comes out NaN (e.g. `log(-1)`), are dropped before the design matrix
is built. `rowIndices` lists the original rows that were kept and `omitted`
the ones that were dropped.

Columns of strings or booleans, and factor(x) / C(x) terms, are factors
coded as R's model.matrix: levels in code-point order (R's under
LC_COLLATE=C), treatment contrasts when the model has an intercept, one
column per level for the first factor without one. `xlevels` gives the
levels; passing it back codes new data with the same columns.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `formula` | `string` | Formula string |
| `data` | `Object`[] | Data array (or Arquero-like table) |
| `options` | \{ `intercept?`: `boolean`; `modelIntercept?`: `boolean`; `xlevels?`: \{ \}; `naOmit?`: `boolean`; `response?`: `boolean`; `random?`: `boolean`; `naVariables?`: `string`[]; \} | Additional options |
| `options.intercept?` | `boolean` | Add an "(Intercept)" column (never when the formula removes the intercept with '0 +' or '- 1') |
| `options.modelIntercept?` | `boolean` | Whether the model has an intercept, for coding factors, when the fitter adds the column itself (`intercept: false`); defaults to `intercept` |
| `options.xlevels?` | \{ \} | Factor levels from a previous call (a fit); a level not among them is an error, as in R |
| `options.naOmit?` | `boolean` | Drop incomplete rows (alias: omit_missing) |
| `options.response?` | `boolean` | Extract the response; false builds the predictor side only (e.g. for prediction on new data) |
| `options.random?` | `boolean` | Use the random-effect terms |
| `options.naVariables?` | `string`[] | Further columns that must be complete for a row to be kept (e.g. a weights column) |

#### Returns

`Object`

{X, y, groups, randomEffects, columnNames, xlevels,
  intercept, parsed, rows, rowIndices, omitted}; `intercept` tells whether
  the model has an intercept
