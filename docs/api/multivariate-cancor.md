---
layout: default
title: cancor
parent: Multivariate Analysis
grand_parent: API Reference
permalink: /api/multivariate/cancor
---
# cancor

## Functions

### fit()

```ts
function fit(
   X, 
   Y?, 
   options?): Object;
```

Fit a canonical correlation analysis.

Accepts either numeric matrices (fit(XMatrix, YMatrix, options)) or a declarative
object: fit({ X: ['col1', ...], Y: ['colA', ...], data, omit_missing, center, scale }).

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | Design matrix (n × p) for the first dataset, or a declarative config object |
| `Y` | `number`[][] | `null` | Design matrix (n × q) for the second dataset (ignored when X is declarative) |
| `options` | \{ `center?`: `boolean`; `scale?`: `boolean`; `columnsX?`: `string`[]; `columnsY?`: `string`[]; \} | `{}` | Fitting options |
| `options.center?` | `boolean` | `undefined` | Center columns to zero mean (default true) |
| `options.scale?` | `boolean` | `undefined` | Scale columns to unit variance (default false) |
| `options.columnsX?` | `string`[] | `undefined` | Column names for X |
| `options.columnsY?` | `string`[] | `undefined` | Column names for Y |

#### Returns

`Object`

Fitted canonical correlation model

***

### transformX()

```ts
function transformX(
   model, 
   X, 
   options?): Object[];
```

Project new X data onto the fitted X canonical variates

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted canonical correlation model |
| `X` | `number`[][] | New X data matrix (n × p) |
| `options` | `Object` | Transform options |

#### Returns

`Object`[]

Canonical score objects, one per row

***

### transformY()

```ts
function transformY(
   model, 
   Y, 
   options?): Object[];
```

Project new Y data onto the fitted Y canonical variates

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted canonical correlation model |
| `Y` | `number`[][] | New Y data matrix (n × q) |
| `options` | `Object` | Transform options |

#### Returns

`Object`[]

Canonical score objects, one per row

***

### transform()

```ts
function transform(
   model, 
   X, 
   Y?, 
   options?): Object;
```

Project new X and Y data onto their fitted canonical variates

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted canonical correlation model |
| `X` | `Object` \| `number`[][] | New X data matrix (n × p), or `{ data, X }`; or a table `{ data, X, Y }` for both sets, as `fit` takes (then no `Y`) |
| `Y?` | `Object` \| `number`[][] | New Y data matrix (n × q), or `{ data, Y }` |
| `options?` | `Object` | Transform options |

#### Returns

`Object`

Object with xScores and yScores arrays of score objects
