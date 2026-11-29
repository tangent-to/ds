---
layout: default
title: tuning
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/tuning
---
# tuning

## Variables

### distributions

```ts
const distributions: object;
```

Create parameter distribution objects

#### Type Declaration

##### uniform

```ts
uniform: (low, high) => Object;
```

Uniform distribution

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `low` | `number` | - |
| `high` | `number` | - |

###### Returns

`Object`

##### loguniform

```ts
loguniform: (low, high) => Object;
```

Log-uniform distribution (for learning rates, etc.)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `low` | `number` | - |
| `high` | `number` | - |

###### Returns

`Object`

##### randint

```ts
randint: (low, high) => Object;
```

Random integer

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `low` | `number` | - |
| `high` | `number` | - |

###### Returns

`Object`

##### choice

```ts
choice: (options) => Object;
```

Choice from options

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | `any`[] | - |

###### Returns

`Object`

## Functions

### GridSearchCV()

```ts
function GridSearchCV(
   fitFn, 
   scoreFn, 
   X, 
   y, 
   paramGrid, 
options?): Object | Promise<Object>;
```

Grid Search Cross-Validation

With `workers` (an integer above 1, or 'auto') it returns a Promise of the
same result: every candidate's nn-backed fold fits (MLPRegressor, also in a
Pipeline) run in parallel through `nn.fitMany` (nn 0.2 or later; with an
older nn, one after another here), each bit for bit the sequential fit, and
the best candidate is refit once on all the data. Other estimators fit in
this thread as before; `workers: 1` or none is the synchronous path.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `fitFn` | `Function` | Function (X, y, params) => model |
| `scoreFn` | `Function` | Function (model, X, y) => score |
| `X` | `any`[] | Feature matrix |
| `y` | `any`[] | Target values |
| `paramGrid` | `Object` | Parameter grid {param1: [values], param2: [values]} |
| `options` | `Object` | {k, shuffle, seed, folds, verbose, workers} |

#### Returns

`Object` \| `Promise`\<`Object`\>

{bestParams, bestScore, bestModel, results}

***

### RandomSearchCV()

```ts
function RandomSearchCV(
   fitFn, 
   scoreFn, 
   X, 
   y, 
   paramDistributions, 
options?): Object | Promise<Object>;
```

Random Search Cross-Validation

`workers` as for GridSearchCV.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `fitFn` | `Function` | Function (X, y, params) => model |
| `scoreFn` | `Function` | Function (model, X, y) => score |
| `X` | `any`[] | Feature matrix |
| `y` | `any`[] | Target values |
| `paramDistributions` | `Object` | Parameter distributions |
| `options` | `Object` | {nIter, k, shuffle, seed, folds, verbose, workers} |

#### Returns

`Object` \| `Promise`\<`Object`\>

{bestParams, bestScore, bestModel, results}
