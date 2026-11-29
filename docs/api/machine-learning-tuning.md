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
   options?): Object;
```

Grid Search Cross-Validation

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `fitFn` | `Function` | Function (X, y, params) => model |
| `scoreFn` | `Function` | Function (model, X, y) => score |
| `X` | `any`[] | Feature matrix |
| `y` | `any`[] | Target values |
| `paramGrid` | `Object` | Parameter grid {param1: [values], param2: [values]} |
| `options` | `Object` | {k, shuffle, seed, folds, verbose} |

#### Returns

`Object`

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
   options?): Object;
```

Random Search Cross-Validation

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `fitFn` | `Function` | Function (X, y, params) => model |
| `scoreFn` | `Function` | Function (model, X, y) => score |
| `X` | `any`[] | Feature matrix |
| `y` | `any`[] | Target values |
| `paramDistributions` | `Object` | Parameter distributions |
| `options` | `Object` | {nIter, k, shuffle, seed, folds, verbose} |

#### Returns

`Object`

{bestParams, bestScore, bestModel, results}
