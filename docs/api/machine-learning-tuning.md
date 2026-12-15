---
layout: default
title: tuning
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/tuning
---
# tuning

## Type Aliases

### SearchResult

```ts
type SearchResult = object;
```

#### Type Parameters

| Type Parameter |
| ------ |

#### Type Declaration

##### bestParams

```ts
bestParams: Object | null;
```

##### bestScore

```ts
bestScore: number;
```

##### bestModel

```ts
bestModel: any;
```

##### results

```ts
results: object[];
```

## Variables

### distributions

```ts
const distributions: object;
```

Parameter distributions for `RandomSearchCV`: `uniform(low, high)`,
`loguniform(low, high)`, `randint(low, high)` (an integer, `high` excluded)
and `choice(options)`.

#### Type Declaration

##### uniform

```ts
uniform: (low, high) => Object;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `low` | `number` |
| `high` | `number` |

###### Returns

`Object`

##### loguniform

```ts
loguniform: (low, high) => Object;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `low` | `number` |
| `high` | `number` |

###### Returns

`Object`

##### randint

```ts
randint: (low, high) => Object;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `low` | `number` |
| `high` | `number` |

###### Returns

`Object`

##### choice

```ts
choice: (options) => Object;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `options` | `any`[] |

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
   options?): 
  | SearchResult
| Promise<SearchResult>;
```

Grid search: cross-validates every combination of `paramGrid` on the same
folds and refits the best (highest mean score) on all the data.

With `workers` (an integer above 1, or 'auto') it returns a Promise of the
same result, and MLPRegressor fold fits (also in a Pipeline) run in parallel
through `nn.fitMany` (nn 0.2 or later), bit for bit the sequential fits;
other estimators fit in this thread.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `fitFn` | (`X`, `y`, `params`) => `any` | Fits and returns a model |
| `scoreFn` | (`model`, `X`, `y`) => `number` | Higher is better |
| `X` | \| `any`[][] \| \{ `data`: `Object`[]; `X`: `string`[]; `y`: `string`; \} | Feature matrix, or a table (then `y` is null; a label column reaches `fitFn` and `scoreFn` as the labels, not codes) |
| `y` | `any`[] \| `null` | Targets |
| `paramGrid` | \{ \} | `{ name: [values] }` |
| `options?` | \{ `k?`: `number`; `shuffle?`: `boolean`; `seed?`: `number` \| `null`; `folds?`: `object`[]; `verbose?`: `boolean`; `workers?`: `number` \| `"auto"`; \} | - |
| `options.k?` | `number` | Folds |
| `options.shuffle?` | `boolean` | - |
| `options.seed?` | `number` \| `null` | Seeds the fold shuffle (and the random draws) |
| `options.folds?` | `object`[] | Folds to use instead |
| `options.verbose?` | `boolean` | Log progress to the console |
| `options.workers?` | `number` \| `"auto"` | Above 1 or 'auto': returns a Promise |

#### Returns

  \| [`SearchResult`](#searchresult)
  \| `Promise`\<[`SearchResult`](#searchresult)\>

***

### RandomSearchCV()

```ts
function RandomSearchCV(
   fitFn, 
   scoreFn, 
   X, 
   y, 
   paramDistributions, 
   options?): 
  | SearchResult
| Promise<SearchResult>;
```

Random search: cross-validates `nIter` parameter sets drawn from
`paramDistributions` on the same folds and refits the best (highest mean
score) on all the data; `workers` as for `GridSearchCV`.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `fitFn` | (`X`, `y`, `params`) => `any` | Fits and returns a model |
| `scoreFn` | (`model`, `X`, `y`) => `number` | Higher is better |
| `X` | \| `any`[][] \| \{ `data`: `Object`[]; `X`: `string`[]; `y`: `string`; \} | Feature matrix, or a table (then `y` is null; a label column reaches `fitFn` and `scoreFn` as the labels, not codes) |
| `y` | `any`[] \| `null` | Targets |
| `paramDistributions` | \{ \} | `{ name: [values] }` (drawn uniformly) or `{ name: distributions.loguniform(1e-4, 1e-1) }` |
| `options?` | \{ `nIter?`: `number`; `k?`: `number`; `shuffle?`: `boolean`; `seed?`: `number` \| `null`; `folds?`: `object`[]; `verbose?`: `boolean`; `workers?`: `number` \| `"auto"`; \} | - |
| `options.nIter?` | `number` | Parameter sets to try |
| `options.k?` | `number` | Folds |
| `options.shuffle?` | `boolean` | - |
| `options.seed?` | `number` \| `null` | Seeds the fold shuffle (and the random draws) |
| `options.folds?` | `object`[] | Folds to use instead |
| `options.verbose?` | `boolean` | Log progress to the console |
| `options.workers?` | `number` \| `"auto"` | Above 1 or 'auto': returns a Promise |

#### Returns

  \| [`SearchResult`](#searchresult)
  \| `Promise`\<[`SearchResult`](#searchresult)\>
