---
layout: default
title: validation
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/validation
---
# validation

## Functions

### trainTestSplit()

```ts
function trainTestSplit(
   X, 
   y?, 
   options?): Object;
```

Split data into train and test sets
Supports both raw matrices and declarative table descriptors

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | `undefined` | Design matrix (n × p) or a table descriptor ({ data, X, y, ... }) |
| `y` | `Object` \| `number`[] \| `string`[] \| `null` | `null` | Response vector, or options object when X is a table descriptor |
| `options` | \{ `ratio?`: `number`; `shuffle?`: `boolean`; `seed?`: `number`; \} | `{}` | Split options |
| `options.ratio?` | `number` | `undefined` | Fraction of samples assigned to the train set (default 0.8) |
| `options.shuffle?` | `boolean` | `undefined` | Whether to shuffle indices before splitting (default true) |
| `options.seed?` | `number` | `undefined` | Optional random seed for reproducible shuffling |

#### Returns

`Object`

Split result with XTrain/XTest, optional yTrain/yTest, and trainIndices/testIndices (or table views for descriptor input)

***

### kFold()

```ts
function kFold(
   X, 
   y, 
   k?, 
   shuffle?): Object[];
```

K-Fold cross-validation generator

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `any`[] | `undefined` | Feature matrix |
| `y` | `any`[] | `undefined` | Target values |
| `k` | `number` | `5` | Number of folds |
| `shuffle` | `boolean` | `false` | Whether to shuffle data |

#### Returns

`Object`[]

Array of fold objects

***

### stratifiedKFold()

```ts
function stratifiedKFold(
   X, 
   y, 
   k?): Object[];
```

Stratified K-Fold for classification with balanced class distribution

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `any`[] | `undefined` | Feature matrix |
| `y` | `any`[] | `undefined` | Target labels |
| `k` | `number` | `5` | Number of folds |

#### Returns

`Object`[]

Array of fold objects

***

### groupKFold()

```ts
function groupKFold(
   X, 
   y, 
   groups, 
   k?): Object[];
```

Group K-Fold keeping group membership intact

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `any`[] | `undefined` | Feature matrix |
| `y` | `any`[] | `undefined` | Target values |
| `groups` | `any`[] | `undefined` | Group labels |
| `k` | `number` | `5` | Number of folds |

#### Returns

`Object`[]

Array of fold objects

***

### leaveOneOut()

```ts
function leaveOneOut(X, _y): Object[];
```

Leave-One-Out cross-validation

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[] | Feature matrix |
| `_y` | `any` | - |

#### Returns

`Object`[]

Array of fold objects

***

### shuffleSplit()

```ts
function shuffleSplit(
   X, 
   y, 
   options?): Object[];
```

Shuffle Split - repeated random train-test splits

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[] | Feature matrix |
| `y` | `any`[] | Target values |
| `options` | `Object` | {nSplits, testRatio, seed} |

#### Returns

`Object`[]

Array of split objects

***

### crossValidate()

```ts
function crossValidate(
   fitFn, 
   scoreFn, 
   X, 
   y?, 
   folds?, 
   options?): 
  | Promise<Object>
  | {
  scores: number[];
  meanScore: number;
  stdScore: number;
  nFolds: number;
  metadata?: Object;
  tableFolds?: Object[];
};
```

Execute cross-validation with a model.

Array API:
  crossValidate(fitFn, scoreFn, X, y, folds?, options?)
  crossValidate(fitFn, scoreFn, X, y, { folds?, workers? })

Declarative table API:
  crossValidate(fitFn, scoreFn, { data, X, y, encoders? }, options?)
Options can include { k, shuffle, folds, workers } when using descriptors.

With `workers` (an integer above 1, or 'auto'), crossValidate returns a
Promise of the same result: the folds' nn-backed fits (MLPRegressor, also
inside a Pipeline) run in parallel through `nn.fitMany` (nn 0.2 or later;
with an older nn they run one after another here). Each fold's model and
score are bit for bit those of the sequential path. Other estimators fit in
this thread as before. `workers: 1` or none is the synchronous path.

Returns:
  { scores, meanScore, stdScore, nFolds, metadata?, tableFolds? }
When invoked with a descriptor, metadata/tableFolds include the training encoders
and per-fold table views for further inspection.

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `fitFn` | `Function` | `undefined` | Fits a model given (XTrain, yTrain) and returns the model |
| `scoreFn` | `Function` | `undefined` | Scores a model given (model, XTest, yTest) and returns a number |
| `X` | `Object` \| `number`[][] | `undefined` | Design matrix (n × p) or a table descriptor ({ data, X, y, encoders? }) |
| `y` | `Object` \| `number`[] \| `string`[] \| `null` | `null` | Response vector, or options object when X is a table descriptor |
| `folds` | `Object` \| `Object`[] \| `null` | `null` | Optional fold definitions (each with trainIndices/testIndices), or options; defaults to k-fold |
| `options?` | \{ `workers?`: `number` \| `"auto"`; \} | `{}` | - |
| `options.workers?` | `number` \| `"auto"` | `undefined` | Fit nn-backed folds in this many workers |

#### Returns

  \| `Promise`\<`Object`\>
  \| \{
  `scores`: `number`[];
  `meanScore`: `number`;
  `stdScore`: `number`;
  `nFolds`: `number`;
  `metadata?`: `Object`;
  `tableFolds?`: `Object`[];
\}

Cross-validation results (a Promise with `workers`)
