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
   folds?): object;
```

Execute cross-validation with a model.

Array API:
  crossValidate(fitFn, scoreFn, X, y, folds?)

Declarative table API:
  crossValidate(fitFn, scoreFn, { data, X, y, encoders? }, options?)
Options can include { k, shuffle, folds } when using descriptors.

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
| `folds` | `Object`[] \| `null` | `null` | Optional fold definitions (each with trainIndices/testIndices); defaults to k-fold |

#### Returns

`object`

Cross-validation results

##### scores

```ts
scores: number[];
```

##### meanScore

```ts
meanScore: number;
```

##### stdScore

```ts
stdScore: number;
```

##### nFolds

```ts
nFolds: number;
```

##### metadata?

```ts
optional metadata?: Object;
```

##### tableFolds?

```ts
optional tableFolds?: Object[];
```
