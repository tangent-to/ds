---
layout: default
title: interpret
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/interpret
---
# interpret

## Functions

### featureImportance()

```ts
function featureImportance(
   model, 
   X, 
   y, 
   scoreFn, 
   options?): Object[];
```

Compute feature importance via permutation

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted model with predict method |
| `X` | `number`[][] | Feature matrix |
| `y` | `number`[] | Target values |
| `scoreFn` | `Function` | Scoring function (yTrue, yPred) => score |
| `options` | `Object` | {nRepeats, seed} |

#### Returns

`Object`[]

Feature importance scores

***

### coefficientImportance()

```ts
function coefficientImportance(model, featureNames?): Object[];
```

Compute coefficient-based feature importance (for linear models)

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `model` | `Object` | `undefined` | Fitted linear model with coefficients |
| `featureNames` | `string`[] | `null` | Feature names (optional) |

#### Returns

`Object`[]

Feature importance based on coefficients

***

### partialDependence()

```ts
function partialDependence(
   model, 
   X, 
   feature, 
   options?): Object;
```

Compute partial dependence for a feature

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted model with predict method |
| `X` | `number`[][] | Feature matrix |
| `feature` | `number` | Feature index |
| `options` | `Object` | {gridSize, percentiles} |

#### Returns

`Object`

{values, predictions}

***

### residualPlotData()

```ts
function residualPlotData(
   model, 
   X, 
   y): Object;
```

Compute residual plot data

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted model with predict method |
| `X` | `number`[][] | Feature matrix |
| `y` | `number`[] | Target values |

#### Returns

`Object`

{fitted, residuals, standardized}

***

### correlationMatrix()

```ts
function correlationMatrix(X, featureNames?): Object;
```

Compute correlation matrix

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `X` | `number`[][] | `undefined` | Feature matrix |
| `featureNames` | `string`[] | `null` | Feature names (optional) |

#### Returns

`Object`

{matrix, features}

***

### learningCurve()

```ts
function learningCurve(
   fitFn, 
   scoreFn, 
   X, 
   y, 
   options?): Object;
```

Learning curve data (performance vs training size)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `fitFn` | `Function` | Function to fit model: (X, y) => model |
| `scoreFn` | `Function` | Scoring function: (yTrue, yPred) => score |
| `X` | `number`[][] | Feature matrix |
| `y` | `any`[] | Target values |
| `options` | `Object` | {trainSizes, cv} |

#### Returns

`Object`

{trainSizes, trainScores, testScores}
