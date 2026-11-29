---
layout: default
title: polynomial
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/polynomial
---
# polynomial

## Functions

### polynomialFeatures()

```ts
function polynomialFeatures(X, degree): number[][];
```

Create polynomial features from input

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any` | Input features (n × 1 for univariate) |
| `degree` | `number` | Polynomial degree |

#### Returns

`number`[][]

Polynomial features

***

### fit()

```ts
function fit(
   X, 
   y, 
   options?): Object;
```

Fit polynomial regression model

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[] \| `number`[][] | Input data (can be 1D for univariate) |
| `y` | `number`[] | Target values |
| `options` | `Object` | {degree: polynomial degree, intercept: include intercept} |

#### Returns

`Object`

{coefficients, degree, fitted, residuals, rSquared}

***

### predict()

```ts
function predict(
   model, 
   X, 
   options?): number[];
```

Predict using polynomial regression model

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted model from fit() |
| `X` | `number`[] \| `number`[][] | New data |
| `options` | `Object` | {intercept: boolean} |

#### Returns

`number`[]

Predictions
