---
layout: default
title: loss
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/loss
---
# loss

## Functions

### mseLoss()

```ts
function mseLoss(yTrue, yPred): number;
```

Mean Squared Error Loss

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `number`[] | True values |
| `yPred` | `number`[] | Predicted values |

#### Returns

`number`

***

### maeLoss()

```ts
function maeLoss(yTrue, yPred): number;
```

Mean Absolute Error Loss

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `number`[] | True values |
| `yPred` | `number`[] | Predicted values |

#### Returns

`number`

***

### logLoss()

```ts
function logLoss(
   yTrue, 
   yPred, 
   epsilon?): number;
```

Binary Cross-Entropy Loss (Log Loss)

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `yTrue` | `number`[] | `undefined` | True labels (0 or 1) |
| `yPred` | `number`[] | `undefined` | Predicted probabilities |
| `epsilon` | `number` | `1e-15` | Small value to avoid log(0) |

#### Returns

`number`

***

### crossEntropy()

```ts
function crossEntropy(
   yTrue, 
   yPred, 
   epsilon?): number;
```

Categorical Cross-Entropy Loss

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `yTrue` | `number`[][] | `undefined` | One-hot encoded true labels |
| `yPred` | `number`[][] | `undefined` | Predicted probabilities |
| `epsilon` | `number` | `1e-15` | Small value to avoid log(0) |

#### Returns

`number`

***

### hingeLoss()

```ts
function hingeLoss(yTrue, yPred): number;
```

Hinge Loss (for SVM)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `number`[] | True labels (-1 or 1) |
| `yPred` | `number`[] | Predicted scores |

#### Returns

`number`

***

### huberLoss()

```ts
function huberLoss(
   yTrue, 
   yPred, 
   delta?): number;
```

Huber Loss (robust to outliers)

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `yTrue` | `number`[] | `undefined` | True values |
| `yPred` | `number`[] | `undefined` | Predicted values |
| `delta` | `number` | `1.0` | Threshold for switching from quadratic to linear |

#### Returns

`number`

***

### getLossFunction()

```ts
function getLossFunction(name): Function;
```

Get loss function by name

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `name` | `string` | Loss function name |

#### Returns

`Function`

Loss function
