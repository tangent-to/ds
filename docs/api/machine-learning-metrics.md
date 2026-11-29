---
layout: default
title: metrics
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/metrics
---
# metrics

## Functions

### mse()

```ts
function mse(yTrue, yPred): number;
```

Mean Squared Error

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `number`[] | True values |
| `yPred` | `number`[] | Predicted values |

#### Returns

`number`

MSE

***

### rmse()

```ts
function rmse(yTrue, yPred): number;
```

Root Mean Squared Error

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `number`[] | True values |
| `yPred` | `number`[] | Predicted values |

#### Returns

`number`

RMSE

***

### mae()

```ts
function mae(yTrue, yPred): number;
```

Mean Absolute Error

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `number`[] | True values |
| `yPred` | `number`[] | Predicted values |

#### Returns

`number`

MAE

***

### r2()

```ts
function r2(yTrue, yPred): number;
```

R² (coefficient of determination)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `number`[] | True values |
| `yPred` | `number`[] | Predicted values |

#### Returns

`number`

R²

***

### accuracy()

```ts
function accuracy(yTrue, yPred): number;
```

Accuracy score

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `any`[] | True labels |
| `yPred` | `any`[] | Predicted labels |

#### Returns

`number`

Accuracy

***

### confusionMatrix()

```ts
function confusionMatrix(yTrue, yPred): Object;
```

Confusion matrix: rows the true labels, columns the predicted, both in
sorted order (numbers by value, strings in code-point order), as
classifiers' `classes_` and scikit-learn's `confusion_matrix`

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `any`[] | True labels |
| `yPred` | `any`[] | Predicted labels |

#### Returns

`Object`

{matrix, labels}

***

### confusionMatrixText()

```ts
function confusionMatrixText(yTrue, yPred): string;
```

Format confusion matrix as text

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `any`[] | True labels |
| `yPred` | `any`[] | Predicted labels |

#### Returns

`string`

Formatted confusion matrix

***

### precision()

```ts
function precision(
   yTrue, 
   yPred, 
   positiveLabel?): number;
```

Precision score (for binary classification)

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `yTrue` | `any`[] | `undefined` | True labels |
| `yPred` | `any`[] | `undefined` | Predicted labels |
| `positiveLabel` | `any` | `1` | Label to consider as positive |

#### Returns

`number`

Precision

***

### recall()

```ts
function recall(
   yTrue, 
   yPred, 
   positiveLabel?): number;
```

Recall score (for binary classification)

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `yTrue` | `any`[] | `undefined` | True labels |
| `yPred` | `any`[] | `undefined` | Predicted labels |
| `positiveLabel` | `any` | `1` | Label to consider as positive |

#### Returns

`number`

Recall

***

### f1()

```ts
function f1(
   yTrue, 
   yPred, 
   positiveLabel?): number;
```

F1 score

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `yTrue` | `any`[] | `undefined` | True labels |
| `yPred` | `any`[] | `undefined` | Predicted labels |
| `positiveLabel` | `any` | `1` | Label to consider as positive |

#### Returns

`number`

F1 score

***

### logLoss()

```ts
function logLoss(
   yTrue, 
   yPred, 
   eps?): number;
```

Log loss (cross-entropy loss)

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `yTrue` | `any`[] | `undefined` | True labels (0 or 1) |
| `yPred` | `number`[] | `undefined` | Predicted probabilities |
| `eps` | `number` | `1e-15` | Small constant to avoid log(0) |

#### Returns

`number`

Log loss

***

### rocAuc()

```ts
function rocAuc(yTrue, yPred): number;
```

ROC AUC score (simplified for binary classification)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `any`[] | True labels (0 or 1) |
| `yPred` | `number`[] | Predicted probabilities |

#### Returns

`number`

AUC

***

### cohenKappa()

```ts
function cohenKappa(yTrue, yPred): number;
```

Cohen's Kappa coefficient

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `any`[] | True labels |
| `yPred` | `any`[] | Predicted labels |

#### Returns

`number`

Kappa

***

### adjustedRandIndex()

```ts
function adjustedRandIndex(yTrue, yPred): number;
```

Adjusted Rand Index, as scikit-learn's `adjusted_rand_score`: from the pair
confusion matrix of the two partitions (counted exactly, in integers),
`2 (tp tn - fn fp) / ((tp + fn)(fn + tn) + (tp + fp)(fp + tn))`. Two
partitions that agree on every pair score 1, degenerate ones included (one
cluster each, all singletons each, fewer than two rows).

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `any`[] | True labels |
| `yPred` | `any`[] | Predicted labels |

#### Returns

`number`

Adjusted Rand Index
