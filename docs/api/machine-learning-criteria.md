---
layout: default
title: criteria
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/criteria
---
# criteria

## Functions

### gini()

```ts
function gini(labels): number;
```

Gini impurity for classification
Measures probability of misclassification
Lower is better (0 = pure node)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `labels` | `any`[] | Array of labels |

#### Returns

`number`

Gini impurity [0, 1]

***

### entropy()

```ts
function entropy(labels): number;
```

Entropy (information gain) for classification
Measures uncertainty/disorder in the data
Lower is better (0 = pure node)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `labels` | `any`[] | Array of labels |

#### Returns

`number`

Entropy [0, log2(n_classes)]

***

### variance()

```ts
function variance(values): number;
```

Variance for regression
Measures spread of continuous values
Lower is better (0 = all values equal)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `values` | `number`[] | Array of numeric values |

#### Returns

`number`

Variance

***

### mse()

```ts
function mse(values): number;
```

Mean Squared Error (MSE) for regression
Alternative to variance, measures prediction error

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `values` | `number`[] | Array of numeric values |

#### Returns

`number`

MSE (same as variance for single node)

***

### mae()

```ts
function mae(values): number;
```

Mean Absolute Error (MAE) for regression
Robust alternative to MSE

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `values` | `number`[] | Array of numeric values |

#### Returns

`number`

MAE

***

### classificationError()

```ts
function classificationError(labels): number;
```

Classification error (misclassification rate)
Simple impurity measure based on majority class

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `labels` | `any`[] | Array of labels |

#### Returns

`number`

Classification error [0, 1]

***

### getCriterionFunction()

```ts
function getCriterionFunction(criterion, task?): Function;
```

Get impurity function by name

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `criterion` | `string` \| `Function` | `undefined` | Criterion name or custom function |
| `task` | `string` | `'classification'` | 'classification' or 'regression' |

#### Returns

`Function`

Impurity function

***

### informationGain()

```ts
function informationGain(
   parentLabels, 
   leftLabels, 
   rightLabels, 
   impurityFn?): number;
```

Compute information gain (reduction in impurity)

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `parentLabels` | `any`[] | `undefined` | Labels before split |
| `leftLabels` | `any`[] | `undefined` | Labels in left child |
| `rightLabels` | `any`[] | `undefined` | Labels in right child |
| `impurityFn` | `Function` | `gini` | Impurity function (gini, entropy, etc.) |

#### Returns

`number`

Information gain
