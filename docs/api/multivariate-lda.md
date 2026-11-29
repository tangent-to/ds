---
layout: default
title: lda
parent: Multivariate Analysis
grand_parent: API Reference
permalink: /api/multivariate/lda
---
# lda

## Functions

### fit()

```ts
function fit(
   X, 
   y, 
   options?): Object;
```

Fit LDA model

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Design matrix (n × p), or a declarative config object with X/y/data |
| `y` | (`string` \| `number`)[] | Class label vector |
| `options` | \{ `scale?`: `boolean`; `scaling?`: `number`; `omit_missing?`: `boolean`; `naOmit?`: `boolean`; `encoders?`: `Object`; \} | Fitting options |
| `options.scale?` | `boolean` | Scale features to unit variance (default false) |
| `options.scaling?` | `number` | Ordination scaling, 1 or 2 (default 2) |
| `options.omit_missing?` | `boolean` | Omit rows with missing values (alias of naOmit) |
| `options.naOmit?` | `boolean` | Omit rows with missing values (default true) |
| `options.encoders?` | `Object` | Label encoders for declarative input |

#### Returns

`Object`

Fitted LDA model

***

### transform()

```ts
function transform(model, X): Object[];
```

Project new data onto the fitted discriminant axes

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted LDA model |
| `X` | `Object` \| `number`[][] | New data matrix (n × p), or a table `{ X: columns, data }` (columns default to the fitted ones) |

#### Returns

`Object`[]

Discriminant score objects, one per row

***

### predict()

```ts
function predict(model, X): (string | number)[];
```

Predict class labels for new data using nearest class-mean in discriminant space

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted LDA model |
| `X` | `Object` \| `number`[][] | New data matrix (n × p), or a table `{ X: columns, data }` (columns default to the fitted ones) |

#### Returns

(`string` \| `number`)[]

Predicted class label for each row
