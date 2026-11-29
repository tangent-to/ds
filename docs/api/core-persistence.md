---
layout: default
title: persistence
parent: Core Utilities
grand_parent: API Reference
permalink: /api/core/persistence
---
# persistence

## Functions

### saveModel()

```ts
function saveModel(model): string;
```

Save model to JSON

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Model object with toJSON method or estimator instance |

#### Returns

`string`

JSON string representation of the model

***

### loadModel()

```ts
function loadModel(json): Object;
```

Load model from JSON

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `json` | `string` | JSON string representation |

#### Returns

`Object`

Reconstructed model object

***

### addSerializationSupport()

```ts
function addSerializationSupport(EstimatorClass, toJSONFn): void;
```

Add toJSON method to an estimator class prototype
This allows models to define their own serialization logic

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `EstimatorClass` | `Function` | Estimator class |
| `toJSONFn` | `Function` | Custom toJSON function |

#### Returns

`void`

***

### serializeValue()

```ts
function serializeValue(value): any;
```

Serialize model to file-safe object
Handles special types like undefined, Infinity, NaN

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `value` | `any` | Value to serialize |

#### Returns

`any`

Serializable value

***

### deserializeValue()

```ts
function deserializeValue(value): any;
```

Deserialize value from file-safe object

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `value` | `any` | Value to deserialize |

#### Returns

`any`

Deserialized value

***

### makeSaveable()

```ts
function makeSaveable(model): Object;
```

Create a saveable model wrapper
Adds save() method to any model object

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Model object |

#### Returns

`Object`

Model with save() method
