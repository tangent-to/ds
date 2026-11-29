---
layout: default
title: utils
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/utils
---
# utils

## Functions

### setSeed()

```ts
function setSeed(value): void;
```

Set random seed for reproducibility

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `value` | `number` | Seed value |

#### Returns

`void`

***

### random()

```ts
function random(): number;
```

Seeded random number generator (LCG)

#### Returns

`number`

Random number between 0 and 1

***

### randomInt()

```ts
function randomInt(min, max): number;
```

Random integer in range [min, max)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `min` | `number` | Minimum value (inclusive) |
| `max` | `number` | Maximum value (exclusive) |

#### Returns

`number`

Random integer

***

### shuffle()

```ts
function shuffle(arr): any[];
```

Shuffle array in place using seeded random

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `arr` | `any`[] | Array to shuffle |

#### Returns

`any`[]

Shuffled array

***

### sample()

```ts
function sample(arr, k): any[];
```

Sample without replacement

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `arr` | `any`[] | Array to sample from |
| `k` | `number` | Number of samples |

#### Returns

`any`[]

Sampled elements
