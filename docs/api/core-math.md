---
layout: default
title: math
parent: Core Utilities
grand_parent: API Reference
permalink: /api/core/math
---
# math

## Variables

### EPSILON

```ts
const EPSILON: 1e-10 = 1e-10;
```

Default tolerance of `approxEqual`: 1e-10.

***

### PI

```ts
const PI: number = Math.PI;
```

`Math.PI`.

***

### E

```ts
const E: number = Math.E;
```

`Math.E`.

***

### std

```ts
const std: (arr, sample, options?) => number = stddev;
```

Alias for stddev (standard deviation)

Standard deviation of array

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `arr` | `number`[] | `undefined` | Array of numbers |
| `sample` | `boolean` | `true` | If true, use sample variance (n-1) |
| `options?` | `Object` | `{}` | { naOmit?: boolean } |

#### Returns

`number`

Standard deviation

#### Param

**arr**

Array of numbers

#### Param

**sample**

If true, use sample variance (n-1)

#### Param

**options**

{ naOmit?: boolean }

#### Returns

Standard deviation

***

### sd

```ts
const sd: (arr, sample, options?) => number = stddev;
```

Alias for stddev (standard deviation) - R-style naming

Standard deviation of array

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `arr` | `number`[] | `undefined` | Array of numbers |
| `sample` | `boolean` | `true` | If true, use sample variance (n-1) |
| `options?` | `Object` | `{}` | { naOmit?: boolean } |

#### Returns

`number`

Standard deviation

#### Param

**arr**

Array of numbers

#### Param

**sample**

If true, use sample variance (n-1)

#### Param

**options**

{ naOmit?: boolean }

#### Returns

Standard deviation

## Functions

### approxEqual()

```ts
function approxEqual(
   a, 
   b, 
   tolerance?): boolean;
```

Approximate equality comparison for floating point numbers

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `a` | `number` | `undefined` | First number |
| `b` | `number` | `undefined` | Second number |
| `tolerance` | `number` | `EPSILON` | Tolerance for comparison |

#### Returns

`boolean`

True if approximately equal

***

### guardFinite()

```ts
function guardFinite(value, name?): number;
```

Guard against non-finite values

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `value` | `number` | `undefined` | Value to check |
| `name` | `string` | `'value'` | Name for error message |

#### Returns

`number`

The value if valid

#### Throws

If value is not finite

***

### guardPositive()

```ts
function guardPositive(value, name?): number;
```

Guard against negative values

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `value` | `number` | `undefined` | Value to check |
| `name` | `string` | `'value'` | Name for error message |

#### Returns

`number`

The value if valid

#### Throws

If value is negative

***

### guardProbability()

```ts
function guardProbability(value, name?): number;
```

Guard against values outside [0, 1]

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `value` | `number` | `undefined` | Value to check |
| `name` | `string` | `'value'` | Name for error message |

#### Returns

`number`

The value if valid

#### Throws

If value is outside [0, 1]

***

### sum()

```ts
function sum(arr, options?): number;
```

Sum of array

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `arr` | `number`[] | Array of numbers |
| `options` | \{ \} | - |

#### Returns

`number`

Sum

***

### mean()

```ts
function mean(arr, options?): number;
```

Mean of array

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `arr` | `number`[] | Array of numbers |
| `options?` | `Object` | { naOmit?: boolean } |

#### Returns

`number`

Mean

***

### variance()

```ts
function variance(
   arr, 
   sample?, 
   options?): number;
```

Variance of array

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `arr` | `number`[] | `undefined` | Array of numbers |
| `sample` | `boolean` | `true` | If true, use sample variance (n-1) |
| `options?` | `Object` | `{}` | { naOmit?: boolean } |

#### Returns

`number`

Variance

***

### stddev()

```ts
function stddev(
   arr, 
   sample?, 
   options?): number;
```

Standard deviation of array

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `arr` | `number`[] | `undefined` | Array of numbers |
| `sample` | `boolean` | `true` | If true, use sample variance (n-1) |
| `options?` | `Object` | `{}` | { naOmit?: boolean } |

#### Returns

`number`

Standard deviation

***

### quantile()

```ts
function quantile(
   arr, 
   p, 
   options?): number | number[];
```

Compute the quantile(s) of an array

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `arr` | `number`[] | Array of numbers |
| `p` | `number` \| `number`[] | Probability in [0, 1], or an array of probabilities |
| `options` | \{ `naOmit?`: `boolean`; `method?`: `string`; \} | Options |
| `options.naOmit?` | `boolean` | Omit non-finite values instead of throwing |
| `options.method?` | `string` | Interpolation method ('linear' or nearest) |

#### Returns

`number` \| `number`[]

Quantile value, or array of quantiles if p is an array

***

### median()

```ts
function median(arr, options?): number;
```

Compute the median of an array

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `arr` | `number`[] | Array of numbers |
| `options` | \{ `naOmit?`: `boolean`; `method?`: `string`; \} | Options |
| `options.naOmit?` | `boolean` | Omit non-finite values instead of throwing |
| `options.method?` | `string` | Interpolation method ('linear' or nearest) |

#### Returns

`number`

Median value, or NaN if empty

***

### percentile()

```ts
function percentile(
   arr, 
   value, 
   options?): number;
```

Compute the proportion of values less than or equal to a given value

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `arr` | `number`[] | Array of numbers |
| `value` | `number` | Threshold value |
| `options` | \{ `naOmit?`: `boolean`; \} | Options |
| `options.naOmit?` | `boolean` | Omit non-finite values instead of throwing |

#### Returns

`number`

Proportion in [0, 1], or NaN if empty

***

### summaryQuantiles()

```ts
function summaryQuantiles(
   arr, 
   probs?, 
   options?): Object;
```

Compute a set of quantiles keyed by probability

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `arr` | `number`[] | Array of numbers |
| `probs` | `number`[] | Probabilities in [0, 1] to compute |
| `options` | \{ `naOmit?`: `boolean`; `method?`: `string`; \} | Options |
| `options.naOmit?` | `boolean` | Omit non-finite values instead of throwing |
| `options.method?` | `string` | Interpolation method ('linear' or nearest) |

#### Returns

`Object`

Object mapping each probability to its quantile value

***

### min()

```ts
function min(arr, options?): number;
```

Compute minimum value of an array

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `arr` | `number`[] | Array of numbers |
| `options` | `Object` | Options { naOmit: boolean } |

#### Returns

`number`

Minimum value or NaN if empty

***

### max()

```ts
function max(arr, options?): number;
```

Compute maximum value of an array

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `arr` | `number`[] | Array of numbers |
| `options` | `Object` | Options { naOmit: boolean } |

#### Returns

`number`

Maximum value or NaN if empty

***

### extent()

```ts
function extent(arr, options?): [number, number];
```

Compute the extent (min and max) of an array

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `arr` | `number`[] | Array of numbers |
| `options` | `Object` | Options { naOmit: boolean } |

#### Returns

\[`number`, `number`\]

[min, max] extent or [NaN, NaN] if empty

#### Example

```ts
extent([3, 1, 4, 1, 5, 9]) // [1, 9]
extent([42]) // [42, 42]
extent([]) // [NaN, NaN]
```

***

### range()

```ts
function range(
   start, 
   stop, 
   step?): number[];
```

Generate a sequence of numbers

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `start` | `number` | `undefined` | Start value (inclusive) |
| `stop` | `number` | `undefined` | Stop value (inclusive) |
| `step` | `number` | `1` | Step size (default: 1) |

#### Returns

`number`[]

Array of evenly spaced numbers

#### Example

```ts
range(0, 10, 2) // [0, 2, 4, 6, 8, 10]
range(1, 5)     // [1, 2, 3, 4, 5]
range(1, 2, 0.5) // [1, 1.5, 2]
```
