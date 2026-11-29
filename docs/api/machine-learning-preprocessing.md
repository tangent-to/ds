---
layout: default
title: preprocessing
parent: Machine Learning
grand_parent: API Reference
permalink: /api/machine-learning/preprocessing
---
# preprocessing

## Classes

### StandardScaler

Standardize features by removing mean and scaling to unit variance

#### Constructors

##### Constructor

```ts
new StandardScaler(): StandardScaler;
```

#### Methods

##### fit()

```ts
fit(X): StandardScaler;
```

Compute mean and standard deviation

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix or {data, columns} |

###### Returns

[`StandardScaler`](#standardscaler)

this

##### transform()

```ts
transform(X): Object | number[][];
```

Standardize features

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `number`[][] | Feature matrix or {data, columns} |

###### Returns

`Object` \| `number`[][]

Scaled features or {data, columns, X}

##### fitTransform()

```ts
fitTransform(X): number[][];
```

Fit and transform in one step

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Feature matrix |

###### Returns

`number`[][]

Scaled features

##### inverseTransform()

```ts
inverseTransform(X): number[][];
```

Inverse transform (unscale)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Scaled features |

###### Returns

`number`[][]

Original scale features

##### toJSON()

```ts
toJSON(): object;
```

Serialize the scaling statistics and optional table feature order.

###### Returns

`object`

###### \_\_class\_\_

```ts
__class__: string = 'StandardScaler';
```

###### means

```ts
means: any[];
```

###### stds

```ts
stds: any[];
```

###### columns

```ts
columns: any[] | null;
```

###### naOmit

```ts
naOmit: boolean;
```

##### fromJSON()

```ts
static fromJSON(state): StandardScaler;
```

Restore a fitted scaler from JSON.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `state` | `any` |

***

### MinMaxScaler

Scale features to a given range [min, max]

#### Constructors

##### Constructor

```ts
new MinMaxScaler(__namedParameters?): MinMaxScaler;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `__namedParameters` | \{ `featureRange?`: `number`[]; \} |
| `__namedParameters.featureRange?` | `number`[] |

#### Methods

##### fit()

```ts
fit(X): MinMaxScaler;
```

Compute min and max for scaling

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Feature matrix |

###### Returns

[`MinMaxScaler`](#minmaxscaler)

this

##### transform()

```ts
transform(X): number[][];
```

Scale features to range

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Feature matrix |

###### Returns

`number`[][]

Scaled features

##### fitTransform()

```ts
fitTransform(X): number[][];
```

Fit and transform in one step

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Feature matrix |

###### Returns

`number`[][]

Scaled features

##### inverseTransform()

```ts
inverseTransform(X): number[][];
```

Inverse transform

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Scaled features |

###### Returns

`number`[][]

Original scale features

***

### LabelEncoder

Encode target labels with value between 0 and n_classes-1

Classes are sorted as scikit-learn's `classes_`: numbers by value, strings
in code-point order (missing values, if any, last). Distinct from the
internal core/table.js LabelEncoder used by prepareX/prepareXY (persisted
with fitted models, same order); this one supports table descriptors.

#### Constructors

##### Constructor

```ts
new LabelEncoder(): LabelEncoder;
```

#### Methods

##### fit()

```ts
fit(y): LabelEncoder;
```

Fit label encoder

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `y` | `any`[] | Target labels |

###### Returns

[`LabelEncoder`](#labelencoder)

this

##### transform()

```ts
transform(y): number[];
```

Transform labels to indices

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `y` | `any`[] | Target labels |

###### Returns

`number`[]

Encoded labels

##### fitTransform()

```ts
fitTransform(y): number[];
```

Fit and transform in one step

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `y` | `any`[] | Target labels |

###### Returns

`number`[]

Encoded labels

##### inverseTransform()

```ts
inverseTransform(y): any[];
```

Transform indices back to original labels

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `y` | `number`[] | Encoded labels |

###### Returns

`any`[]

Original labels

***

### OneHotEncoder

Encode categorical features as one-hot numeric array

#### Constructors

##### Constructor

```ts
new OneHotEncoder(): OneHotEncoder;
```

#### Methods

##### fit()

```ts
fit(X): OneHotEncoder;
```

Fit encoder by discovering categories

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `Object` \| `any`[][] | Categorical features matrix or {data, columns} |

###### Returns

[`OneHotEncoder`](#onehotencoder)

this

##### transform()

```ts
transform(X): number[][];
```

Transform to one-hot encoding

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[][] | Categorical features |

###### Returns

`number`[][]

One-hot encoded features

##### fitTransform()

```ts
fitTransform(X): number[][];
```

Fit and transform in one step

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `any`[][] | Categorical features |

###### Returns

`number`[][]

One-hot encoded features

##### getFeatureNames()

```ts
getFeatureNames(): string[];
```

Get feature names after one-hot encoding

###### Returns

`string`[]

Feature names

***

### PolynomialFeatures

Generate polynomial and interaction features

#### Constructors

##### Constructor

```ts
new PolynomialFeatures(__namedParameters?): PolynomialFeatures;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `__namedParameters` | \{ `degree?`: `number`; `includeBias?`: `boolean`; \} |
| `__namedParameters.degree?` | `number` |
| `__namedParameters.includeBias?` | `boolean` |

#### Methods

##### fit()

```ts
fit(X): PolynomialFeatures;
```

Fit by determining input/output dimensions

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Feature matrix |

###### Returns

[`PolynomialFeatures`](#polynomialfeatures)

this

##### transform()

```ts
transform(X): number[][];
```

Transform to polynomial features

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Feature matrix |

###### Returns

`number`[][]

Polynomial features

##### fitTransform()

```ts
fitTransform(X): number[][];
```

Fit and transform in one step

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Feature matrix |

###### Returns

`number`[][]

Polynomial features

## Variables

### preprocessCategorical

```ts
const preprocessCategorical: (options) => Object = preprocess;
```

Declarative preprocessing pipeline for tabular data
Handles numeric parsing, data validation, and categorical encoding in one step

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `data`: `Object` \| `any`[]; `parseNumeric?`: `string`[]; `validCategories?`: `Object`; `labelEncode?`: `Object`[]; `oneHotEncode?`: `Object`[]; `verbose?`: `boolean`; \} | - |
| `options.data` | `Object` \| `any`[] | Input data (array of objects or Arquero table) |
| `options.parseNumeric?` | `string`[] | Column names to convert from string to numeric |
| `options.validCategories?` | `Object` | Validation rules for categorical columns (removes invalid rows) |
| `options.labelEncode?` | `Object`[] | Columns to label encode: [{ column, outputColumn?, categories? }] |
| `options.oneHotEncode?` | `Object`[] | Columns to one-hot encode: [{ columns, dropFirst?, prefix? }] |
| `options.verbose?` | `boolean` | Print preprocessing info |

#### Returns

`Object`

{ data, info: { parsed, cleaned, labelEncoders, oneHotInfo } }

## Functions

### parseNumeric()

```ts
function parseNumeric(options): Object[];
```

Convert string columns to numeric
Useful when CSV parsers incorrectly infer column types

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `data`: `Object` \| `any`[]; `columns`: `string`[]; \} | - |
| `options.data` | `Object` \| `any`[] | Input data |
| `options.columns` | `string`[] | Column names to convert |

#### Returns

`Object`[]

Data with converted columns

***

### cleanCategorical()

```ts
function cleanCategorical(options): Object;
```

Clean and validate categorical columns
Removes rows with invalid categories

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `data`: `Object` \| `any`[]; `validCategories`: `Object`; \} | - |
| `options.data` | `Object` \| `any`[] | Input data |
| `options.validCategories` | `Object` | Map of column names to arrays of valid values |

#### Returns

`Object`

{ data: cleaned data, removed: count of removed rows }

***

### labelEncode()

```ts
function labelEncode(options): Object;
```

Label encode a categorical column
Maps categories to integers (0, 1, 2, ...)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `data`: `Object` \| `any`[]; `column`: `string`; `outputColumn?`: `string`; `keepOriginal?`: `boolean`; `categories?`: `any`[]; \} | - |
| `options.data` | `Object` \| `any`[] | Input data |
| `options.column` | `string` | Column to encode |
| `options.outputColumn?` | `string` | Name for encoded column (default: column + '_idx') |
| `options.keepOriginal?` | `boolean` | Keep original column |
| `options.categories?` | `any`[] | Predefined category order (optional) |

#### Returns

`Object`

{ data, encoder, outputColumn }

***

### preprocess()

```ts
function preprocess(options): Object;
```

Declarative preprocessing pipeline for tabular data
Handles numeric parsing, data validation, and categorical encoding in one step

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `data`: `Object` \| `any`[]; `parseNumeric?`: `string`[]; `validCategories?`: `Object`; `labelEncode?`: `Object`[]; `oneHotEncode?`: `Object`[]; `verbose?`: `boolean`; \} | - |
| `options.data` | `Object` \| `any`[] | Input data (array of objects or Arquero table) |
| `options.parseNumeric?` | `string`[] | Column names to convert from string to numeric |
| `options.validCategories?` | `Object` | Validation rules for categorical columns (removes invalid rows) |
| `options.labelEncode?` | `Object`[] | Columns to label encode: [{ column, outputColumn?, categories? }] |
| `options.oneHotEncode?` | `Object`[] | Columns to one-hot encode: [{ columns, dropFirst?, prefix? }] |
| `options.verbose?` | `boolean` | Print preprocessing info |

#### Returns

`Object`

{ data, info: { parsed, cleaned, labelEncoders, oneHotInfo } }

***

### fitPreprocessor()

```ts
function fitPreprocessor(options): Object;
```

Fit a preprocessing pipeline and store the transformers
Use this on training data, then apply the same transformers to test data

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | `Object` | Same as preprocessCategorical |

#### Returns

`Object`

{ data, pipeline: reusable pipeline object }

***

### transformWithPipeline()

```ts
function transformWithPipeline(options): Object;
```

Transform new data using a fitted preprocessing pipeline

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `data`: `Object` \| `any`[]; `pipeline`: `Object`; `verbose?`: `boolean`; \} | - |
| `options.data` | `Object` \| `any`[] | New data to transform |
| `options.pipeline` | `Object` | Pipeline from fitPreprocessor |
| `options.verbose?` | `boolean` | Print info |

#### Returns

`Object`

{ data }

## References

### trainTestSplit

Re-exports [trainTestSplit](/api/machine-learning/validation#traintestsplit)
