---
layout: default
title: table
parent: Core Utilities
grand_parent: API Reference
permalink: /api/core/table
---
# table

## Classes

### LabelEncoder

Simple Label Encoder for categorical labels -> integers

Note: this is the internal encoder used by prepareX/prepareXY and
persisted with fitted models. Its classes are sorted as `sortedLabels`
(scikit-learn's `classes_`, R's factor levels), so class `k` is the k-th
label in that order. The user-facing ml.preprocessing.LabelEncoder is a
separate class (table-descriptor support).

handleUnknown controls what transform() does with categories not seen
during fit: 'error' (default) throws, 'ignore' maps them to NaN, and
'extend' registers them as new classes, after the fitted ones (legacy
behaviour; unsafe at predict time because indices grow past the fitted
class set).

#### Constructors

##### Constructor

```ts
new LabelEncoder(__namedParameters?): LabelEncoder;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `__namedParameters` | \{ `handleUnknown?`: `string`; \} |
| `__namedParameters.handleUnknown?` | `string` |

#### Methods

##### fit()

```ts
fit(values?): LabelEncoder;
```

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `values` | `any`[] | `[]` |

###### Returns

[`LabelEncoder`](#labelencoder)

##### transform()

```ts
transform(values?): any[];
```

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `values` | `any`[] | `[]` |

###### Returns

`any`[]

##### fitTransform()

```ts
fitTransform(values?): any[];
```

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `values` | `any`[] | `[]` |

###### Returns

`any`[]

##### inverseTransform()

```ts
inverseTransform(indices?): any[];
```

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `indices` | `any`[] | `[]` |

###### Returns

`any`[]

##### toJSON()

```ts
toJSON(): object;
```

###### Returns

`object`

###### \_\_class\_\_

```ts
__class__: string = 'LabelEncoder';
```

###### classes

```ts
classes: any[];
```

###### handleUnknown

```ts
handleUnknown: string;
```

##### fromJSON()

```ts
static fromJSON(obj?): LabelEncoder;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `obj` | \{ \} |

***

### OneHotEncoder

Simple OneHotEncoder for a single categorical column
Note: this encoder returns an array of arrays (one-hot vectors)

#### Constructors

##### Constructor

```ts
new OneHotEncoder(__namedParameters?): OneHotEncoder;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `__namedParameters` | \{ `handleUnknown?`: `string`; \} |
| `__namedParameters.handleUnknown?` | `string` |

#### Methods

##### fit()

```ts
fit(values?): OneHotEncoder;
```

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `values` | `any`[] | `[]` |

###### Returns

[`OneHotEncoder`](#onehotencoder)

##### transform()

```ts
transform(values?): any[][];
```

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `values` | `any`[] | `[]` |

###### Returns

`any`[][]

##### fitTransform()

```ts
fitTransform(valuesOrOptions?): Object[];
```

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `valuesOrOptions` | `any`[] | `[]` |

###### Returns

`Object`[]

##### getFeatureNames()

```ts
getFeatureNames(prefix?): string[];
```

Get all feature names for declarative API

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `prefix` | `string` | `''` |

###### Returns

`string`[]

All feature names across all columns

##### toJSON()

```ts
toJSON(): object;
```

###### Returns

`object`

###### \_\_class\_\_

```ts
__class__: string = 'OneHotEncoder';
```

###### categories

```ts
categories: any[];
```

##### fromJSON()

```ts
static fromJSON(obj?): OneHotEncoder;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `obj` | \{ \} |

###### Returns

[`OneHotEncoder`](#onehotencoder)

## Functions

### normalizeNaOmit()

```ts
function normalizeNaOmit(options?): boolean;
```

Normalize naOmit/omit_missing parameter names
Accepts both R-style (naOmit) and Python-style (omit_missing)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | `Object` | Options object that may contain naOmit or omit_missing |

#### Returns

`boolean`

The normalized boolean value (defaults to true)

***

### normalize()

```ts
function normalize(data): Object[];
```

Normalize input to array of objects

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `Object` \| `Object`[] | Input data |

#### Returns

`Object`[]

Array of row objects

***

### toMatrix()

```ts
function toMatrix(data, columns): Matrix;
```

Convert table data to matrix

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `Object` \| `Object`[] | Input data |
| `columns` | `string`[] | Column names to extract |

#### Returns

[`Matrix`](/api/core/linalg#matrix)

Matrix with selected columns

***

### toVector()

```ts
function toVector(data, column): number[];
```

Convert table column to vector

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `Object` \| `Object`[] | Input data |
| `column` | `string` | Column name |

#### Returns

`number`[]

1D array

***

### toColumns()

```ts
function toColumns(data, columns): Object;
```

Extract multiple columns as arrays

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `Object` \| `Object`[] | Input data |
| `columns` | `string`[] | Column names |

#### Returns

`Object`

Object with column names as keys and arrays as values

***

### getColumns()

```ts
function getColumns(data): string[];
```

Get column names from data

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `Object` \| `Object`[] | Input data |

#### Returns

`string`[]

Column names

***

### filter()

```ts
function filter(data, predicate): Object[];
```

Filter rows based on predicate

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `Object` \| `Object`[] | Input data |
| `predicate` | `Function` | Filter function |

#### Returns

`Object`[]

Filtered rows

***

### select()

```ts
function select(data, columns): Object[];
```

Select specific columns

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `Object` \| `Object`[] | Input data |
| `columns` | `string`[] | Columns to select |

#### Returns

`Object`[]

Rows with selected columns

***

### applyColumns()

```ts
function applyColumns(
   rows, 
   columns, 
   matrix, 
   options?): Object[];
```

Apply a matrix of values to specific columns on each row.
Useful for re-attaching transformed feature matrices to table rows.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `rows` | `Object`[] | Source rows (will be copied unless copy=false) |
| `columns` | `string`[] | Column names corresponding to matrix columns |
| `matrix` | `number`[][] | Values to assign per row/column |
| `options` | `Object` | { copy: true } to control cloning behaviour |

#### Returns

`Object`[]

Rows with columns assigned

***

### sortedLabels()

```ts
function sortedLabels(values?): any[];
```

Distinct labels in sorted order, as scikit-learn's `classes_` and the factor
levels of ds's formulas: numbers by value, booleans false then true, strings
(and mixed labels, by their text) in code-point order. Missing values
(null, undefined, NaN) are left out.

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `values` | `any`[] | `[]` | - |

#### Returns

`any`[]

The distinct labels, sorted

***

### prepareX()

```ts
function prepareX(__namedParameters?): object;
```

Prepare feature matrix X from table-like data.
Supports optional categorical encoding:
  prepareX({ columns, data, naOmit = true, encode = null, encoders = null })

encode can be:
  - null/false: no encoding (default)
  - true: auto-label encode any non-numeric columns
  - { colName: 'label' | 'onehot' } mapping per-column
encoders allows you to reuse previously fitted encoders per column.

Returns:
  { X, columns, n, rows, encoders } where encoders is a mapping of column->encoder used

#### Parameters

| Parameter | Type |
| ------ | ------ |
| `__namedParameters` | \{ `encode?`: `null`; `encoders?`: `null`; \} |
| `__namedParameters.encode?` | `null` |
| `__namedParameters.encoders?` | `null` |

#### Returns

`object`

##### X

```ts
X: any[][];
```

##### columns

```ts
columns: any[] = finalColumnNames;
```

##### n

```ts
n: number = X.length;
```

##### rows

```ts
rows: any[] = preFiltered;
```

##### validIndices

```ts
validIndices: any[];
```

##### sourceLength

```ts
sourceLength: number = rows.length;
```

##### encoders

```ts
encoders: object = resolvedEncoders;
```

***

### attachSourceRows()

```ts
function attachSourceRows(model, prepared): Object;
```

Attach naOmit alignment metadata to a fitted model as non-enumerable
properties, so plot helpers can realign external per-row values (colorBy,
labels) to the rows that survived missing-value filtering.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model` | `Object` | Fitted model to annotate |
| `prepared` | `Object` | A prepareX() result ({ rows, validIndices, sourceLength }) |

#### Returns

`Object`

The same model

***

### oneHotEncodeTable()

```ts
function oneHotEncodeTable(options?): Object;
```

Utility to one-hot encode columns in a table-like object.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options` | \{ `data`: `Object` \| `any`[]; `columns`: `string` \| `string`[]; `dropFirst?`: `boolean`; `keepOriginal?`: `boolean`; `prefix?`: `boolean`; `handleUnknown?`: `string`; \} | - |
| `options.data` | `Object` \| `any`[] | Array of row objects or table-like input |
| `options.columns` | `string` \| `string`[] | Column or columns to encode |
| `options.dropFirst?` | `boolean` | Drop first dummy (gives D-1 columns) |
| `options.keepOriginal?` | `boolean` | Keep the original categorical column |
| `options.prefix?` | `boolean` | Prefix generated column names with original column name |
| `options.handleUnknown?` | `string` | Behaviour for unseen categories |

#### Returns

`Object`

{ data, dummyInfo }

***

### prepareXY()

```ts
function prepareXY(__namedParameters?): object;
```

Prepare feature matrix X and response vector y from table-like data.
Supports categorical encoding for X and y via `encode` option:
  prepareXY({ X, y, data, naOmit = true, encode = null, encoders = null })

encode semantics same as prepareX. For y, only 'label' encoding is supported
(maps categories to integer class labels). Supply `encoders` to reuse previously
fitted encoders (e.g., from a training split) and keep label IDs consistent.

Returns:
  { X, y, columnsX, n, rows, encoders } where encoders may include encoders.y

#### Parameters

| Parameter | Type |
| ------ | ------ |
| `__namedParameters` | \{ `encode?`: `null`; `encoders?`: `null`; \} |
| `__namedParameters.encode?` | `null` |
| `__namedParameters.encoders?` | `null` |

#### Returns

`object`

##### X

```ts
X: any[][] = xPrep.X;
```

##### y

```ts
y: any[] = yvec;
```

##### columnsX

```ts
columnsX: any[] = xPrep.columns;
```

##### n

```ts
n: number = xPrep.n;
```

##### rows

```ts
rows: any[] = preFiltered;
```

##### validIndices

```ts
validIndices: any[];
```

##### sourceLength

```ts
sourceLength: number = rows.length;
```

##### encoders

```ts
encoders: object = encodersOut;
```
