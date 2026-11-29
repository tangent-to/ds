---
layout: default
title: Core Utilities
parent: API Reference
nav_order: 5
has_children: true
permalink: /api/core
---
# core

## Namespaces

- [linalg](/api/core/linalg)
- [math](/api/core/math)
- [optimize](/api/core/optimize)
- [persistence](/api/core/persistence)
- [spatial](/api/core/spatial)
- [table](/api/core/table)

## Functions

### parseFormula()

```ts
function parseFormula(formula, _data?): Object;
```

Parse an R-style formula string

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `formula` | `string` | `undefined` | Formula string like 'y ~ x1 + x2' |
| `_data` | `null` | `null` | - |

#### Returns

`Object`

Parsed formula specification

***

### applyFormula()

```ts
function applyFormula(
   formula, 
   data, 
   options?): Object;
```

Apply formula to data to extract design matrix and response

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `formula` | `string` | Formula string |
| `data` | `Object`[] | Data array |
| `options` | `Object` | Additional options |

#### Returns

`Object`

{X, y, groups, columnNames}
