---
layout: default
title: linalg
parent: Core Utilities
grand_parent: API Reference
permalink: /api/core/linalg
---
# linalg

## Classes

### SingularValueDecomposition

SVD with the decomposition-object interface of ml-matrix, for
least-squares solves and pseudoinverses reusing one factorization.

#### Constructors

##### Constructor

```ts
new SingularValueDecomposition(data): SingularValueDecomposition;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `number`[][] \| [`Matrix`](#matrix) | Input matrix (any shape) |

#### Accessors

##### leftSingularVectors

###### Get Signature

```ts
get leftSingularVectors(): Matrix;
```

###### Returns

[`Matrix`](#matrix)

##### rightSingularVectors

###### Get Signature

```ts
get rightSingularVectors(): Matrix;
```

###### Returns

[`Matrix`](#matrix)

##### diagonal

###### Get Signature

```ts
get diagonal(): number[];
```

###### Returns

`number`[]

#### Methods

##### solve()

```ts
solve(b): Matrix;
```

Minimum-norm least-squares solution of A x = b

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `b` | `number`[][] \| [`Matrix`](#matrix) | Right-hand side (column(s)) |

###### Returns

[`Matrix`](#matrix)

Solution x

##### inverse()

```ts
inverse(): Matrix;
```

Pseudoinverse from the computed factorization

###### Returns

[`Matrix`](#matrix)

Pseudoinverse

***

### Matrix

Dense matrix over nested row arrays (`m.data`), with the subset of
ml-matrix's API that ds uses; `add`, `sub`, `mul` and `div` change it in
place. `to2DArray()` gives plain arrays.

#### Constructors

##### Constructor

```ts
new Matrix(rowsOrData, columns?): Matrix;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `rowsOrData` | `number` \| `number`[][] \| [`Matrix`](#matrix) | Row count, nested array, or Matrix to copy |
| `columns?` | `number` | Column count when rowsOrData is a number |

#### Accessors

##### rows

###### Get Signature

```ts
get rows(): any;
```

###### Returns

`any`

##### columns

###### Get Signature

```ts
get columns(): any;
```

###### Returns

`any`

#### Methods

##### zeros()

```ts
static zeros(rows, columns): Matrix;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `rows` | `any` |
| `columns` | `any` |

###### Returns

[`Matrix`](#matrix)

##### ones()

```ts
static ones(rows, columns): Matrix;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `rows` | `any` |
| `columns` | `any` |

###### Returns

[`Matrix`](#matrix)

##### eye()

```ts
static eye(rows, columns?): Matrix;
```

###### Parameters

| Parameter | Type | Default value |
| ------ | ------ | ------ |
| `rows` | `any` | `undefined` |
| `columns` | `any` | `rows` |

###### Returns

[`Matrix`](#matrix)

##### diag()

```ts
static diag(values): Matrix;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `values` | `any` |

###### Returns

[`Matrix`](#matrix)

##### columnVector()

```ts
static columnVector(values): Matrix;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `values` | `any` |

###### Returns

[`Matrix`](#matrix)

##### rowVector()

```ts
static rowVector(values): Matrix;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `values` | `any` |

###### Returns

[`Matrix`](#matrix)

##### get()

```ts
get(i, j): any;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `i` | `any` |
| `j` | `any` |

###### Returns

`any`

##### set()

```ts
set(
   i, 
   j, 
   value): Matrix;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `i` | `any` |
| `j` | `any` |
| `value` | `any` |

###### Returns

[`Matrix`](#matrix)

##### getRow()

```ts
getRow(i): any;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `i` | `any` |

###### Returns

`any`

##### getColumn()

```ts
getColumn(j): any;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `j` | `any` |

###### Returns

`any`

##### setRow()

```ts
setRow(i, values): Matrix;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `i` | `any` |
| `values` | `any` |

###### Returns

[`Matrix`](#matrix)

##### setColumn()

```ts
setColumn(j, values): Matrix;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `j` | `any` |
| `values` | `any` |

###### Returns

[`Matrix`](#matrix)

##### to2DArray()

```ts
to2DArray(): any;
```

###### Returns

`any`

##### to1DArray()

```ts
to1DArray(): any;
```

###### Returns

`any`

##### clone()

```ts
clone(): Matrix;
```

###### Returns

[`Matrix`](#matrix)

##### mmul()

```ts
mmul(other): Matrix;
```

Matrix product; returns a new Matrix.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `other` | `number`[][] \| [`Matrix`](#matrix) | Right operand |

###### Returns

[`Matrix`](#matrix)

this * other

##### transpose()

```ts
transpose(): Matrix;
```

###### Returns

[`Matrix`](#matrix)

##### subMatrix()

```ts
subMatrix(
   startRow, 
   endRow, 
   startColumn, 
   endColumn): Matrix;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `startRow` | `any` |
| `endRow` | `any` |
| `startColumn` | `any` |
| `endColumn` | `any` |

###### Returns

[`Matrix`](#matrix)

##### add()

```ts
add(other): Matrix;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `other` | `any` |

###### Returns

[`Matrix`](#matrix)

##### sub()

```ts
sub(other): Matrix;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `other` | `any` |

###### Returns

[`Matrix`](#matrix)

##### mul()

```ts
mul(other): Matrix;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `other` | `any` |

###### Returns

[`Matrix`](#matrix)

##### div()

```ts
div(other): Matrix;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `other` | `any` |

###### Returns

[`Matrix`](#matrix)

##### mean()

```ts
mean(by?): number | number[];
```

Mean of all entries, or per-row/per-column means.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `by?` | `"column"` \| `"row"` | Aggregation axis |

###### Returns

`number` \| `number`[]

Grand mean, or one mean per row/column

##### max()

```ts
max(): number;
```

###### Returns

`number`

##### min()

```ts
min(): number;
```

###### Returns

`number`

## Functions

### toMatrix()

```ts
function toMatrix(data): Matrix;
```

Convert array-like structure to Matrix

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `number`[][] \| [`Matrix`](#matrix) | Input data |

#### Returns

[`Matrix`](#matrix)

Matrix object

***

### solveLeastSquares()

```ts
function solveLeastSquares(A, b): Matrix;
```

Solve least squares problem: minimize ||Ax - b||^2

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `A` | `number`[][] \| [`Matrix`](#matrix) | Design matrix |
| `b` | `number`[] \| `number`[][] \| [`Matrix`](#matrix) | Target vector/matrix |

#### Returns

[`Matrix`](#matrix)

Solution x

***

### covarianceMatrix()

```ts
function covarianceMatrix(data, center?): Matrix;
```

Compute covariance matrix

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `data` | `number`[][] \| [`Matrix`](#matrix) | `undefined` | Data matrix (rows = observations) |
| `center` | `boolean` | `true` | If true, center the data |

#### Returns

[`Matrix`](#matrix)

Covariance matrix

***

### svd()

```ts
function svd(data): Object;
```

Singular Value Decomposition (thin: U is m×k, V is n×k, k = min(m, n))

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `number`[][] \| [`Matrix`](#matrix) | Input matrix |

#### Returns

`Object`

{U, s, V} where data ≈ U * diag(s) * V'

***

### eig()

```ts
function eig(data): Object;
```

Eigenvalue decomposition of a symmetric matrix.
Eigenvalues are returned in descending order; eigenvectors are the
columns of `vectors`. Throws for non-symmetric input.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `number`[][] \| [`Matrix`](#matrix) | Symmetric square matrix |

#### Returns

`Object`

{values, vectors}

***

### eigGeneralized()

```ts
function eigGeneralized(A, B): Object;
```

Generalized symmetric eigendecomposition: solve A x = lambda B x for
symmetric A and symmetric positive (semi)definite B. Eigenvalues are
returned in descending order; eigenvectors are the columns of `vectors`.

When B is positive definite the vectors are B-orthonormal (x'Bx = 1), as
from scipy's eigh(A, B). When B is singular the problem is solved on
range(B) and the vectors have unit euclidean length instead; `definite`
reports which case applied.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `A` | `number`[][] \| [`Matrix`](#matrix) | Symmetric matrix |
| `B` | `number`[][] \| [`Matrix`](#matrix) | Symmetric positive (semi)definite matrix |

#### Returns

`Object`

{values, vectors, definite}

***

### symmetricInverseSqrt()

```ts
function symmetricInverseSqrt(data): Matrix;
```

Inverse square root of a symmetric positive semidefinite matrix: the
symmetric W with W A W = I on A's range, and 0 on its null space

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `number`[][] \| [`Matrix`](#matrix) | Symmetric positive semidefinite matrix |

#### Returns

[`Matrix`](#matrix)

Symmetric inverse square root

***

### mmul()

```ts
function mmul(A, B): Matrix;
```

Matrix multiplication

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `A` | `number`[][] \| [`Matrix`](#matrix) | First matrix |
| `B` | `number`[][] \| [`Matrix`](#matrix) | Second matrix |

#### Returns

[`Matrix`](#matrix)

A * B

***

### transpose()

```ts
function transpose(data): Matrix;
```

Matrix transpose

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `number`[][] \| [`Matrix`](#matrix) | Input matrix |

#### Returns

[`Matrix`](#matrix)

Transposed matrix

***

### inverse()

```ts
function inverse(data): Matrix;
```

Matrix inverse

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `number`[][] \| [`Matrix`](#matrix) | Square matrix |

#### Returns

[`Matrix`](#matrix)

Inverse matrix

***

### solve()

```ts
function solve(A, b): Matrix;
```

Solve the linear system Ax = b (square A); throws if singular

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `A` | `number`[][] \| [`Matrix`](#matrix) | Square matrix |
| `b` | `number`[][] \| [`Matrix`](#matrix) | Right-hand side (column(s)) |

#### Returns

[`Matrix`](#matrix)

Solution x

***

### cholesky()

```ts
function cholesky(data): Matrix;
```

Cholesky factorization of a symmetric positive definite matrix

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `number`[][] \| [`Matrix`](#matrix) | Symmetric positive definite matrix |

#### Returns

[`Matrix`](#matrix)

Lower triangular L with data = L * L'

#### Throws

When the matrix is not symmetric or not positive definite

***

### choleskySolve()

```ts
function choleskySolve(L, b): number[] | number[][];
```

Solve A x = b (or A X = B) from the Cholesky factor L of A, by forward then
back substitution. Passing every right-hand side at once is much cheaper
than one call per column when building an inverse.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `L` | `number`[][] \| [`Matrix`](#matrix) | Lower triangular factor |
| `b` | `number`[] \| `number`[][] | Right-hand side vector, or a matrix whose columns are right-hand sides |

#### Returns

`number`[] \| `number`[][]

Solution, matching b's shape

***

### pseudoInverse()

```ts
function pseudoInverse(data): Matrix;
```

Moore-Penrose pseudoinverse via SVD with a singular-value cutoff
scaled by the matrix size and largest singular value (numpy
convention), so near-zero singular values are zeroed instead of
inverted into garbage for nearly rank-deficient matrices.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `data` | `number`[][] \| [`Matrix`](#matrix) | Input matrix |

#### Returns

[`Matrix`](#matrix)

Pseudoinverse
