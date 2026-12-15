---
layout: default
title: Statistics
parent: API Reference
nav_order: 1
has_children: true
permalink: /api/statistics
---
# stats

## Classes

### GLM

Generalized linear model, with optional random effects, fitted as R's
`glm()`, lme4's `lmer()`/`glmer()` or `nnet::multinom()`.

Data: `fit(X, y)` with numeric arrays, or a table (an array of row objects,
or an Arquero table) with an R formula, `fit('y ~ x1 + x2', rows)`, or with
column names, `fit({ X: ['x1', 'x2'], y: 'y', data: rows })`.

Formulas: `+`, `:`, `*`, `0 +` or `- 1`, `log(x)`, `I(x^2)`, `poly(x, 3)`.
String and boolean columns, `factor(x)` and `C(x)` are factors coded as R's
`model.matrix` (treatment contrasts, first level in code-point order as
reference; columns named as R's, `speciesGentoo`). Random effects in lme4
syntax: `(1 | g)`, `(x | g)`, `(0 + x | g)`, `(x || g)`, `(1 | a/b)`. Rows
missing a formula variable are dropped, as R's `na.omit`.

Mixed models: gaussian (identity link) as `lmer` (REML unless
`REML: false`), binomial and poisson as `glmer` (Laplace); other families
are refused.

After `fit`: `coefficients`, `logLik`, `aic`, `bic` (R's `logLik()`,
`AIC()`, `BIC()`), `summary()`, `confint()`, `pvalues()`, `predict()`,
`score()`. The whole fit is `glm._model`: `coefficients`,
`standardErrors`, `logLikelihood`, `aic`, `bic` and `df`, `deviance`,
`nullDeviance`, `dispersion`, `dfResidual`, `fitted`, `residuals`, `n`;
one-vs-rest fits keep one GLM per class in `glm._models`; mixed models:
`fixedEffects`, `varianceComponents`
(`{ group, name, variance, sd }`), `ranef` (`{ group, names, levels,
values }`), `sigma`, `REMLcriterion`, `singular`.

Inherited from `Estimator`: `load()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `transform()`.

#### Example

```ts
const glm = new stats.GLM({ family: 'binomial' });
glm.fit('male ~ mass', rows);   // rows: [{ male: true, mass: 3750 }, ...]
glm.coefficients;               // [-6.33, 0.00147]: (Intercept), mass
glm.summary();                  // R-style text: estimates, SEs, z values, p-values, AIC, BIC
glm.aic;                        // as R's AIC(glm(male ~ mass, binomial))
glm.predict({ data: rows });    // P(male), NaN where mass is missing
```

#### Extends

- `Estimator`

#### Constructors

##### Constructor

```ts
new GLM(params?): GLM;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `params?` | \{ `family?`: \| `"gaussian"` \| `"binomial"` \| `"poisson"` \| `"gamma"` \| `"inverse_gaussian"` \| `"negative_binomial"`; `link?`: \| `"identity"` \| `"log"` \| `"logit"` \| `"probit"` \| `"inverse"` \| `"inverse_squared"` \| `"sqrt"`; `multiclass?`: `"ovr"` \| `"multinomial"` \| `null`; `randomEffects?`: `Object`; `intercept?`: `boolean`; `maxIter?`: `number`; `tol?`: `number`; `regularization?`: \{ `alpha`: `number`; `l1_ratio?`: `number`; \}; `dispersion?`: `number` \| `"estimate"` \| `"fixed"`; `theta?`: `number`; `REML?`: `boolean`; `alpha?`: `number`; `compress?`: `boolean`; `keepFittedValues?`: `boolean`; `warnOnNoConvergence?`: `boolean`; `warnLargeDataset?`: `boolean`; \} | - |
| `params.family?` | \| `"gaussian"` \| `"binomial"` \| `"poisson"` \| `"gamma"` \| `"inverse_gaussian"` \| `"negative_binomial"` | - |
| `params.link?` | \| `"identity"` \| `"log"` \| `"logit"` \| `"probit"` \| `"inverse"` \| `"inverse_squared"` \| `"sqrt"` | Defaults to the family's canonical link (identity, logit, log, inverse, inverse_squared, log) |
| `params.multiclass?` | `"ovr"` \| `"multinomial"` \| `null` | Binomial family, response of three or more classes: one multinomial logit as `nnet::multinom` (first class the reference), or one-vs-rest models (`'ovr'`: R's `glm(binomial)` on each class's indicator, normalized to sum to one in `predict`) |
| `params.randomEffects?` | `Object` | Random effects for array fits: `{ intercept: groups, slopes: { name: { groups, values } } }`, each an independent term. With a formula, write them in the formula instead |
| `params.intercept?` | `boolean` | Include an intercept |
| `params.maxIter?` | `number` | Maximum IRLS iterations (mixed models: Newton steps of the final optimization) |
| `params.tol?` | `number` | Convergence tolerance; 1e-8, or 1e-6 with `randomEffects` |
| `params.regularization?` | \{ `alpha`: `number`; `l1_ratio?`: `number`; \} | Ridge penalty `alpha` (intercept not penalized); `l1_ratio` must be 0, L1 is not implemented |
| `params.regularization.alpha?` | `number` | - |
| `params.regularization.l1_ratio?` | `number` | - |
| `params.dispersion?` | `number` \| `"estimate"` \| `"fixed"` | Estimated from Pearson residuals (1 for binomial and poisson), fixed at 1, or a given value |
| `params.theta?` | `number` | Negative binomial theta |
| `params.REML?` | `boolean` | Gaussian mixed models: REML (the default, as lmer) or ML (`false`) |
| `params.alpha?` | `number` | Significance level of the confidence intervals in `summary` and `confint` |
| `params.compress?` | `boolean` | Shrink the stored fit to save memory |
| `params.keepFittedValues?` | `boolean` | Keep fitted values and residuals |
| `params.warnOnNoConvergence?` | `boolean` | `console.warn` when the fit does not converge |
| `params.warnLargeDataset?` | `boolean` | Column-name fits: `console.warn` for over 10,000 rows in a browser, or many predictors |

#### Accessors

##### coefficients

###### Get Signature

```ts
get coefficients(): any;
```

Fitted coefficients, intercept first (mixed models: the fixed effects);
multinomial: one row per non-reference class. `null` before `fit`.

###### Returns

`any`

##### logLik

###### Get Signature

```ts
get logLik(): number | null;
```

Log-likelihood at the fit, as R's `logLik()`: of `glm()` (the families
with an estimated dispersion count it among the `df`), `lmer()` (REML
unless `REML: false`), `glmer()` or `nnet::multinom()`. `null` before
`fit` and for one-vs-rest fits (one model per class: see their summaries).

###### Returns

`number` \| `null`

##### aic

###### Get Signature

```ts
get aic(): number | null;
```

Akaike information criterion, as R's `AIC()`: `-2 logLik + 2 df`.
`null` before `fit` and for one-vs-rest fits.

###### Returns

`number` \| `null`

##### bic

###### Get Signature

```ts
get bic(): number | null;
```

Bayesian information criterion, as R's `BIC()`: `-2 logLik + log(n) df`,
n the rows with nonzero weight. `null` before `fit` and for one-vs-rest fits.

###### Returns

`number` \| `null`

##### intercept

###### Get Signature

```ts
get intercept(): boolean;
```

Whether the model has an intercept (the `intercept` option).

###### Returns

`boolean`

#### Methods

##### fit()

###### Call Signature

```ts
fit(
   formula, 
   data, 
   options?): GLM;
```

Fit the model.

- `fit('y ~ x1 + x2', data, { weights, offset })`: R formula on a table
- `fit({ formula, data, weights, offset })`: the same
- `fit({ X: ['x1', 'x2'], y: 'y', data, groups, weights, offset })`: column
  names; `groups` is a column of random intercepts; `y` an array of
  columns fits one model per column
- `fit(X, y, weights, offset)`: arrays, a numeric matrix and a response
  of numbers or labels

`weights` and `offset` are column names or arrays (binomial weights are
trials). Factor levels are kept for `predict`; a new level there is an
error. However given, a binomial response of strings is a factor whose
first level (sorted, as R's) is failure (0); booleans are false 0, true 1;
with `multiclass` and three or more classes, the classes in sorted order,
the first the multinomial reference.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `formula` | `string` | R formula, `'y ~ x1 + x2 + (1 | g)'` |
| `data` | \| `Object`[] \| \{ `objects`: () => `Object`[]; \} | Array of row objects, or an Arquero table |
| `options?` | \{ `weights?`: `string` \| `number`[]; `offset?`: `string` \| `number`[]; \} | - |
| `options.weights?` | `string` \| `number`[] | - |
| `options.offset?` | `string` \| `number`[] | - |

###### Returns

[`GLM`](#glm)

###### Call Signature

```ts
fit(spec): GLM;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `spec` | \{ `formula?`: `string`; `X?`: `string`[]; `y?`: `string` \| `string`[]; `data`: \| `Object`[] \| \{ `objects`: () => `Object`[]; \}; `groups?`: `string`; `weights?`: `string` \| `number`[]; `offset?`: `string` \| `number`[]; \} | - |
| `spec.formula?` | `string` | - |
| `spec.X?` | `string`[] | - |
| `spec.y?` | `string` \| `string`[] | - |
| `spec.data` | \| `Object`[] \| \{ `objects`: () => `Object`[]; \} | - |
| `spec.groups?` | `string` | - |
| `spec.weights?` | `string` \| `number`[] | - |
| `spec.offset?` | `string` \| `number`[] | - |

###### Returns

[`GLM`](#glm)

###### Call Signature

```ts
fit(
   X, 
   y, 
   weights?, 
   offset?): GLM;
```

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | `number`[][] | Predictors, one row per observation (no intercept column) |
| `y` | `number`[] \| `string`[] \| `boolean`[] | Response: numbers, or labels (binomial) |
| `weights?` | `number`[] | - |
| `offset?` | `number`[] | - |

###### Returns

[`GLM`](#glm)

##### predict()

```ts
predict(X, options?): any[];
```

Predict for new data: one value per input row, `NaN` where a predictor is
missing (`{ data, naOmit: true }` drops those rows instead).

After a formula or column-name fit, pass the table as `{ data }`; after an
array fit, a numeric matrix. A mixed model uses the random effects when
the table has the grouping columns (unknown levels get zero), else
predicts at the population level.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `X` | \| `number`[][] \| \{ `data`: \| `Object`[] \| \{ `objects`: () => `Object`[]; \}; `X?`: `string`[]; `offset?`: `string` \| `number`[]; `naOmit?`: `boolean`; \} | - |
| `options?` | \{ `type?`: `"response"` \| `"link"` \| `"class"` \| `"proba"`; `interval?`: `boolean` \| `"confidence"` \| `"prediction"`; `level?`: `number`; `allowNewGroups?`: `boolean`; `random?`: `boolean`; \} | - |
| `options.type?` | `"response"` \| `"link"` \| `"class"` \| `"proba"` | Mean (probability for binomial), linear predictor, or for multiclass models the class label (their default) or `{ class: probability }` objects |
| `options.interval?` | `boolean` \| `"confidence"` \| `"prediction"` | Fixed-effects single-response GLM: return `{ fit, lower, upper }`. `true` or `'confidence'`: Wald intervals for the mean; gaussian identity with an estimated dispersion as R's `predict.lm(interval = 'confidence')` (t on the residual df), other fits with normal quantiles on the link scale from R's `predict.glm(se.fit = TRUE)` standard errors, mapped through the inverse link. `'prediction'`: gaussian identity only, as `predict.lm(interval = 'prediction')`, new rows at weight 1 |
| `options.level?` | `number` | Confidence level of `interval` |
| `options.allowNewGroups?` | `boolean` | Mixed models: zero random effect for an unknown group, else throw |
| `options.random?` | `boolean` | Mixed models: `false` predicts at the population level |

###### Returns

`any`[]

Numbers, `{ fit, lower, upper }`, class labels or probability objects

##### summary()

```ts
summary(options?): string;
```

The fit as text, laid out as R's `summary()`: coefficients with standard
errors, test statistics, p-values and confidence intervals, deviance,
AIC, BIC; mixed models as lme4's (random-effect variances, REML
criterion, logLik): `lmer` fits with t values and no p-values, `glmer`
fits with z values and Wald p-values (`Pr(>|z|)`).

As R's `summary.glm`, the tests are t tests on the residual df where the
dispersion is estimated (gaussian, gamma, inverse gaussian, negative
binomial) and z tests where it is fixed (binomial, poisson, or the
`dispersion` option set). The interval column is Wald with the same
distribution, so it excludes zero exactly when p < alpha, and its header
names it: `95% CI (t, 57 df)` (for a gaussian identity fit, R's
`confint()` of the same model fitted by `lm()`) or `95% CI (z)` (R's
`confint.default()`). `confint()` always gives `confint.default()`, normal
quantiles. Mixed models: `confint()`, `95% CI (z)`, as lme4's
`confint(method = 'Wald')`.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options?` | \{ `alpha?`: `number`; \} | - |
| `options.alpha?` | `number` | Significance level of the intervals; defaults to the `alpha` option |

###### Returns

`string`

##### confint()

```ts
confint(alpha?): object[];
```

Wald confidence intervals of the coefficients with normal quantiles,
for every family: R's `confint.default()` (mixed models: lme4's
`confint(method = 'Wald')`). Not R's `confint()` of a glm, which profiles
the likelihood (MASS), nor of an lm, which uses t quantiles. Where the
dispersion is estimated, `summary()`'s interval column uses t quantiles
on the residual df instead, so the two differ there.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `alpha?` | `number` \| `null` | `null` | Significance level; defaults to the `alpha` option (0.05) |

###### Returns

`object`[]

One per coefficient

##### pvalues()

```ts
pvalues(): number[];
```

Two-sided p-values of the coefficients, as the last column of R's
`summary.glm`: t tests on the residual df where the dispersion is
estimated, z tests where it is fixed. Mixed models: Wald z tests, as
lme4's `summary()` of a `glmer` fit; for `lmer` fits lme4 gives none, and
these treat the t values as normal (interpret with caution).

###### Returns

`number`[]

P-values for each coefficient

##### influence()

```ts
influence(): object;
```

Influence of each row of a fixed-effects single-response fit, as R's
`influence()` of a glm and the panel 5 of `plot.lm`: `hat`, the leverages
`W_i x_i' (X'WX)^-1 x_i` of the final IRLS weights (R's `hatvalues()`);
`rstandard`, deviance residuals over `sqrt(phi (1 - h))` (R's
`rstandard()`); `rstandardPearson`, the same from the Pearson residuals
(`rstandard(type = 'pearson')`); `cooksDistance`,
`(r_P / (1 - h))^2 h / (phi p)` (R's `cooks.distance()`), with `phi` the
dispersion and `p` the number of coefficients. A ridge penalty is left
out of `X'WX`. Needs `keepFittedValues` (the default).

###### Returns

`object`

One value per row of the fit

###### hat

```ts
hat: number[];
```

###### rstandard

```ts
rstandard: number[];
```

###### rstandardPearson

```ts
rstandardPearson: number[];
```

###### cooksDistance

```ts
cooksDistance: number[];
```

##### score()

```ts
score(
   yTrue, 
   yPred?, ...
   args): number;
```

R² for the continuous families, accuracy (0.5 threshold) for binomial
and multiclass: `score({ data })` on a table, or `score(yTrue, yPred)`.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `yTrue` | `any` | Table `{ data }`, or observed values |
| `yPred?` | `any` | Predictions, with observed values |
| ...`args?` | `any`[] | - |

###### Returns

`number`

##### toJSON()

```ts
toJSON(): Object;
```

The fitted model as a plain object, for `JSON.stringify`; `GLM.fromJSON` restores it.

###### Returns

`Object`

##### fromJSON()

```ts
static fromJSON(obj): GLM;
```

A GLM from `toJSON()`'s object.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `obj` | `Object` | - |

***

### OneSampleTTest

One-sample t-test of a mean against `mu`, as R's `t.test(x, mu = mu)`.

Options go to the constructor or to `fit`: `mu` (0), `alternative`
(`'two-sided'`, `'less'`, `'greater'`), `omit_missing` (true). After `fit`,
`test.result` (also `test.summary()`) is `{ statistic, pValue, df, mean, se,
alternative }`.

Inherited from `StatisticalTest`: `fromJSON()`, `load()`, `summary()`, `toJSON()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`, `transform()`.

#### Extends

- `StatisticalTest`

#### Methods

##### fit()

```ts
fit(sample, opts?): OneSampleTTest;
```

Run the test on an array, or on a table column: `fit({ data, column })`.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `sample` | `Object` \| `number`[] | - |
| `opts?` | \{ `mu?`: `number`; `alternative?`: `"two-sided"` \| `"less"` \| `"greater"`; `omit_missing?`: `boolean`; \} | - |
| `opts.mu?` | `number` | - |
| `opts.alternative?` | `"two-sided"` \| `"less"` \| `"greater"` | - |
| `opts.omit_missing?` | `boolean` | - |

***

### TwoSampleTTest

Two-sample Student t-test with pooled (equal) variances, as R's
`t.test(x, y, var.equal = TRUE)`.

Options: `alternative` (`'two-sided'`, `'less'`, `'greater'`),
`omit_missing` (true). After `fit`, `test.result` (also `test.summary()`)
is `{ statistic, pValue, df, mean1, mean2, pooledSE, alternative }`, and
`groupNames` (the levels of `mean1` and `mean2`) after a table fit.

Inherited from `StatisticalTest`: `fromJSON()`, `load()`, `summary()`, `toJSON()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`, `transform()`.

#### Extends

- `StatisticalTest`

#### Methods

##### fit()

```ts
fit(
   sample1, 
   sample2?, 
   opts?): TwoSampleTTest;
```

Run the test on two arrays, or on a table with a two-level group column:
`fit({ data, groups: 'g', value: 'y' })` (groups in order of appearance,
the first is `mean1`; R's `t.test(y ~ g)` takes the first level of
`factor(g)`, sorted).

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `sample1` | `Object` \| `number`[] | `undefined` | - |
| `sample2?` | `number`[] \| `null` | `null` | - |
| `opts?` | \{ `alternative?`: `"two-sided"` \| `"less"` \| `"greater"`; `omit_missing?`: `boolean`; \} | `{}` | - |
| `opts.alternative?` | `"two-sided"` \| `"less"` \| `"greater"` | `undefined` | - |
| `opts.omit_missing?` | `boolean` | `undefined` | - |

***

### OneWayAnova

One-way ANOVA F test of equal group means.

After `fit`, `test.result` (also `test.summary()`) is `{ statistic, pValue,
dfBetween, dfWithin, MSbetween, MSwithin }`.

Inherited from `StatisticalTest`: `fromJSON()`, `load()`, `summary()`, `toJSON()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`, `transform()`.

#### Extends

- `StatisticalTest`

#### Methods

##### fit()

```ts
fit(groups, opts?): OneWayAnova;
```

Run the test on an array of groups, or a table: `fit({ data, groups: 'g', value: 'y' })`.

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `groups` | `Object` \| `number`[][] | - |
| `opts?` | \{ `omit_missing?`: `boolean`; \} | - |
| `opts.omit_missing?` | `boolean` | - |

***

### ChiSquareTest

Chi-square goodness-of-fit test of observed counts against expected counts.

After `fit`, `test.result` (also `test.summary()`) is `{ statistic, pValue, df }`
(df = number of categories - 1).

Inherited from `StatisticalTest`: `fromJSON()`, `load()`, `summary()`, `toJSON()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`, `transform()`.

#### Extends

- `StatisticalTest`

#### Methods

##### fit()

```ts
fit(
   observed, 
   expected?, 
   opts?): ChiSquareTest;
```

Run the test on two arrays of counts, or on two columns of a table:
`fit({ data, observed: 'obs', expected: 'exp' })`.

###### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `observed` | `Object` \| `number`[] | `undefined` | - |
| `expected?` | `number`[] \| `null` | `null` | - |
| `opts?` | \{ `omit_missing?`: `boolean`; \} | `{}` | - |
| `opts.omit_missing?` | `boolean` | `undefined` | - |

***

### TukeyHSD

Tukey's HSD pairwise comparisons of group means (Tukey-Kramer for unequal
sizes), as R's `TukeyHSD(aov(...))`.

Options: `alpha` (0.05), `omit_missing` (true). After `fit`, `test.result`
(also `test.summary()`) is `{ comparisons, groupMeans, groupNames, MSwithin,
dfWithin, alpha, numGroups }`, each comparison `{ groups: [i, j],
groupLabels, diff, lowerCI, upperCI, pValue, significant, qStatistic }`.

Inherited from `StatisticalTest`: `fromJSON()`, `load()`, `summary()`, `toJSON()`, `isFitted()`, `getState()`, `getMemoryUsage()`, `getWarnings()`, `hasWarnings()`, `clearWarnings()`, `getWarningsByType()`, `setParams()`, `getParams()`, `save()`, `predict()`, `transform()`.

#### Extends

- `StatisticalTest`

#### Methods

##### fit()

```ts
fit(groups, opts?): TukeyHSD;
```

Run the comparisons on an array of groups (labelled `'Group 0'`,
`'Group 1'`, ...), or a table: `fit({ data, groups: 'g', value: 'y' })`
(groups in order of appearance, labelled by their levels).

Each comparison is `diff` = mean(first) − mean(second) of its
`groupLabels`, pairs in group order. R's `TukeyHSD` orders the levels as
`factor()` does (sorted) and names its rows `'b-a'`, mean(b) − mean(a): its
row `'b-a'` is the comparison `['a', 'b']` here with `diff` negated and
the interval reversed (the p-value is the same).

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `groups` | `Object` \| `number`[][] | - |
| `opts?` | \{ `alpha?`: `number`; `anovaResult?`: `Object`; `omit_missing?`: `boolean`; \} | - |
| `opts.alpha?` | `number` | - |
| `opts.anovaResult?` | `Object` | - |
| `opts.omit_missing?` | `boolean` | - |

###### Returns

[`TukeyHSD`](#tukeyhsd)

## Variables

### normal

```ts
const normal: object;
```

Normal distribution's `pdf`, `cdf` and `quantile`, with parameters `{ mean = 0, sd = 1 }`; computed by
`@tangent.to/proba`.

#### Type Declaration

##### pdf

```ts
pdf: (x, params?) => number;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `x` | `number` |
| `params?` | \{ `mean?`: `number`; `sd?`: `number`; \} |
| `params.mean?` | `number` |
| `params.sd?` | `number` |

###### Returns

`number`

##### cdf

```ts
cdf: (x, params?) => number;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `x` | `number` |
| `params?` | \{ `mean?`: `number`; `sd?`: `number`; \} |
| `params.mean?` | `number` |
| `params.sd?` | `number` |

###### Returns

`number`

##### quantile

```ts
quantile: (p, params?) => number;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `p` | `number` |
| `params?` | \{ `mean?`: `number`; `sd?`: `number`; \} |
| `params.mean?` | `number` |
| `params.sd?` | `number` |

###### Returns

`number`

#### Example

```ts
stats.normal.quantile(0.975); // 1.959963984540054
```

***

### uniform

```ts
const uniform: object;
```

Uniform distribution's `pdf`, `cdf` and `quantile`, with parameters `{ min = 0, max = 1 }`; computed by
`@tangent.to/proba`.

#### Type Declaration

##### pdf

```ts
pdf: (x, params?) => number;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `x` | `number` |
| `params?` | \{ `min?`: `number`; `max?`: `number`; \} |
| `params.min?` | `number` |
| `params.max?` | `number` |

###### Returns

`number`

##### cdf

```ts
cdf: (x, params?) => number;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `x` | `number` |
| `params?` | \{ `min?`: `number`; `max?`: `number`; \} |
| `params.min?` | `number` |
| `params.max?` | `number` |

###### Returns

`number`

##### quantile

```ts
quantile: (p, params?) => number;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `p` | `number` |
| `params?` | \{ `min?`: `number`; `max?`: `number`; \} |
| `params.min?` | `number` |
| `params.max?` | `number` |

###### Returns

`number`

***

### gamma

```ts
const gamma: object;
```

Gamma distribution's `pdf`, `cdf` and `quantile`, with parameters `{ shape = 1, scale = 1 }` or
`{ shape, rate }` (R's convention); computed by
`@tangent.to/proba`.

#### Type Declaration

##### pdf

```ts
pdf: (x, params?) => number;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `x` | `number` |
| `params?` | \{ `shape?`: `number`; `scale?`: `number`; `rate?`: `number`; \} |
| `params.shape?` | `number` |
| `params.scale?` | `number` |
| `params.rate?` | `number` |

###### Returns

`number`

##### cdf

```ts
cdf: (x, params?) => number;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `x` | `number` |
| `params?` | \{ `shape?`: `number`; `scale?`: `number`; `rate?`: `number`; \} |
| `params.shape?` | `number` |
| `params.scale?` | `number` |
| `params.rate?` | `number` |

###### Returns

`number`

##### quantile

```ts
quantile: (p, params?) => number;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `p` | `number` |
| `params?` | \{ `shape?`: `number`; `scale?`: `number`; `rate?`: `number`; \} |
| `params.shape?` | `number` |
| `params.scale?` | `number` |
| `params.rate?` | `number` |

###### Returns

`number`

***

### beta

```ts
const beta: object;
```

Beta distribution's `pdf`, `cdf` and `quantile`, with parameters `{ alpha = 1, beta = 1 }`; computed by
`@tangent.to/proba`.

#### Type Declaration

##### pdf

```ts
pdf: (x, params?) => number;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `x` | `number` |
| `params?` | \{ `alpha?`: `number`; `beta?`: `number`; \} |
| `params.alpha?` | `number` |
| `params.beta?` | `number` |

###### Returns

`number`

##### cdf

```ts
cdf: (x, params?) => number;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `x` | `number` |
| `params?` | \{ `alpha?`: `number`; `beta?`: `number`; \} |
| `params.alpha?` | `number` |
| `params.beta?` | `number` |

###### Returns

`number`

##### quantile

```ts
quantile: (p, params?) => number;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `p` | `number` |
| `params?` | \{ `alpha?`: `number`; `beta?`: `number`; \} |
| `params.alpha?` | `number` |
| `params.beta?` | `number` |

###### Returns

`number`

***

### chisq

```ts
const chisq: object;
```

Chi-square distribution's `pdf`, `cdf` and `quantile`, with parameter `{ df = 1 }`; computed by
`@tangent.to/proba`.

#### Type Declaration

##### pdf

```ts
pdf: (x, params?) => number;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `x` | `number` |
| `params?` | \{ `df?`: `number`; \} |
| `params.df?` | `number` |

###### Returns

`number`

##### cdf

```ts
cdf: (x, params?) => number;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `x` | `number` |
| `params?` | \{ `df?`: `number`; \} |
| `params.df?` | `number` |

###### Returns

`number`

##### quantile

```ts
quantile: (p, params?) => number;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `p` | `number` |
| `params?` | \{ `df?`: `number`; \} |
| `params.df?` | `number` |

###### Returns

`number`

***

### hypothesis

```ts
const hypothesis: object;
```

Hypothesis tests as plain functions, each returning its result object
(the estimator classes, such as `OneSampleTTest`, wrap them).

`alternative` is `'two-sided'` (default), `'less'` or `'greater'`. Results:
one-sample and paired t `{ statistic, pValue, df, mean, se, alternative }`
(paired: on sample1 - sample2); two-sample t, pooled variances
`{ statistic, pValue, df, mean1, mean2, pooledSE, alternative }`;
chi-square goodness of fit and Kruskal-Wallis `{ statistic, pValue, df }`;
ANOVA `{ statistic, pValue, dfBetween, dfWithin, MSbetween, MSwithin }`;
Mann-Whitney (normal approximation) `{ statistic, pValue, alternative, U1,
U2 }`; Tukey HSD (groups as an array or an object of named groups)
`{ comparisons: [{ groups, groupLabels, diff, lowerCI, upperCI, pValue,
significant }], groupMeans, groupNames, MSwithin, dfWithin, alpha }`.

#### Type Declaration

##### oneSampleTTest

```ts
oneSampleTTest: (sample, options?) => Object;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `sample` | `number`[] |
| `options?` | \{ `mu?`: `number`; `alternative?`: `string`; \} |
| `options.mu?` | `number` |
| `options.alternative?` | `string` |

###### Returns

`Object`

##### twoSampleTTest

```ts
twoSampleTTest: (sample1, sample2, options?) => Object;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `sample1` | `number`[] |
| `sample2` | `number`[] |
| `options?` | \{ `alternative?`: `string`; \} |
| `options.alternative?` | `string` |

###### Returns

`Object`

##### pairedTTest

```ts
pairedTTest: (sample1, sample2, options?) => Object;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `sample1` | `number`[] |
| `sample2` | `number`[] |
| `options?` | \{ `mu?`: `number`; `alternative?`: `string`; \} |
| `options.mu?` | `number` |
| `options.alternative?` | `string` |

###### Returns

`Object`

##### chiSquareTest

```ts
chiSquareTest: (observed, expected) => Object;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `observed` | `number`[] |
| `expected` | `number`[] |

###### Returns

`Object`

##### oneWayAnova

```ts
oneWayAnova: (groups) => Object;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `groups` | `number`[][] |

###### Returns

`Object`

##### tukeyHSD

```ts
tukeyHSD: (groups, options?) => Object;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `groups` | `number`[][] \| `Record`\<`string`, `number`[]\> |
| `options?` | \{ `alpha?`: `number`; \} |
| `options.alpha?` | `number` |

###### Returns

`Object`

##### mannWhitneyU

```ts
mannWhitneyU: (sample1, sample2, options?) => Object;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `sample1` | `number`[] |
| `sample2` | `number`[] |
| `options?` | \{ `alternative?`: `string`; \} |
| `options.alternative?` | `string` |

###### Returns

`Object`

##### kruskalWallis

```ts
kruskalWallis: (groups) => Object;
```

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `groups` | `number`[][] |

###### Returns

`Object`

#### Example

```ts
stats.hypothesis.twoSampleTTest([1, 2, 3], [4, 5, 7]).pValue; // 0.0341
```

## Functions

### qchisq()

```ts
function qchisq(p, df): number;
```

Chi-square quantile (convenience wrapper kept for backwards compatibility)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `p` | `number` | Probability |
| `df` | `number` | Degrees of freedom |

#### Returns

`number`

Quantile

***

### compareModels()

```ts
function compareModels(models, options?): object;
```

Compare fitted `stats.GLM` models by AIC and BIC (warns when they were fitted
to different numbers of rows).

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `models` | `Object`[] | Fitted GLMs, named by their formula |
| `options?` | \{ `criterion?`: `"aic"` \| `"bic"` \| `"both"`; `sort?`: `boolean`; \} | - |
| `options.criterion?` | `"aic"` \| `"bic"` \| `"both"` | Sort key and best model (`'both'` sorts and picks by AIC, and `best.criterion` is `'aic'`) |
| `options.sort?` | `boolean` | - |

#### Returns

`object`

`comparison`: per model `name`, `formula`, `family`, `n`, `df`, `logLik`, `aic`, `bic`,
  `deviance`, `pseudoR2`, `deltaAIC`, `deltaBIC`, `aicWeight` (unnormalized); `table`: the same as display rows

##### comparison

```ts
comparison: Object[];
```

##### warning

```ts
warning: string | null;
```

##### best

```ts
best: object;
```

###### best.name

```ts
name: string;
```

###### best.criterion

```ts
criterion: string;
```

###### best.value

```ts
value: number;
```

##### table

```ts
table: Object[];
```

***

### likelihoodRatioTest()

```ts
function likelihoodRatioTest(
   model1, 
   model2, 
   _options?): object;
```

Likelihood ratio test of two nested fitted `stats.GLM` models: twice the
log-likelihood difference against chi-squared (refuses different numbers of rows).

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `model1` | `Object` | The smaller (nested) model |
| `model2` | `Object` | The larger model |
| `_options?` | `Object` | - |

#### Returns

`object`

`significant` is `pValue < 0.05`; `summary` is printable text

##### statistic

```ts
statistic: number;
```

##### df

```ts
df: number;
```

##### pValue

```ts
pValue: number;
```

##### significant

```ts
significant: boolean;
```

##### model1

```ts
model1: object;
```

###### model1.name

```ts
name: string;
```

###### model1.logLik

```ts
logLik: number;
```

###### model1.df

```ts
df: number;
```

##### model2

```ts
model2: object;
```

###### model2.name

```ts
name: string;
```

###### model2.logLik

```ts
logLik: number;
```

###### model2.df

```ts
df: number;
```

##### summary

```ts
summary: string;
```

***

### pairwiseLRT()

```ts
function pairwiseLRT(models, _options?): object;
```

Likelihood ratio tests between every pair of fitted `stats.GLM` models,
skipping pairs that cannot be tested.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `models` | `Object`[] | Fitted GLMs, at least two |
| `_options?` | `Object` | - |

#### Returns

`object`

`results`: `likelihoodRatioTest`'s output with the
  indices `model1`, `model2`, `nested`, `full`

##### results

```ts
results: Object[];
```

##### table

```ts
table: Object[];
```

***

### modelSelectionPlot()

```ts
function modelSelectionPlot(models, options?): object;
```

Bar-chart specifications of the models' AIC or BIC and of their difference from the best.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `models` | `Object`[] | Fitted `stats.GLM` models |
| `options?` | \{ `criterion?`: `"aic"` \| `"bic"` \| `"both"`; `width?`: `number`; `height?`: `number`; \} | - |
| `options.criterion?` | `"aic"` \| `"bic"` \| `"both"` | `'both'` plots AIC, as `compareModels` ranks by it |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |

#### Returns

`object`

Two plot specifications
  (`{ marks: [{ mark: 'barY', ... }], ... }`), their data and `compareModels`'s best

##### criterion

```ts
criterion: Object;
```

##### delta

```ts
delta: Object;
```

##### data

```ts
data: Object[];
```

##### best

```ts
best: Object;
```

***

### aicWeightPlot()

```ts
function aicWeightPlot(models, options?): Object;
```

Bar-chart specification of the models' normalized Akaike weights.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `models` | `Object`[] | Fitted `stats.GLM` models |
| `options?` | \{ `width?`: `number`; `height?`: `number`; \} | - |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |

#### Returns

`Object`

Plot specification (`{ marks: [{ mark: 'barY', ... }], ... }`)

***

### coefficientComparisonPlot()

```ts
function coefficientComparisonPlot(models, options?): Object;
```

Dot-and-interval plot specification comparing coefficients across models:
each model's coefficients (mixed models: fixed effects), named as in its
summary, with `confint()`'s Wald intervals. Multiclass models, which have
no single coefficient vector, are left out.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `models` | `Object`[] | Fitted `stats.GLM` models |
| `options?` | \{ `width?`: `number`; `height?`: `number`; \} | - |
| `options.width?` | `number` | - |
| `options.height?` | `number` | - |

#### Returns

`Object`

Plot specification (`{ marks, ... }`)

***

### crossValidate()

```ts
function crossValidate(
   modelFactory, 
   X, 
   y, 
   options?): object;
```

K-fold prediction error (lower is better) of `modelFactory()`'s models,
fitted with `fit(X, y)`; `ml.validation.crossValidate` takes any score.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `modelFactory` | () => `object` | Returns a new unfitted model, such as `() => new stats.GLM()` |
| `X` | `any`[][] | Predictor matrix |
| `y` | `number`[] | Response |
| `options?` | \{ `k?`: `number`; `shuffle?`: `boolean`; `seed?`: `number` \| `null`; `metric?`: `"mse"` \| `"mae"` \| `"rmse"` \| `"deviance"`; `folds?`: ( \| `number`[] \| \{ `trainIndices`: `number`[]; `testIndices`: `number`[]; \})[]; \} | - |
| `options.k?` | `number` | Folds |
| `options.shuffle?` | `boolean` | - |
| `options.seed?` | `number` \| `null` | - |
| `options.metric?` | `"mse"` \| `"mae"` \| `"rmse"` \| `"deviance"` | `'deviance'` is the sum of squared errors |
| `options.folds?` | ( \| `number`[] \| \{ `trainIndices`: `number`[]; `testIndices`: `number`[]; \})[] | Folds to use instead (an array of test indices, or index pairs) |

#### Returns

`object`

##### scores

```ts
scores: number[];
```

##### mean

```ts
mean: number;
```

##### std

```ts
std: number;
```

##### metric

```ts
metric: string;
```

##### k

```ts
k: number;
```

***

### crossValidateModels()

```ts
function crossValidateModels(
   modelFactories, 
   X, 
   y, 
   options?): object;
```

`crossValidate` for several models on the same folds, sorted by mean score (lowest first).

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `modelFactories` | () => `object`[] | - |
| `X` | `any`[][] | - |
| `y` | `number`[] | - |
| `options?` | `Object` | As `crossValidate`'s |

#### Returns

`object`

`results`: `crossValidate`'s output
  with `model` ('Model 1', ...)

##### results

```ts
results: Object[];
```

##### best

```ts
best: Object;
```

##### table

```ts
table: Object[];
```

***

### cohensD()

```ts
function cohensD(
   sample1, 
   sample2, 
   options?): number;
```

Cohen's d effect size for two samples
Standardized mean difference

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `sample1` | `number`[] | First sample |
| `sample2` | `number`[] | Second sample |
| `options` | `Object` | {pooled: use pooled SD (default true)} |

#### Returns

`number`

Cohen's d

***

### etaSquared()

```ts
function etaSquared(anovaResult): number;
```

Eta-squared effect size for ANOVA
Proportion of total variance explained by group differences

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `anovaResult` | `Object` | Result from oneWayAnova |

#### Returns

`number`

Eta-squared

***

### omegaSquared()

```ts
function omegaSquared(anovaResult): number;
```

Omega-squared effect size for ANOVA
Less biased estimate than eta-squared

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `anovaResult` | `Object` | Result from oneWayAnova |

#### Returns

`number`

Omega-squared

***

### leveneTest()

```ts
function leveneTest(groups, options?): Object;
```

Levene's test for equality of variances
Tests homogeneity of variance assumption (homoscedasticity)

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `groups` | `number`[][] | Array of group samples |
| `options` | `Object` | {center: 'mean'|'median'|'trimmed', trim: trim proportion for trimmed mean (default 0.1)} |

#### Returns

`Object`

{statistic, pValue, df1, df2}

***

### pearsonCorrelation()

```ts
function pearsonCorrelation(x, y): Object;
```

Pearson correlation coefficient with significance test

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number`[] | First variable |
| `y` | `number`[] | Second variable |

#### Returns

`Object`

{r, pValue, df, ci95}

***

### spearmanCorrelation()

```ts
function spearmanCorrelation(x, y): Object;
```

Spearman rank correlation coefficient with significance test

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `x` | `number`[] | First variable |
| `y` | `number`[] | Second variable |

#### Returns

`Object`

{rho, pValue, df}

***

### fisherExactTest()

```ts
function fisherExactTest(table, options?): Object;
```

Fisher's exact test for 2x2 contingency tables

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `table` | `number`[][] | 2x2 contingency table [[a,b],[c,d]] |
| `options` | `Object` | {alternative: 'two-sided'|'less'|'greater'} |

#### Returns

`Object`

{pValue, oddsRatio, alternative}

***

### bonferroni()

```ts
function bonferroni(pValues, alpha?): Object;
```

Bonferroni correction for multiple testing

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `pValues` | `number`[] | `undefined` | Array of p-values |
| `alpha` | `number` | `0.05` | Family-wise error rate (default 0.05) |

#### Returns

`Object`

{adjustedPValues, rejected, adjustedAlpha}

***

### holmBonferroni()

```ts
function holmBonferroni(pValues, alpha?): Object;
```

Holm-Bonferroni correction for multiple testing
Sequentially rejective Bonferroni procedure (more powerful)

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `pValues` | `number`[] | `undefined` | Array of p-values |
| `alpha` | `number` | `0.05` | Family-wise error rate (default 0.05) |

#### Returns

`Object`

{adjustedPValues, rejected}

***

### fdr()

```ts
function fdr(pValues, alpha?): Object;
```

Benjamini-Hochberg FDR correction
Controls false discovery rate

#### Parameters

| Parameter | Type | Default value | Description |
| ------ | ------ | ------ | ------ |
| `pValues` | `number`[] | `undefined` | Array of p-values |
| `alpha` | `number` | `0.05` | False discovery rate (default 0.05) |

#### Returns

`Object`

{adjustedPValues, rejected, criticalValues}
