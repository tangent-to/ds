# Changelog

Notable changes to `@tangent.to/ds`. This file starts at 0.11.0; for earlier
releases see the [git history](https://github.com/tangent-to/ds/commits/main)
and the [release tags](https://github.com/tangent-to/ds/releases).

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.20.0] - 2026-12-15

### Fixed

- `core.math.sum`, `mean`, `variance` and `sd` counted a missing value as 0 when called without options, so `mean([6, 1, 7, 4, 9, null, 1])` returned 4. They now throw on `null`, `undefined` or `NaN` unless `{ naOmit: true }` is passed, as `quantile`, `median`, `min` and `max` already did. Numbers written as text are read as numbers instead of being concatenated.
- The docstring of `mva.CA` named canonical correlation analysis as its constrained counterpart. It is `mva.CCA`, canonical correspondence analysis.

## [0.19.0] - 2026-12-15

### Added

- **Community ecology, checked against vegan**
  (`tests_compare-to-R/pcoa_reference.R`, on `dune` and `varespec`):
  - `ml.distances.braycurtis` and `ml.distances.jaccard` (presence-absence
    by default; `{ binary: false }` for vegan's quantitative form), both
    accepted as a `metric` name; `ml.distances.distanceMatrix(X, metric)`.
  - `mva.decostand`: `hellinger`, `total`, `presenceAbsence`, `chiSquare`,
    named after vegan's `decostand`, on a matrix or the columns of a table.
  - `mva.PCoA`, principal coordinates analysis (R's `cmdscale`) from any
    dissimilarity or a precomputed matrix. It reports the negative
    eigenvalues of non-Euclidean dissimilarities, and correlates the columns
    with the axes for the biplot arrows.
  - `mva.CA`, correspondence analysis, as vegan's unconstrained `cca(X)`:
    eigenvalues, inertia, and site and species scores in scalings 1 and 2
    (Legendre and Legendre, 2012), within 1e-12 of vegan
    (`tests_compare-to-R/ca_reference.R`); `transform` places new sites.
    Not to be confused with `mva.CanCor`, canonical correlation analysis.
  - `mva.NMDS`, non-metric multidimensional scaling as vegan's `metaMDS`:
    Kruskal's stress-1 minimized by SMACOF with isotonic regression, from a
    classical-scaling start and seeded random starts, then centred and
    rotated to principal components; species scores as `wascores`. On
    `dune` and `varespec` it reaches vegan's stress (0.1183, 0.1000) with a
    Procrustes correlation above 0.9999 (`tests_compare-to-R/nmds_reference.R`).
    The Shepard data come with the fit.
  - `mva.CCA`, canonical correspondence analysis (ter Braak, 1986), as
    vegan's `cca(Y ~ X)`: constrained and unconstrained eigenvalues, site
    scores (`wa` and `lc`), species scores and predictor biplot scores in
    scalings 1 and 2, and a permutation test of the constrained inertia,
    within 1e-13 of vegan (`tests_compare-to-R/cca_reference.R`). Numeric
    predictors only; no partial CCA yet.
  - `plot.ordiplot` draws PCoA, CA, NMDS and CCA models (axes `PCoA1`,
    `CA1`, `NMDS1`, `CCA1`); CA, NMDS and CCA species are drawn as points,
    at their own scale.

### Changed

- **Breaking: canonical correlation analysis is renamed `mva.CanCor`** (and
  the functional `mva.cancor`), as R's `cancor`; its axes are keyed `cc1`,
  `cc2`... instead of `cca1`. In ecology, and in vegan, CCA is canonical
  *correspondence* analysis, which `mva.CCA` now is. A model saved as `CCA`
  by an earlier version restores with `CanCor.fromJSON`.

- **Unknown options are an error.** The public estimators, and the fit
  objects of `KMeans`, `DBSCAN` and `HCA`, throw a `TypeError` naming an
  option they do not read, the closest accepted name and the full list.
  They used to drop it: `KMeans.fit({ data, columns, standardize: true })`
  clustered the raw columns, and `KNNClassifier({ weight: 'distance' })`
  voted uniformly. Restoring a saved model does not check its parameters.

### Fixed

- `KNNImputer` imputes each feature from the nearest rows that have it, as
  scikit-learn's donors; it imputed 0 when the nearest rows overall lacked
  the feature. With no donor at a defined distance, it imputes the training
  column's mean (mode for a categorical column).
- `IsolationForest` uses `random_state`: it seeds the samples and the cuts
  of every tree, from proba's generator as `RandomForest`. The option was
  stored and never used, so a seeded forest flagged different rows on each
  run.
- `MahalanobisDistance({ use_chi2: true })` thresholds the squared distances
  at the chi-squared quantile of `1 - contamination`, with one degree of
  freedom per variable. The option was documented, on by default, and
  ignored: the threshold always flagged the `contamination` share of rows,
  which stays the behaviour by default (`use_chi2: false`).
- `crossValidate` on a table and `kFold` take `seed` with `shuffle: true`:
  the folds are the same on every call. The seed was ignored, so the folds,
  and the scores, changed from one run to the next.
- `recipe().imputeKNN(columns, { k })` and `imputeIterative(columns,
  { maxIter })` pass their option on; the imputers ran with their defaults.
- A binomial `GLM` warns, and its summary says, when fitted probabilities
  are numerically 0 or 1: the predictors separate the outcomes, and the
  coefficients and standard errors mean nothing (R's `glm.fit` warning).

## [0.18.0] - 2026-11-29

### Added

- Type definitions, generated from the JSDoc.
- `help(name)` returns an export's documentation, for notebooks and coding
  assistants; `llms.txt` and `llms-full.txt` ship with the package.
- **Factors in formulas, as R's `model.matrix`**: string and boolean columns,
  `factor(x)` and `C(x)` take treatment contrasts (levels in code-point
  order, R's under `LC_COLLATE=C`), full dummies after `0 +` or `- 1`, and
  R's interaction coding and names; levels are kept for `predict` and JSON,
  and a new level is an error. Checked against R (`model.matrix`, `glm`,
  `lmer`/`glmer`, `multinom`) and patsy/statsmodels.
- **Parallel folds for neural models.** `crossValidate`, `tuning.GridSearchCV`,
  `tuning.RandomSearchCV` and the `GridSearchCV` estimator take
  `workers: n | 'auto'`: they return a Promise, and `MLPRegressor` fold fits
  (also in a `Pipeline`) run in workers through `nn.fitMany`, bit for bit the
  sequential results. Needs `@tangent.to/nn` 0.2; with an older nn the fits
  run one after another. Other estimators and `workers: 1` are unchanged.

- `ml.HDBSCAN`, matching scikit-learn 1.3's `HDBSCAN`: labels, membership
  probabilities, single-linkage and condensed trees, checked case by case
  against sklearn (`tests_compare-to-python/hdbscan_reference.py`).
- The `plot.plotHDBSCAN*` helpers now take a fitted `HDBSCAN`: the condensed
  tree is an Observable Plot specification, and the dendrogram works with
  `createD3DendrogramRenderer`.

### Changed

- GAM: default basis `'cr'` (mgcv's cubic regression spline); `'tp'`, a
  truncated power basis rather than mgcv's thin plate, is refused; new
  `'ps'`, `'bs'` is mgcv's B-spline (it was the same basis as `'cr'`).
- GAM: `lambda` is mgcv's `sp`; `lambdaMin`, `lambdaMax` and `nSteps` (the
  old grid search) are gone; `linear` enters features as parametric terms.
- **Behaviour change: classes in sorted order everywhere**, as scikit-learn's `classes_` and ds's formula factor levels (numbers by value, strings in code-point order): a table's label column was coded in first-appearance order, so `classes_`, `predictProba` keys, `LDA` classes and a column-name binomial GLM's success level (now R's) change; `KNNClassifier` and `GAMClassifier` now set `classes_` on arrays too; `metrics.confusionMatrix`, `plotConfusionMatrix` and `preprocessing.LabelEncoder` sort numbers by value (they sorted them as text).
- **Behaviour change: `KNNClassifier`/`KNNRegressor` with `weights: 'distance'`** count only the neighbours at distance zero when there are any (weight 1 each), as scikit-learn (they weighed them 1e9); a tied `KNNClassifier` vote goes to the first class in sorted order (was the nearer neighbour's).
- **Behaviour change: `RandomForestClassifier.predict` is the most probable class of `predictProba`** (the first in `classes_` on a tie), as scikit-learn, so the two always agree; it was the trees' majority vote, and predictions can change. `DecisionTreeClassifier` leaf ties also go to the first class.

### Fixed

- GLM multiclass fits order numeric classes by value (2, 3, 10), as R's `factor`; they sorted them as text.
- GLM `toJSON` keeps NaN and ±Infinity in the fit (a perfect fit's `logLik` is Infinity, as R's); they reloaded as null.
- Random forest out-of-bag score: the argmax of the trees' averaged leaf shares, as scikit-learn's `oob_score_` (was a majority vote); for regression, R² over the rows that have out-of-bag trees.
- A GLM fit on arrays with a response of labels, `fit(X, ['Adelie', 'Gentoo', …])` (binomial, `multiclass: 'multinomial'` or `'ovr'`), returned NaN: labels are a factor as in formula and table fits (R's `glm`, `nnet::multinom`).
- `GridSearchCV`, `tuning.GridSearchCV` and `tuning.RandomSearchCV` on a table with a label column fit and scored the candidates on codes, so the best model predicted 0/1/2: they now get the labels and predict labels.
- **JSON round trips restore every estimator**: `DecisionTree*`, `RandomForest*` (whose `predict` gave `null`s), `GradientBoosting*`, `KNN*` and `GAM*` saved no fitted state; `Pipeline` takes any of ds's estimators as steps, and `BranchPipeline` and `GridSearchCV` save their branches and best estimator. A parameter that is a function (a custom metric) is an error rather than silently lost.
- `metrics.adjustedRandIndex` returned NaN on degenerate partitions (one cluster each, all singletons, fewer than two rows): it is scikit-learn's `adjusted_rand_score`, 1 there, from exact pair counts; `1` and `'1'` are different labels.
- `silhouetteSamples` and `kmeans.silhouetteScore` gave a row alone in its cluster silhouette 1: it is 0, as scikit-learn and Rousseeuw; `silhouetteScore` takes any labels (it needed 0 … k-1).
- **GLM formula fits drop incomplete rows**, like R's `na.omit`: a row missing
  a value in any variable of the formula (or a weights/offset column) is left
  out of the fit, `n`, residuals and summary. Before, missing values were
  read as zeros and gave wrong estimates. Checked against R's `glm()` and
  `lmer()` and NumPy/scikit-learn.
- GLM `predict` returns `NaN` for a row with a missing predictor instead of a
  number (arrays) or dropping the row (tables; `omit_missing: true` still
  drops it). `likelihoodRatioTest` refuses models fitted to different numbers
  of rows and `compareModels` warns.
- **GLM `logLikelihood`, `aic`, `bic` and `df` follow R's `logLik.glm`**:
  gaussian, Gamma and inverse Gaussian count the dispersion and use R's
  estimate of it, binomial weights are trials, and BIC counts rows with
  nonzero weight; AIC was about 2 below R's. Fixed with them: the inverse
  Gaussian and negative binomial deviances, float64 probit, and the `theta`
  option, which was ignored.
- **Mixed models are fitted as lme4.** Gaussian: `lmer`'s profiled REML (the
  default; `REML: false` for ML); binomial and Poisson: `glmer`'s Laplace
  approximation. Formulas take `(x | g)`, `(0 + x | g)`, `(x || g)`, several
  terms and `a/b`; `predict` uses the conditional modes. Other families, links
  and one-level groups are refused. The old fitter gave fixed effects off by
  several percent and standard errors up to 13 times too small.
- **Multinomial GLMs read y from the rows they keep**: with a missing
  predictor, y was taken from every row and misaligned with X; a missing
  response is now dropped (multinomial and one-vs-rest) instead of becoming
  a class. Checked against `nnet::multinom` and scikit-learn.
- **GAMs are fitted as mgcv's `gam()`**: smooth edf were diagonal entries of
  the observation hat matrix and p-values a placeholder (0.999 below edf 0.5);
  now mgcv's bases, sp by GCV/UBRE or REML (Newton), edf, Vp, Wood (2013)
  p-values, R-sq.(adj). Matches mgcv to ~1e-8 (fixed sp), ~1e-6 (estimated).
- **`GAMClassifier` fits mgcv's binomial and `multinom`**: more than two
  classes were separate one-vs-rest fits read as a softmax, and `smoothMethod`
  only set `lambda` to 0.1. Classes are sorted; the first is the reference.
- `RandomForestClassifier.predictProba` returned zeros: it now gives the mean
  of the trees' leaf distributions, keyed by class label in `classes_` order.
- A classifier's `score({ X, y, data })` returned 0 with string labels (it
  compared label codes with predicted labels); it is the accuracy, checked
  against scikit-learn's `accuracy_score`.
- `KNNClassifier` and `KNNRegressor` were never marked fitted: `score()`
  threw and `isFitted()` was false. Predictions and `predictProba` checked
  against scikit-learn's `KNeighborsClassifier`.
- `BranchPipeline`'s `'vote'` and `'weighted_vote'` turned string labels into
  `NaN`, and gave one row for table input; they keep the labels and break
  ties as scikit-learn's `VotingClassifier` (first label in sort order).
- `DBSCAN.predict` and `summary()` used the constructor's `eps` and
  `minSamples` when `fit` was given others; `KMeans.summary().k` likewise.
- `DecisionTreeClassifier.predictProba` keyed rows by label code and left out
  classes absent from the leaf; it is keyed by class label, every class in.
- `RandomForestClassifier`'s `classWeight` was ignored for string labels.
- GLM `multiclass: 'ovr'` was ignored with a formula (a 3-class response was
  fitted as one binary model); formula fits now fit one `glm(binomial)` per
  class as column-name fits do. Checked against R and statsmodels' `Logit`.
- **Behaviour change: GLM `summary()` and `pvalues()` use t tests on the
  residual df where the dispersion is estimated** (gaussian, Gamma, inverse
  Gaussian, negative binomial), as R's `summary.glm`; z otherwise. The summary
  adds a `Pr(>|t|)`/`Pr(>|z|)` column, its intervals use the same distribution,
  and p-values are exact (the normal approximation gave 0 below about 1e-8);
  `confint()` stays R's `confint.default`. Zero-weight rows no longer count in
  the residual df and dispersion. Checked against R and statsmodels.
- GLM `logLik`, `aic` and `bic` accessors (R's `logLik()`, `AIC()`, `BIC()`);
  they were only on `glm._model`.
- One-vs-rest and multinomial GLM `predict` on a table gives a null class and
  NaN probabilities for a row missing a predictor; one-vs-rest gave equal
  probabilities and the first class, multinomial dropped the row.
- `coefficientComparisonPlot` had no data (it read `coefficientNames`, which a
  GLM never has); `compareModels(…, { criterion: 'both' })` gave
  `best.value: undefined`; mixed models crashed `compareModels`, and
  multinomial fits had no `df` in it or in `likelihoodRatioTest`.
- `TukeyHSD.fit({ data, groups, value })` labelled the groups `'Group 0'`, …
  instead of their levels; `TwoSampleTTest` table fits now give `groupNames`.
- p-values of `likelihoodRatioTest` and the t, chi-squared, ANOVA, Kruskal-Wallis,
  Mann-Whitney and Pearson tests are upper tails, not `1 - cdf`: exact below
  1e-16 instead of 0, as R.
- **Behaviour change: `recipe().split()` no longer leaks test rows into the
  fitted steps.** `prep()` splits first, fits every step (scaling, imputation,
  PCA, ...) on the training rows and applies it to the test rows, as R's
  recipes; results with `split` change. Row filters and resampling (`clean`,
  `removeOutliers`, `upsample`, `downsample`) apply to the training rows only:
  `bake()` and the test rows skip them (recipes' `skip = TRUE`). Checked
  against scikit-learn fitted on the training rows.
- Recipe steps: the imputation steps returned no rows; `selectByCorrelation`
  dropped the wrong column when names held an underscore; the `lda` step added
  no LD columns (and `nComponents` changed its scaling); the `rda` step threw;
  `upsample`/`downsample` with a seed drew other rows on a second `prep()`.
- `ConsensusCluster.getEstimatorAgreement()`'s `ari` was the plain Rand
  index: it is the adjusted Rand index, as scikit-learn's
  `adjusted_rand_score`. `fit` takes an Arquero table or row objects (it
  threw), and `fromJSON` works (it always threw).
- `LDA` and `lda.transform` take `{ X, data }` (they threw), columns
  defaulting to the fitted ones, as `predict`; `LDA.fromJSON` keeps the label
  encoder, so `predict` returns labels, not codes.
- `PCA.fit({ data, X })` used every numeric column; `pca.transform` and
  `rda.transform` take the tables `fit` takes; `CCA.transform` takes
  `{ data, X, Y }`, and `transformY` reads `Y` (it read `X`).
- `GaussianProcessRegressor.fromJSON` rebuilds every kernel (Matern,
  ConstantKernel, DotProduct, WhiteKernel, sums; RBF with its blocks and
  bounds) and the optimizer settings: same predictions, mean and std.
- The GLM diagnostic plots (`residualPlot`, `qqPlot`, ...) return
  specifications with `.show(Plot)`, as the other plot functions; `qqPlot`'s
  normal quantiles are exact in float64.
- Mixed-model `summary()` labels as lme4's: `lmer` fits "t value" (was "z value"), no p-values; `glmer` fits "z value" and a `Pr(>|z|)` column.
- GLM `predict(…, { interval })` of a gaussian identity fit uses t on the residual df, as R's `predict.lm` (was normal); `interval: 'prediction'` added for those fits; other families keep normal quantiles on the link scale (R's `predict.glm` standard errors).
- **GLM null deviance, `dfNull` and pseudo-R² as R's `glm`**: with an offset the null model is refitted with it, and without an intercept it is `linkinv(offset)` on n df (both used the weighted mean of y).
- `CompositionalOutlierDetector` p-values are the chi-squared upper tail, not `1 - cdf`: exact below 1e-16 instead of 0, as R's `pchisq(lower.tail = FALSE)`.
- `residualsLeveragePlot` is R's `plot.lm` panel 5 (standardized Pearson residuals against leverage, Cook's distance contours at 0.5 and 1); it plotted residuals against the row index. New `glm.influence()`: hat values, `rstandard`, Cook's distance, as R's.
- `residualPlot`, `qqPlot` and `scaleLocationPlot` are R's `plot.lm` panels 1 to 3 for a `glm`: deviance residuals and `rstandard` against the linear predictor, Q-Q at R's `ppoints`; they divided raw residuals by the dispersion's square root, ignoring leverage. Their points are now `predicted` (was `fitted`).
- GLM `confint()` documents that it is R's `confint.default()` (normal quantiles), and the summary's interval column names its quantiles (`95% CI (t, 57 df)` or `95% CI (z)`).

### Documentation

- The site builds the tutorials converted from the user-guide notebooks and
  lists them under *User guide*; the config used to exclude their folder.
- The site converts every user-guide notebook (a glob: chapters 0–8, the
  `.js`-only chapter 8 included), not only 01–04, with
  `scripts/convert-notebooks.py`, which the deploy workflow now runs.
- Removed `npm run docs:generate` (`scripts/generate-docs.js`), an old
  generator that overwrote the TypeDoc reference; use `npm run docs:api`.
- User-guide notebook 07 (GAM) re-run on the mgcv-matching GAM: `'cr'`
  instead of `'tp'`, REML for the two-predictor and species models.
- User-guide notebooks 01–07 re-executed against the current code, after
  fixing cells that failed on a fresh run (an undefined `lm`/`model`, the
  label encoder's key and method, MLP predictions, a canvas-only legend).

## [0.17.0] - 2026-11-28

### Added

- **A `Pipeline` reads named rows and saves itself.** Given the ordered
  feature names, `new Pipeline(steps, { columns })` fits, transforms and
  predicts from records: fields may arrive in any order, extra fields are
  ignored, and a record missing a feature is refused, naming it, instead of
  dropping its row. `pipeline.save()` writes the fitted pipeline as JSON (the
  feature order, each step's fitted state) and `Pipeline.load` restores it;
  `StandardScaler`, `GLM` and `MLPRegressor` steps are supported, and a step
  that cannot be serialized is refused when saving.
- `StandardScaler.toJSON` and `StandardScaler.fromJSON`.
- User guide chapter 8, *A neural regressor, from folds to a saved model*:
  a linear model and an MLP compared on identical folds, the better one
  refit, saved, reloaded and used on named records.

### Validation

- On shared folds and shared starting weights, in float64, the fitted
  scaling, the first forward pass, a training step, the predictions, the
  scores and a reload in a fresh process are compared with R
  (`tests_compare-to-R/tabular_regression.R`) and NumPy
  (`tests_compare-to-python/tabular_regression.py`); run with
  `TANGENT_REGRESSION_REFERENCES=1`.

## [0.16.1] - 2026-11-27

### Fixed

- GLM fitted-mean confidence intervals use the requested level. Response-scale
  bounds use the inverse link on the linear predictor's confidence limits.
- Tukey HSD uses the studentized-range distribution for adjusted p-values and
  simultaneous confidence intervals, with Tukey–Kramer scaling for unequal
  groups.
- Stratified and standard k-fold splits spread remainder samples evenly across
  folds so every fold stays nonempty and balanced, and hyperparameter search and
  cross-validation model comparisons reuse one shared fold split per search.

## [0.16.0] - 2026-11-06

### Fixed

- **`mva.composition.multiplicativeReplacement` now does a multiplicative
  replacement. Results change for every composition that contains a zero**,
  and so do `clr`, `alr` and `ilr` called with `handleZeros: true`.

  The old code subtracted one amount from every non-zero part of a row:

  ```
  l   = delta · nZeros / (D − nZeros)
  r_j = delta     if x_j = 0
  r_j = x_j − l   otherwise          (then closure)
  ```

  The function now follows Martín-Fernández, Barceló-Vidal & Pawlowsky-Glahn
  (2003, *Mathematical Geology* 35(3), 253–278). It first closes the row, so
  `delta` is a proportion of the row total, then:

  ```
  r_j = δ_j                          if x_j = 0
  r_j = x_j · (1 − Σ_{k : x_k = 0} δ_k)   otherwise
  ```

  The old formula had three defects. (1) A small part went negative as soon as
  it was below `l`, and `closure` then threw "mat cannot contain negative
  values". With seven parties and `delta = (1/7)²`, the row
  `[0, 0, 0.45, 0.038, 0.47, 0.008, 0.033]` failed this way. (2) Ratios
  between non-zero parts were not kept, and keeping them (subcompositional
  coherence) is what justifies the method. (3) It worked on the raw row and
  assumed a total of 1, so a rounded poll summing to 0.98 or 1.03 got
  replacements on the wrong scale.

  `delta` can now also be an array with one threshold per part. The signature
  is unchanged, and there is no option to restore the old formula. The
  function now throws clear errors for a negative value, a row with a zero
  total, a `delta` array of the wrong length or a non-positive `delta`, and a
  row whose zeros' thresholds sum to 1 or more. The zero-total and threshold
  errors name the row.

## [0.15.0] - 2026-09-22

### Added

- **`MLPRegressor` on `@tangent.to/nn`.** The same estimator, its `layerSizes`,
  `activation`, `learningRate`, `epochs`, `batchSize` and `verbose` unchanged,
  now a chain of nn layers differentiated by grad and trained with opt's
  update rules or L-BFGS (`optimizer`). It gains `dropout`, `seed`,
  `normalizeY` (on by default), `predict(X, { samples })` for Monte Carlo
  dropout and `predictGradient(x)`; `summary().network` is nn's. Branches,
  other losses and learned dropout are nn's own API.

### Changed

- `MLPRegressor.predict` returns a flat array for one output, as the other
  regressors do, and rows only for several. `layerSizes` is checked against
  the data: its first entry must be the feature count, its last the number of
  targets.
- `ml.loss` functions return the loss alone, a number, no longer
  `{ loss, gradient }`: the gradients existed for `ml.train`, which is gone.
- `RandomForest` draws its seeded randomness from proba's generator.
- Dependencies: grad ^0.3.1, opt ^0.2.0, proba ^0.2.1, and nn ^0.1.1 (for `fitSync`).

### Removed

- `ml.mlp` (the hand-written network) and `ml.train` (its loop and
  callbacks). The callbacks live in `@tangent.to/nn` as `nn.callbacks`.

## [0.14.0] - 2026-09-02

### Added

- **Gaussian process: ARD by block.** `Matern` and `RBF` take `blocks`, mapping
  each input dimension to an entry of `lengthScale`, so a group of features
  shares one length scale. Three blocks cost three hyperparameters where
  per-feature ARD on 37 features cost 37. On a 340-row agronomic model that
  took the held-out RMSE from 9.9 to 9.1 and 95% interval coverage from 73%
  to 93%, with a learned noise that stayed put across folds where the
  per-feature version's collapsed to zero in four of seven. Forward, autodiff
  gradient, hyperparameter collection and `getParams` all follow the map.
- **Gaussian process: hyperparameter bounds.** `lengthScaleBounds`,
  `varianceBounds` (Matern, RBF) and `noiseLevelBounds` (WhiteKernel), as
  `[low, high]`, honoured by the optimizer in place of the hard-coded floors.
  A floor on the noise is the usual reason to set one.
- **`GaussianProcessRegressor.predictGradient(x)`.** The predictive mean and
  standard deviation at one input with their gradients in that input, from
  the autodiff path, compiled once per fit. What a gradient-based search over
  the input space needs. Stationary kernels only.

### Fixed

- A blocked `Matern` took the hand-derived likelihood gradient, which knows
  nothing of blocks: it indexed `lengthScale` by dimension, read `undefined`
  past the block count, and handed the optimizer NaN, which stopped at the
  initial values without a word. Blocked kernels go through the autodiff
  gradient.

## [0.13.1] - 2026-09-01

### Added

- `ordiplot` takes `minPredictorContribution`, a contribution threshold for an
  RDA's predictor arrows separate from `minLoadingContribution` (which now
  governs the response arrows). By default it inherits `minLoadingContribution`.

## [0.13.0] - 2026-09-01

### Added

- `ordiplot` accepts a fitted mva estimator (`ordiplot(pca, …)`) as well as
  its `.model`. An unfitted estimator says that `fit()` was never called.

### Fixed

- `PCA` warns when the `columns` it was given do not match the matrix width,
  instead of falling back to `var1..varN` in silence.

### Changed

- **BREAKING (visual) — `ordiplot`'s `loadingFactor` now defaults to `0` (auto)
  instead of `1`.** Arrows are fitted to 90% of the score cloud's radius, so
  the two halves of a biplot are readable against each other.

  A PCA hands back its halves on scales that differ by roughly √n: site scores
  are normalized to unit column norm, so each is of order 1/√n, while loadings
  stay of order 1. At the old default, and with `loadingScale`'s 3× on top, a
  333-row PCA drew arrows **13× longer** than the score cloud — the points
  rendered as a dot at the origin. A biplot whose two halves are not comparable
  is not really a biplot.

  Every existing biplot will change. Pass `loadingFactor: 1` to get the old
  lengths back. Note that `loadingScale` is inert under auto-scaling: the fit
  normalizes by the longest vector, which cancels any constant prefactor.


## [0.12.0] - 2026-09-01

### Added

- Autodiff gradients of the GP log marginal likelihood for every kernel (RBF,
  Matérn at any ν, RationalQuadratic, DotProduct, ConstantKernel, WhiteKernel,
  Periodic and their sums). Kernels other than Matérn previously fell back to a
  derivative-free search that stopped early.

### Fixed

- `new RBF([…], v)` and `new Matern([…], v)` discarded a positional ARD length
  scale and the variance, and fell back to the defaults.
- `RationalQuadratic`'s shape parameter is bounded during optimization, so it no
  longer runs off to ~1e13.

## [0.11.0] - 2026-09-01

### Added

- **`WhiteKernel`** — independent Gaussian noise on each observation,
  `k(x, x') = noiseLevel · δ(x, x')`. This is the *learnable* noise term: put it
  in the kernel and `optimize: true` estimates `noiseLevel` from the data, the
  way scikit-learn does. Exported from `@tangent.to/ds` alongside the other
  kernels.
- **Heteroscedastic observation noise for `GaussianProcessRegressor`** —
  `alpha` now accepts an array (or typed array) of per-observation noise
  variances, not just a scalar, matching sklearn's array-valued `alpha`. Use it
  when measurements differ in reliability: a poll weighted by sample size, a
  sensor with a per-reading error bar.

  ```js
  gp.fit(X, y, { alpha: polls.map((p) => p.samplingVariance) });
  ```

  It can also be passed to the constructor or in the declarative spec
  (`{ data, X, y, alpha }`). Length is validated against `y`, and the vector is
  used consistently by the fit factorization *and* by the hyperparameter
  optimizer's own likelihood — previously the optimizer would have tuned the
  kernel under a different noise model than the final fit used.

### Fixed

- **`GLM` ridge regularization no longer penalizes the intercept.** The penalty
  was applied to every column of the design matrix, intercept included. Since
  the intercept carries the scale of `y` rather than the influence of a
  predictor, shrinking it dragged the whole fit toward zero and the slopes
  distorted to compensate — on a target with mean ~100, `alpha: 1` already sent
  slopes of `3` and `-2` to `9.1` and `+5.0`, a sign flip. Coefficients now
  match `sklearn.linear_model.Ridge(fit_intercept=True)` to ~1e-14.

  Like sklearn, predictors are still not standardized, so the penalty remains
  scale-dependent — scale them yourself if you want uniform shrinkage.

  With `intercept: false` every column is penalized, as before.

### Changed

- **BREAKING — `GaussianProcessRegressor` no longer tunes `alpha`.** `alpha` is
  now strictly *known* noise, held fixed; a noise level to be *estimated*
  belongs in the kernel as a `WhiteKernel`. This is the split scikit-learn
  draws, and it removes the previous conflation where `alpha` silently played
  both roles.

  ```js
  // before — alpha was tuned by the optimizer
  new GaussianProcessRegressor({ kernel: new RBF(1, 1), alpha: 0.1, optimize: true })

  // after
  new GaussianProcessRegressor({
    kernel: new SumKernel({ kernels: [new RBF(1, 1), new WhiteKernel(0.1)] }),
    optimize: true,
  })
  ```

  The old form still runs — it simply leaves `alpha` at the value you gave it,
  with no error. Check any `optimize: true` call that relied on the noise being
  fitted.

  Note that the two are not interchangeable in one respect: a `WhiteKernel` is
  part of the kernel, so it enters the predictive variance and
  `predict(X, { returnStd: true })` returns the standard deviation of a new
  *observation*. Noise supplied through `alpha` gives the latent function's
  standard deviation instead. sklearn behaves the same way.

- `SumKernel.call()` now sums its children's covariance *matrices* rather than
  their pointwise `compute()` values. Identical numbers for kernels that are
  plain functions of the input values, but a `WhiteKernel` is not one: it has to
  know whether the matrix being built is `K(X, X)` or a cross-covariance
  `K(X₁, X₂)`. Summing per element would have dropped the noise term inside a
  sum, or leaked it into the train/test block.

- The analytic-gradient fast path (Matérn with ν ∈ {1.5, 2.5, ∞}, L-BFGS) now
  also covers a Matérn summed with a `WhiteKernel`, in either child order, so
  learning a noise level does not fall back to the derivative-free search.

[Unreleased]: https://github.com/tangent-to/ds/compare/v0.20.0...HEAD
[0.20.0]: https://github.com/tangent-to/ds/compare/v0.19.0...v0.20.0
[0.17.0]: https://github.com/tangent-to/ds/compare/v0.16.1...v0.17.0
[0.16.1]: https://github.com/tangent-to/ds/compare/v0.16.0...v0.16.1
[0.16.0]: https://github.com/tangent-to/ds/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/tangent-to/ds/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/tangent-to/ds/compare/v0.13.1...v0.14.0
[0.13.1]: https://github.com/tangent-to/ds/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/tangent-to/ds/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/tangent-to/ds/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/tangent-to/ds/releases/tag/v0.11.0
