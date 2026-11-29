// ---
// title: Generalized additive models (GAMs)
// id: ds-gam
// ---

// %% [markdown]
/*
# Generalized additive models (GAMs)

Linear regression assumes relationships are straight lines. Real data rarely cooperates. At the edge between statistics and machine learning, a generalized additive model (GAM) can tackle this with its flexibiiy, its interpretability and its statistical rigor. GAMs add up smooth functions $f_j$ on individual variables as

$$y = \beta_0 + f_1(x_1) + f_2(x_2) + ... + f_p(x_p) + \varepsilon$$

The `tangent/ds` GAM implementation was inspired by the `mgcv` R package and by Noam Ross's course [GAMs in R](https://noamross.github.io/gams-in-r-course/). Although not as featured as `mgcv`, `tangent/ds` GAMs build their bases as `mgcv` does (cubic regression splines, P-splines, B-splines), select smoothness automatically (GCV, REML) and report `mgcv`'s statistical inference (EDF, p-values, confidence intervals): a ds GAM and `mgcv::gam()` give the same fit.
*/

// %% [javascript]

// import packages
import ds from '../../dist/index.js';
import * as Plot from 'https://esm.sh/@observablehq/plot';
import { createRng } from 'https://esm.sh/@tangent.to/proba@0.2.1'; // seedable random numbers
undefined; // avoids large outcomes from imports

// %% [markdown]
/*
## A non-linear regression

Let's fit a made-up sine wave. It's a classic non-linear pattern that linear regression fails on.
*/

// %% [javascript]

// Generate sine wave data with noise
const x_sine = [];
const y_sine = [];
const n_data = 100;
const rngSine = createRng(2026); // seeded, so every run draws the same noise
for (let i = 0; i < n_data; i++) {
  const x = (i / (n_data - 1)) * 2 * Math.PI;
  x_sine.push([x]);
  y_sine.push(Math.sin(x) + rngSine.float() * 0.5);
}

const xy_sine = x_sine.map((row, i) => ({x:row[0], y:y_sine[i]}));

Plot.plot({ marks: [ Plot.dot(xy_sine, { x: "x", y: "y" }) ] });

// %% [markdown]
/*
By default, `ds.ml.GAMRegressor` uses a cubic regression spline basis (`cr`, `mgcv`'s `s(x, bs = "cr")`), no smoothness penalty and 4 basis functions per smooth (3 once the smooth is centred, so its EDF is 3). We can of course modify them (4 is on the low side for a 1-cycle sine, though it already follows most of it here).
*/

// %% [javascript]

// Fit basic GAM
const gam_basic = new ds.ml.GAMRegressor({ nSplines: 4 });
gam_basic.fit(x_sine, y_sine);

// Predict on fine grid
const n_pred = 100;
const x_pred = [];
for (let i = 0; i < n_pred; i++) {
  x_pred.push([(i / (n_pred-1)) * 2 * Math.PI]);
}

const y_pred_basic = gam_basic.predict(x_pred);
console.log('R2:', gam_basic.gam.r2.toFixed(3));

const xy_pred_basic = x_pred.map((row, i) => ({x:row[0], y:y_pred_basic[i]}));
Plot.plot({
  marks: [
    Plot.line(xy_pred_basic, { x: "x", y: "y" }),
    Plot.dot(xy_sine, { x: "x", y: "y" })
  ]
});

// %% [markdown]
/*
We might want to fit with automatic smoothness (GCV) to find the right amount of smoothing: too little smoothing misses real patterns, too much smoothing fits noise, and GCV balances the trade-off.
*/

// %% [javascript]

// Fit GAM with GCV smoothness selection
const n_splines = 50; // too many (at most the number of distinct x values, 100 here)
const gam_gcv = new ds.ml.GAMRegressor({
  nSplines: n_splines,
  basis: 'cr',
  smoothMethod: 'GCV' // penalizes wiggliness; a fixed `lambda` would replace the search
});

gam_gcv.fit(x_sine, y_sine);
const y_pred_gcv = gam_gcv.predict(x_pred);
console.log('R2:', gam_gcv.gam.r2.toFixed(3));
console.log('Effective degrees of freedom:', gam_gcv.gam.edf.toFixed(2));
console.log('Proportion of flexibility used:', (gam_gcv.gam.edf / n_splines).toFixed(2));

const xy_pred_gcv = x_pred.map((row, i) => ({x:row[0], y:y_pred_gcv[i]}));
Plot.plot({
  marks: [
    Plot.line(xy_pred_gcv, { x: "x", y: "y" }),
    Plot.dot(xy_sine, { x: "x", y: "y" })
  ]
});

// %% [markdown]
/*
GAMs provide rich information for statiscical inference.
*/

// %% [javascript]

gam_gcv.summary();

// %% [markdown]
/*
The `edf` is the effective degrees of freedom. It tells how "wiggly" the smooth is, EDF ≈ 1 being almost linear, EDF ≈ 2-3 meaning modest curvature and EDF > 5 meaning complex non-linearity. The `pValue` test the signifiance of smooth terms. While there is variability in interpreting p-values, it's crucial to emphasize that p-values are not definitive indicators of "real" effects. A p-value less than 0.05 (or another threshold) does not guarantee that a real effect exists; it merely suggests that the observed data is unlikely under the null hypothesis, which is the baseline no effect status quo under the tested model. The summary follows `mgcv`'s `summary.gam`: each smooth's `refDf` and `F` are the reference degrees of freedom and statistic of that test (Wood 2013), and `sp` is the smoothing parameter GCV selected, on `mgcv`'s scale. The `rSquared` is the proportion of variance explained, just like a linear regression; `adjRSquared` is `mgcv`'s adjusted R-squared and `devExplained` its deviance explained.
*/

// %% [markdown]
/*
We can quantify uncertainty in predictions using confidence intervals.
*/

// %% [javascript]

// Predictions with 95% confidence intervals
const y_pred_gcv_ci = gam_gcv.predictWithInterval(x_pred, 0.95);

// add the x field to the object
y_pred_gcv_ci.forEach((d, i) => { // beware that .forEach is inplace, we don't need to reassign
  d.x = x_pred[i][0];
});

// plot with confidence band
Plot.plot({
  marks: [
    Plot.areaY(y_pred_gcv_ci, { x: "x", y1: "lower", y2: "upper", opacity: 0.2}),
    Plot.line(y_pred_gcv_ci, { x: "x", y: "fitted" }),
    Plot.dot(xy_sine, { x: "x", y: "y" })
  ]
});

// %% [markdown]
/*
## Multiple predictors

GAMs naturally handle multiple features with additive smooths.
*/

// %% [javascript]

// Generate data with two predictors
const n_multi_data = 100;
const X_multi = [];
const y_multi = [];
const rngMulti = createRng(2027); // seeded noise

// fill made up data
for (let i = 0; i < n_multi_data; i++) {
  const x1 = (i / (n_multi_data-1)) * 2 * Math.PI;
  const x2 = (i % 20) / 19 * Math.PI;

  X_multi.push([x1, x2]);
  y_multi.push(
    Math.sin(x1) + 0.5 * Math.cos(2 * x2) + (rngMulti.float() - 0.5) * 0.15
  );
}

// Fit GAM with multiple smooths
const gam_multi = new ds.ml.GAMRegressor({basis: 'cr', nSplines: 8, smoothMethod: 'REML'});

gam_multi.fit(X_multi, y_multi);
gam_multi.summary();

// %% [markdown]
/*
The summary shows

- that each feature gets its own smooth function: $y = f_1(x_1) + f_2(x_2)$,
- non-linear each effect in the EDF, and
- p-values test if each smooth is significant
*/

// %% [markdown]
/*
## Classification

GAMs work for classification too. Let's recover the penguins data set and preprocess it.
*/

// %% [javascript]

const penguinsResponse = await fetch(
  'https://cdn.jsdelivr.net/npm/vega-datasets@2/data/penguins.json',
);
const penguinsDataRaw = await penguinsResponse.json();
const penguinsData = penguinsDataRaw // there is a row with a "." instead of null in the Sex field
  .map(row => row.Sex === '.' ? { ...row, Sex: null } : row)
  .filter(row => row.Sex);

const prenguinsRecipe = ds.ml.recipe({
    data: penguinsData,
    X: ["Beak Length (mm)", "Flipper Length (mm)"],
    y: "Species",
  })
  .split({ ratio: 0.7, shuffle: true, seed: 42 });

const penguinsPrepped = prenguinsRecipe.prep();

// %% [markdown]
/*
Just like in the ml notebook, we must use another class of model, `ds.ml.GAMClassifier`, then use a similar approch afterwards. With three species it fits `mgcv`'s multinomial logit (`multinom`), whose smoothing parameters are estimated by REML. We keep two measurements on which the species overlap: with all four, the species are almost perfectly separated, the fitted probabilities reach 0 and 1 and the fit fails (in `mgcv` too).
*/

// %% [javascript]

// define the model
const gamClassifier = new ds.ml.GAMClassifier({
  nSplines: 8,
  basis: 'cr',
  smoothMethod: 'REML'
});

// fit
gamClassifier.fit({
  data: penguinsPrepped.train.data,
  X: penguinsPrepped.train.X,
  y: penguinsPrepped.train.y,
  encoders: penguinsPrepped.train.metadata.encoders  // Now finds encoders.y!
});

// predict
const penguinsPredSpecies = gamClassifier.predict({
  data: penguinsPrepped.test.data,
  X: penguinsPrepped.test.X
});

// compute the true test species
const penguinsTrueSpecies = penguinsPrepped.test.data.map(row => row.Species);

// confusion matrix
console.log(ds.ml.metrics.confusionMatrixText(penguinsTrueSpecies, penguinsPredSpecies));

//ds.plot.plotConfusionMatrix(penguinsTrueSpecies, penguinsPredSpecies).show(Plot)

// %% [markdown]
/*
## Practical Tips

GAMs are good at finding relationships are clearly non-linear. They are interpretable, they are amenable to statistical testing, and they are good with small sample sizes. However, there are better options when there are interactions between features (they have one function per variable, so the response to a feature is independant of the whole feature state), the number of feature grows (> 20), and when brute predictive power is all we need.

As for parameters,

`nSplines`:
- Start with 4-8
- Increase if residuals show patterns
- Too many → overfitting (use smoothness penalty!)

`smoothMethod`:
- `null`: No penalty (only if you know nSplines is right)
- `'GCV'`: General purpose, fast
- `'REML'`: When inference is critical

`basis` (as `mgcv`'s `bs`):
- `cr`: cubic regression spline, knots at quantiles of the data, the default
- `ps`: P-spline, evenly spaced knots and a difference penalty (`penaltyOrder`)
- `bs`: B-spline, evenly spaced knots and a derivative penalty (`penaltyOrder`)

`linear`: features to enter as straight-line terms, such as 0/1 indicators, which cannot carry a spline

`lambda (fixed penalty, mgcv's sp)`:
- Small (0.001-0.01): Light smoothing
- Medium (0.1-1): Moderate smoothing
- Large (10+): Heavy smoothing (almost linear)
*/
