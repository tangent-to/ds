// Diagnostic plots for a fitted GLM, as plot specifications like the other
// plot functions': `.show(Plot)` renders them with Observable Plot.

import { special } from '@tangent.to/proba';
import { attachShow } from './show.js';

/**
 * A plot specification: `{ type, width, height, title, subtitle, data, axes, marks }`
 * with a `show(Plot)` method; `options` (width, height, title, ...) override.
 */
function diagnosticSpec(type, { data, x, y, xDomain, yDomain, title, subtitle, marks }, options) {
  const { width = 640, height = 400, ...rest } = options;
  return attachShow({
    type,
    width,
    height,
    title,
    subtitle,
    data,
    axes: {
      x: { label: x, grid: true, ...(xDomain ? { domain: xDomain } : {}) },
      y: { label: y, grid: true, ...(yDomain ? { domain: yDomain } : {}) },
    },
    marks,
    ...rest,
  });
}

/**
 * Residuals against predicted values of a fitted `stats.GLM`, R's `plot.lm`
 * panel 1 for a `glm`: deviance residuals against the linear predictor
 * (the fitted values for a gaussian identity fit), as a plot specification;
 * `.show(Plot)` renders it with Observable Plot.
 * @param {Object} model - Fitted `stats.GLM`
 * @param {Object} [options] - Merged into the specification: `width` (640), `height` (400), `title`, ...
 * @returns {Object} Plot specification with a `show(Plot)` method; `data.points` holds
 *   `{ predicted, residual, index }` per row
 */
export function residualPlot(model, options = {}) {
  const m = fittedModel(model);
  const data = m.eta.map((eta, i) => ({
    predicted: eta,
    residual: m.devianceResiduals[i],
    index: i
  }));

  return diagnosticSpec('residuals', {
    data: { points: data },
    x: "Predicted values",
    y: "Residuals",
    title: "Residuals vs Fitted",
    subtitle: "Should show random scatter around zero",
    marks: [
      {type: "dot", data: "points", x: "predicted", y: "residual", fill: "steelblue", fillOpacity: 0.6},
      {type: "ruleY", y: [0], stroke: "red", strokeDasharray: "4,4"},
      {type: "linearRegressionY", data: "points", x: "predicted", y: "residual", stroke: "orange"}
    ]
  }, options);
}

/** The fitted model behind a `stats.GLM`, refusing an unfitted one */
function fittedModel(model) {
  if (!model.fitted) {
    throw new Error('Model must be fitted before creating diagnostic plots');
  }
  const m = model._model;
  if (!m.eta || !m.devianceResiduals) {
    throw new Error('Diagnostic plots need the residuals: fit with keepFittedValues: true');
  }
  return m;
}

/** R's ppoints(n): the probabilities of qqnorm's theoretical quantiles */
function ppoints(n) {
  const a = n <= 10 ? 3 / 8 : 1 / 2;
  return Array.from({ length: n }, (_, i) => (i + 1 - a) / (n + 1 - 2 * a));
}

/**
 * Scale-location plot of a fitted `stats.GLM`, R's `plot.lm` panel 3 for a
 * `glm`: the square root of the absolute standardized deviance residuals
 * (`rstandard`) against the linear predictor, as a plot specification like
 * `residualPlot`'s.
 * @param {Object} model - Fitted `stats.GLM`
 * @param {Object} [options] - Merged into the specification, as `residualPlot`'s
 * @returns {Object} Plot specification with a `show(Plot)` method; `data.points` holds
 *   `{ predicted, sqrtAbsStdResid, index }` per row
 */
export function scaleLocationPlot(model, options = {}) {
  const m = fittedModel(model);
  const { rstandard } = model.influence();
  const data = m.eta
    .map((eta, i) => ({ predicted: eta, sqrtAbsStdResid: Math.sqrt(Math.abs(rstandard[i])), index: i }))
    .filter((d) => Number.isFinite(d.sqrtAbsStdResid));

  return diagnosticSpec('scaleLocation', {
    data: { points: data },
    x: "Predicted values",
    y: "√|Std. deviance resid.|",
    title: "Scale-Location",
    subtitle: "Check homoscedasticity - line should be roughly horizontal",
    marks: [
      {type: "dot", data: "points", x: "predicted", y: "sqrtAbsStdResid", fill: "steelblue", fillOpacity: 0.6},
      {type: "linearRegressionY", data: "points", x: "predicted", y: "sqrtAbsStdResid", stroke: "red"}
    ]
  }, options);
}

/**
 * Normal Q-Q plot of a fitted `stats.GLM`, R's `plot.lm` panel 2 for a `glm`:
 * the standardized deviance residuals (`rstandard`) against the normal
 * quantiles at R's `ppoints(n)`, as a plot specification like `residualPlot`'s.
 * @param {Object} model - Fitted `stats.GLM`
 * @param {Object} [options] - Merged into the specification, as `residualPlot`'s
 * @returns {Object} Plot specification with a `show(Plot)` method; `data.points` holds
 *   `{ theoretical, sample, index }` per row, in increasing order
 */
export function qqPlot(model, options = {}) {
  fittedModel(model);
  const { rstandard } = model.influence();
  const sorted = rstandard
    .map((r, index) => ({ r, index }))
    .filter((d) => Number.isFinite(d.r))
    .sort((a, b) => a.r - b.r);
  const p = ppoints(sorted.length);
  const data = sorted.map((d, i) => ({ theoretical: special.normalQuantile(p[i]), sample: d.r, index: d.index }));
  const theoretical = data.map((d) => d.theoretical);
  const stdResiduals = data.map((d) => d.sample);

  // Find range for diagonal line
  const minVal = Math.min(...theoretical, ...stdResiduals);
  const maxVal = Math.max(...theoretical, ...stdResiduals);

  return diagnosticSpec('qq', {
    data: { points: data, reference: [{x: minVal, y: minVal}, {x: maxVal, y: maxVal}] },
    x: "Theoretical quantiles",
    y: "Std. deviance resid.",
    title: "Normal Q-Q",
    subtitle: "Points should follow the diagonal line if residuals are normal",
    marks: [
      {type: "dot", data: "points", x: "theoretical", y: "sample", fill: "steelblue", fillOpacity: 0.6},
      {type: "line", data: "reference", x: "x", y: "y", stroke: "red", strokeDasharray: "4,4"}
    ]
  }, options);
}

/**
 * Residuals against leverage of a fitted `stats.GLM`, as R's `plot.lm`
 * panel 5 (`which = 5`), as a plot specification like `residualPlot`'s:
 * standardized Pearson residuals (R's `rstandard(type = 'pearson')`) against
 * the hat values of the IRLS weights (R's `hatvalues()`), with the contours
 * of Cook's distance at 0.5 and 1 (`sqrt(c p (1 - h) / h)` for `p`
 * coefficients) and the three rows of largest Cook's distance (R's
 * `cooks.distance()`) labelled with their index. Rows with a hat value of 1
 * are left out, as R does. The values come from `model.influence()`.
 * @param {Object} model - Fitted `stats.GLM` (fixed effects, one response)
 * @param {Object} [options] - Merged into the specification, as `residualPlot`'s
 * @returns {Object} Plot specification with a `show(Plot)` method
 */
export function residualsLeveragePlot(model, options = {}) {
  if (!model.fitted) {
    throw new Error('Model must be fitted before creating diagnostic plots');
  }

  const { hat, rstandardPearson, cooksDistance } = model.influence();
  const p = model._model.p;
  const points = hat
    .map((h, i) => ({
      index: i,
      leverage: h,
      stdResidual: rstandardPearson[i],
      cooksDistance: cooksDistance[i],
    }))
    .filter((d) => d.leverage < 1 - 1e-10 && Number.isFinite(d.stdResidual));
  const largest = [...points].sort((a, b) => b.cooksDistance - a.cooksDistance).slice(0, 3);

  // R's limits: x from 0 to the largest hat value, y the residuals' range
  // extended by 8%; the contours are clipped to them
  const hMax = Math.max(...points.map((d) => d.leverage));
  const rMin = Math.min(...points.map((d) => d.stdResidual));
  const rMax = Math.max(...points.map((d) => d.stdResidual));
  const pad = 0.08 * (rMax - rMin);
  const hMin = Math.min(...points.map((d) => d.leverage), hMax / 100);
  const grid = Array.from({ length: 101 }, (_, k) => hMin + (hMax - hMin) * k / 100).filter((h) => h > 0);
  const cook = [];
  const cookLabels = [];
  for (const level of [0.5, 1]) {
    for (const sign of [1, -1]) {
      const series = `${level}${sign > 0 ? '+' : '-'}`;
      for (const h of grid) cook.push({ leverage: h, stdResidual: sign * Math.sqrt(level * p * (1 - h) / h), level, series });
      const end = cook[cook.length - 1];
      if (Math.abs(end.stdResidual) <= Math.max(Math.abs(rMin), Math.abs(rMax)) + pad) {
        cookLabels.push({ ...end, label: String(level) });
      }
    }
  }

  return diagnosticSpec('residualsLeverage', {
    data: { points, largest, cook, cookLabels },
    x: "Leverage",
    y: "Std. Pearson resid.",
    xDomain: [0, hMax],
    yDomain: [rMin - pad, rMax + pad],
    title: "Residuals vs Leverage",
    subtitle: "Dashed: Cook's distance 0.5 and 1; labelled: the three largest Cook's distances",
    marks: [
      {type: "ruleY", y: [0], stroke: "gray", strokeDasharray: "2,3"},
      {type: "line", data: "cook", x: "leverage", y: "stdResidual", z: "series", stroke: "red", strokeDasharray: "4,4",
        clip: true},
      {type: "text", data: "cookLabels", x: "leverage", y: "stdResidual", text: "label", fill: "red", dx: 8},
      {type: "dot", data: "points", x: "leverage", y: "stdResidual", fill: "steelblue", fillOpacity: 0.6},
      {
        type: "text",
        data: "largest",
        x: "leverage",
        y: "stdResidual",
        text: d => d.index.toString(),
        dy: -10,
        fill: "red"
      }
    ]
  }, options);
}

/**
 * The four diagnostic plots of a fitted `stats.GLM`: residual, Q-Q,
 * scale-location and residuals-leverage (R's `plot.lm` panel 5)
 * descriptions, in that order.
 * @param {Object} model - Fitted `stats.GLM`
 * @param {{width?: number, height?: number}} [options]
 * @returns {Array<Object>} Four plot specifications, each with a `show(Plot)` method
 */
export function diagnosticDashboard(model, options = {}) {
  const size = {};
  if (options.width !== undefined) size.width = options.width;
  if (options.height !== undefined) size.height = options.height;
  return [
    residualPlot(model, size),
    qqPlot(model, size),
    scaleLocationPlot(model, size),
    residualsLeveragePlot(model, size)
  ];
}

/**
 * Predicted response across one predictor, the others at their means, over
 * the observed data, as a plot specification like `residualPlot`'s.
 * @param {Object} model - Fitted `stats.GLM` (numeric predictors)
 * @param {string} variable - Predictor name
 * @param {Array<Object>} data - Rows the model was fitted on
 * @param {Object} [options] - Merged into the specification, as `residualPlot`'s; `grid` (50) is the number of
 *   predictor values predicted
 * @returns {Object} Plot specification with a `show(Plot)` method
 */
export function effectPlot(model, variable, data, options = {}) {
  if (!model.fitted) {
    throw new Error('Model must be fitted before creating effect plots');
  }

  const { grid = 50, _confidence = 0.95, ...plotOptions } = options;

  // Find the column index for this variable
  const colIdx = model._columnsX ? model._columnsX.indexOf(variable) : -1;

  if (colIdx === -1) {
    throw new Error(`Variable ${variable} not found in model`);
  }

  // Get range of variable
  const values = data.map(d => d[variable]);
  const min = Math.min(...values);
  const max = Math.max(...values);

  // Generate grid of values
  const gridValues = Array.from({ length: grid }, (_, i) => {
    return min + (max - min) * i / (grid - 1);
  });

  // Generate predictions holding other variables at their means
  const otherMeans = model._columnsX
    .filter((_, i) => i !== colIdx)
    .map((col, _i) => {
      const vals = data.map(d => d[col]);
      return vals.reduce((sum, v) => sum + v, 0) / vals.length;
    });

  const predictions = gridValues.map(val => {
    const X = model._columnsX.map((_col, i) =>
      i === colIdx ? val : otherMeans[i < colIdx ? i : i - 1]
    );
    return { [variable]: val, prediction: model.predict([X])[0] };
  });

  // Add original data points
  const dataPoints = data.map(d => ({
    [variable]: d[variable],
    observed: d[model._columnY]
  }));

  return diagnosticSpec('effect', {
    data: { observed: dataPoints, predictions },
    x: variable,
    y: model._columnY || "Response",
    title: `Effect of ${variable}`,
    subtitle: "Marginal effect holding other variables constant",
    marks: [
      {type: "dot", data: "observed", x: variable, y: "observed", fill: "steelblue", fillOpacity: 0.3},
      {type: "line", data: "predictions", x: variable, y: "prediction", stroke: "red", strokeWidth: 2}
    ]
  }, plotOptions);
}

/**
 * Partial residual (component + residual) plot of one predictor of a fitted
 * `stats.GLM`, as a plot specification like `residualPlot`'s.
 * @param {Object} model - Fitted `stats.GLM`
 * @param {string} variable - Predictor name
 * @param {number[][]} X - Predictor matrix the model was fitted on, columns in the model's order
 * @param {Object} [options] - Merged into the specification, as `residualPlot`'s
 * @returns {Object} Plot specification with a `show(Plot)` method
 */
export function partialResidualPlot(model, variable, X, options = {}) {
  if (!model.fitted) {
    throw new Error('Model must be fitted before creating partial residual plots');
  }

  const m = model._model;
  const colIdx = model._columnsX ? model._columnsX.indexOf(variable) : -1;

  if (colIdx === -1) {
    throw new Error(`Variable ${variable} not found in model`);
  }

  // Compute partial residuals: residuals + β_j * x_j
  const coefIdx = model._model.intercept ? colIdx + 1 : colIdx;
  const beta = m.coefficients[coefIdx];

  const data = X.map((row, i) => ({
    x: row[colIdx],
    partialResidual: m.residuals[i] + beta * row[colIdx],
    index: i
  }));

  return diagnosticSpec('partialResidual', {
    data: { points: data },
    x: variable,
    y: "Partial residual",
    title: `Partial Residual Plot: ${variable}`,
    subtitle: "Check linearity assumption for this predictor",
    marks: [
      {type: "dot", data: "points", x: "x", y: "partialResidual", fill: "steelblue", fillOpacity: 0.6},
      {type: "linearRegressionY", data: "points", x: "x", y: "partialResidual", stroke: "red"}
    ]
  }, options);
}
