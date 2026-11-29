// Diagnostic plots for a fitted GLM, as plot specifications like the other
// plot functions': `.show(Plot)` renders them with Observable Plot.

import { special } from '@tangent.to/proba';
import { attachShow } from './show.js';

/**
 * A plot specification: `{ type, width, height, title, subtitle, data, axes, marks }`
 * with a `show(Plot)` method; `options` (width, height, title, ...) override.
 */
function diagnosticSpec(type, { data, x, y, title, subtitle, marks }, options) {
  const { width = 640, height = 400, ...rest } = options;
  return attachShow({
    type,
    width,
    height,
    title,
    subtitle,
    data,
    axes: {
      x: { label: x, grid: true },
      y: { label: y, grid: true },
    },
    marks,
    ...rest,
  });
}

/**
 * Residuals against fitted values of a fitted `stats.GLM`, as a plot
 * specification; `.show(Plot)` renders it with Observable Plot.
 * @param {Object} model - Fitted `stats.GLM`
 * @param {Object} [options] - Merged into the specification: `width` (640), `height` (400), `title`, ...
 * @returns {Object} Plot specification with a `show(Plot)` method
 */
export function residualPlot(model, options = {}) {
  if (!model.fitted) {
    throw new Error('Model must be fitted before creating diagnostic plots');
  }

  const m = model._model;
  const data = m.fitted.map((fit, i) => ({
    fitted: fit,
    residual: m.residuals[i],
    index: i
  }));

  return diagnosticSpec('residuals', {
    data: { points: data },
    x: "Fitted values",
    y: "Residuals",
    title: "Residuals vs Fitted",
    subtitle: "Should show random scatter around zero",
    marks: [
      {type: "dot", data: "points", x: "fitted", y: "residual", fill: "steelblue", fillOpacity: 0.6},
      {type: "ruleY", y: [0], stroke: "red", strokeDasharray: "4,4"},
      {type: "linearRegressionY", data: "points", x: "fitted", y: "residual", stroke: "orange"}
    ]
  }, options);
}

/**
 * Scale-location plot (sqrt of |standardized residuals| against fitted) of a
 * fitted `stats.GLM`, as a plot specification like `residualPlot`'s.
 * @param {Object} model - Fitted `stats.GLM`
 * @param {Object} [options] - Merged into the specification, as `residualPlot`'s
 * @returns {Object} Plot specification with a `show(Plot)` method
 */
export function scaleLocationPlot(model, options = {}) {
  if (!model.fitted) {
    throw new Error('Model must be fitted before creating diagnostic plots');
  }

  const m = model._model;

  // Compute standardized residuals
  const stdResiduals = m.residuals.map((r, _i) => {
    const se = Math.sqrt(m.dispersion || 1);
    return r / se;
  });

  const data = m.fitted.map((fit, i) => ({
    fitted: fit,
    sqrtAbsStdResid: Math.sqrt(Math.abs(stdResiduals[i])),
    index: i
  }));

  return diagnosticSpec('scaleLocation', {
    data: { points: data },
    x: "Fitted values",
    y: "√|Standardized residuals|",
    title: "Scale-Location",
    subtitle: "Check homoscedasticity - line should be roughly horizontal",
    marks: [
      {type: "dot", data: "points", x: "fitted", y: "sqrtAbsStdResid", fill: "steelblue", fillOpacity: 0.6},
      {type: "linearRegressionY", data: "points", x: "fitted", y: "sqrtAbsStdResid", stroke: "red"}
    ]
  }, options);
}

/**
 * Normal Q-Q plot of a fitted `stats.GLM`'s residuals, as a plot specification like `residualPlot`'s.
 * @param {Object} model - Fitted `stats.GLM`
 * @param {Object} [options] - Merged into the specification, as `residualPlot`'s
 * @returns {Object} Plot specification with a `show(Plot)` method
 */
export function qqPlot(model, options = {}) {
  if (!model.fitted) {
    throw new Error('Model must be fitted before creating diagnostic plots');
  }

  const m = model._model;

  // Compute standardized residuals
  const stdResiduals = m.residuals.map((r, _i) => {
    const se = Math.sqrt(m.dispersion || 1);
    return r / se;
  }).sort((a, b) => a - b);

  // Generate theoretical quantiles
  const n = stdResiduals.length;
  const theoretical = stdResiduals.map((_, i) => {
    const p = (i + 0.5) / n;
    return special.normalQuantile(p);
  });

  const data = theoretical.map((t, i) => ({
    theoretical: t,
    sample: stdResiduals[i],
    index: i
  }));

  // Find range for diagonal line
  const minVal = Math.min(...theoretical, ...stdResiduals);
  const maxVal = Math.max(...theoretical, ...stdResiduals);

  return diagnosticSpec('qq', {
    data: { points: data, reference: [{x: minVal, y: minVal}, {x: maxVal, y: maxVal}] },
    x: "Theoretical quantiles",
    y: "Sample quantiles",
    title: "Normal Q-Q",
    subtitle: "Points should follow the diagonal line if residuals are normal",
    marks: [
      {type: "dot", data: "points", x: "theoretical", y: "sample", fill: "steelblue", fillOpacity: 0.6},
      {type: "line", data: "reference", x: "x", y: "y", stroke: "red", strokeDasharray: "4,4"}
    ]
  }, options);
}

/**
 * Residuals of a fitted `stats.GLM` against the observation index, the five
 * largest in absolute value labelled, as a plot specification like
 * `residualPlot`'s. Despite the name and title, neither leverage nor Cook's
 * distance is computed.
 * @param {Object} model - Fitted `stats.GLM`
 * @param {Object} [options] - Merged into the specification, as `residualPlot`'s
 * @returns {Object} Plot specification with a `show(Plot)` method
 */
export function residualsLeveragePlot(model, options = {}) {
  if (!model.fitted) {
    throw new Error('Model must be fitted before creating diagnostic plots');
  }

  const m = model._model;

  // This is a simplified version - true Cook's distance requires hat matrix
  // For now, use simple metrics
  const data = m.residuals.map((r, i) => ({
    index: i,
    residual: r,
    fitted: m.fitted[i],
    absResidual: Math.abs(r)
  }));

  // Sort by absolute residual to identify potential outliers
  const sorted = [...data].sort((a, b) => b.absResidual - a.absResidual);
  const top5 = sorted.slice(0, 5);

  return diagnosticSpec('residualsLeverage', {
    data: { points: data, largest: top5 },
    x: "Observation index",
    y: "Residuals",
    title: "Residuals vs Leverage",
    subtitle: "Labeled points are potential outliers",
    marks: [
      {type: "dot", data: "points", x: "index", y: "residual", fill: "steelblue", fillOpacity: 0.6},
      {type: "ruleY", y: [0], stroke: "red", strokeDasharray: "4,4"},
      {
        type: "text",
        data: "largest",
        x: "index",
        y: "residual",
        text: d => d.index.toString(),
        dy: -10,
        fill: "red"
      }
    ]
  }, options);
}

/**
 * The four diagnostic plots of a fitted `stats.GLM`: residual, Q-Q,
 * scale-location and residuals-leverage descriptions, in that order.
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
