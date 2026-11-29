/**
 * Fits that cross-validation and search can run in workers.
 *
 * `crossValidate` and the searches take a `fitFn` that builds and fits a
 * model. With `workers`, they call it inside `collectFits`: an nn-backed
 * estimator (MLPRegressor, also as a Pipeline step) then builds its network
 * and hands the fit over as a job instead of running it. `runFits` fits the
 * jobs with `nn.fitMany`, each model bit for bit what a fit in this thread
 * gives, or one after another in this thread when nn has no `fitMany`
 * (before nn 0.2). Other estimators fit as usual, inside `fitFn`.
 * @private
 */

import nn from '@tangent.to/nn';

let pending = null;

/**
 * Called by an nn-backed estimator in place of its fit. Returns false outside
 * `collectFits`, and the estimator fits now.
 * @param {{model: Object, X: Array, y: Array, options: Object, finish: Function}} job
 *   `finish(history)` completes the estimator once the model is fitted
 */
export function deferFit(job) {
  if (!pending) return false;
  pending.push(job);
  return true;
}

/** Run `fn`, collecting the nn fits it defers: `{ value, jobs }`. */
export function collectFits(fn) {
  const outer = pending;
  pending = [];
  try {
    const value = fn();
    return { value, jobs: pending };
  } finally {
    pending = outer;
  }
}

/** Whether `workers` asks for parallel fits; 1 or nothing means the sequential path. */
export function wantsWorkers(workers, context) {
  if (workers === undefined || workers === null || workers === 1) return false;
  if (workers === 'auto' || (Number.isInteger(workers) && workers > 1)) return true;
  throw new Error(`${context}: workers must be a positive integer or 'auto', got ${workers}`);
}

/** Fit the collected jobs, in workers when nn has `fitMany`, and complete their estimators. */
export async function runFits(jobs, workers) {
  if (jobs.length === 0) return;
  const histories = typeof nn.fitMany === 'function'
    ? await nn.fitMany(jobs.map(({ model, X, y, options }) => ({ model, X, y, options })), { workers })
    : jobs.map(({ model, X, y, options }) => model.fitSync(X, y, options));
  jobs.forEach((job, i) => job.finish(histories[i]));
}
