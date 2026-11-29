// Cross-validation and search with `workers`: nn-backed fold fits go through
// nn.fitMany (nn >= 0.2) and must equal the sequential path bit for bit. With
// an nn that has no fitMany (0.1.x), the same tests exercise the fallback,
// which fits one after another here; only the "uses fitMany" checks skip.
import nn from '@tangent.to/nn';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ml, stats } from '../src/index.js';

const { MLPRegressor, Pipeline, GridSearchCV, KNNRegressor, validation, tuning, metrics } = ml;
const { StandardScaler } = ml.preprocessing;
const hasFitMany = typeof nn.fitMany === 'function';

const X = Array.from({ length: 36 }, (_, i) => [i / 9, Math.sin(i), Math.cos(i / 3)]);
const y = X.map(([a, b, c]) => 1 + 2 * a - b + 0.5 * c * c);
const folds = validation.kFold(X, y, 4, true);
const settings = { layerSizes: [3, 4, 1], epochs: 25, batchSize: 6, learningRate: 0.02, seed: 11 };

// The fold models a fitFn builds (not the searches' refits on all rows), in
// build order, to compare the fitted models
const track = (list, Xt, estimator) => (Xt.length < X.length && list.push(estimator), estimator);
const fitted = (list) => list.map((e) => JSON.stringify(e.toJSON()));
const mlpFit = (list) => (Xt, yt, params = {}) =>
  track(list, Xt, new MLPRegressor({ ...settings, ...params })).fit(Xt, yt);
const pipelineFit = (list) => (Xt, yt, params = {}) =>
  track(list, Xt, new Pipeline([new StandardScaler(), new MLPRegressor({ ...settings, ...params })])).fit(Xt, yt);
const scoreFn = (model, Xt, yt) => -metrics.mse(yt, model.predict(Xt));

/** Run `fn(workers)` sequentially and with workers; return both results and fitted models. */
async function both(build, fn) {
  const seqModels = [];
  const parModels = [];
  const sequential = fn(build(seqModels), undefined);
  expect(sequential).not.toBeInstanceOf(Promise);
  const pending = fn(build(parModels), 2);
  expect(pending).toBeInstanceOf(Promise);
  const parallel = await pending;
  return { sequential, parallel, seqModels: fitted(seqModels), parModels: fitted(parModels) };
}

afterEach(() => vi.restoreAllMocks());

describe('crossValidate with workers', () => {
  it('gives the sequential fold models and scores bit for bit (MLPRegressor and Pipeline)', async () => {
    for (const build of [mlpFit, pipelineFit]) {
      const r = await both(build, (fitFn, workers) =>
        validation.crossValidate(fitFn, scoreFn, X, y, folds, { workers }));
      expect(r.parallel).toEqual(r.sequential);
      r.parallel.scores.forEach((s, i) => expect(Object.is(s, r.sequential.scores[i])).toBe(true));
      expect(r.parModels).toEqual(r.seqModels);
      expect(r.seqModels).toHaveLength(4);
    }
  });

  it.skipIf(!hasFitMany)('fits the folds through nn.fitMany in workers', async () => {
    const spy = vi.spyOn(nn, 'fitMany');
    await validation.crossValidate(mlpFit([]), scoreFn, X, y, { folds, workers: 2 });
    expect(spy).toHaveBeenCalledTimes(1);
    const [jobs, options] = spy.mock.calls[0];
    expect(jobs).toHaveLength(4);
    expect(options).toEqual({ workers: 2 });
    expect((await spy.mock.results[0].value).workers).toBe(2);
  });

  it('falls back to fits in this thread when nn has no fitMany', async () => {
    const fitMany = nn.fitMany;
    delete nn.fitMany;
    try {
      const r = await both(mlpFit, (fitFn, workers) =>
        validation.crossValidate(fitFn, scoreFn, X, y, folds, { workers }));
      expect(r.parallel).toEqual(r.sequential);
      expect(r.parModels).toEqual(r.seqModels);
    } finally {
      if (fitMany) nn.fitMany = fitMany;
    }
  });

  it('leaves workers: 1 and other estimators on the sequential path', async () => {
    const spy = hasFitMany ? vi.spyOn(nn, 'fitMany') : null;
    const one = validation.crossValidate(mlpFit([]), scoreFn, X, y, folds, { workers: 1 });
    expect(one).not.toBeInstanceOf(Promise);
    expect(one).toEqual(validation.crossValidate(mlpFit([]), scoreFn, X, y, folds));

    const knn = (Xt, yt) => new KNNRegressor({ k: 3 }).fit(Xt, yt);
    const glm = (Xt, yt) => new stats.GLM().fit(Xt, yt);
    for (const fitFn of [knn, glm]) {
      const sequential = validation.crossValidate(fitFn, scoreFn, X, y, folds);
      expect(await validation.crossValidate(fitFn, scoreFn, X, y, folds, { workers: 'auto' })).toEqual(sequential);
    }
    if (spy) expect(spy).not.toHaveBeenCalled();
  });

  it('refits here when fitFn uses its model before returning, and rejects bad worker counts', async () => {
    const eager = (Xt, yt) => {
      const model = new MLPRegressor(settings).fit(Xt, yt);
      model.predict(Xt.slice(0, 1));
      return model;
    };
    const sequential = validation.crossValidate(eager, scoreFn, X, y, folds);
    expect(await validation.crossValidate(eager, scoreFn, X, y, folds, { workers: 2 })).toEqual(sequential);
    expect(() => validation.crossValidate(mlpFit([]), scoreFn, X, y, folds, { workers: 0 }))
      .toThrow(/workers must be a positive integer or 'auto'/);
  });

  it('takes workers from the descriptor options', async () => {
    const data = X.map(([a, b, c], i) => ({ a, b, c, y: y[i] }));
    const descriptor = { data, X: ['a', 'b', 'c'], y: 'y' };
    const sequential = validation.crossValidate(mlpFit([]), scoreFn, descriptor, { folds });
    const parallel = await validation.crossValidate(mlpFit([]), scoreFn, descriptor, { folds, workers: 2 });
    expect(parallel.scores).toEqual(sequential.scores);
  });
});

describe('searches with workers', () => {
  const grid = { learningRate: [0.01, 0.05], epochs: [10, 20] };

  it('tuning.GridSearchCV and RandomSearchCV match the sequential search bit for bit', async () => {
    const quiet = { folds, verbose: false };
    const r = await both(pipelineFit, (fitFn, workers) =>
      tuning.GridSearchCV(fitFn, scoreFn, X, y, grid, { ...quiet, workers }));
    expect(r.parallel.results).toEqual(r.sequential.results);
    expect(r.parallel.bestParams).toEqual(r.sequential.bestParams);
    expect(r.parallel.bestScore).toBe(r.sequential.bestScore);
    expect(JSON.stringify(r.parallel.bestModel.toJSON())).toBe(JSON.stringify(r.sequential.bestModel.toJSON()));
    expect(r.parModels).toHaveLength(16);
    expect(r.parModels).toEqual(r.seqModels);

    const space = { learningRate: tuning.distributions.uniform(0.005, 0.05), epochs: tuning.distributions.choice([10, 15]) };
    const random = await both(mlpFit, (fitFn, workers) =>
      tuning.RandomSearchCV(fitFn, scoreFn, X, y, space, { ...quiet, nIter: 3, seed: 5, workers }));
    expect(random.parallel.results).toEqual(random.sequential.results);
    expect(JSON.stringify(random.parallel.bestModel.toJSON())).toBe(JSON.stringify(random.sequential.bestModel.toJSON()));
  });

  it('records a failing candidate as the sequential search does', async () => {
    const badGrid = { optimizer: ['adam', 'nope'] };
    const quiet = { folds, verbose: false };
    const sequential = tuning.GridSearchCV(mlpFit([]), scoreFn, X, y, badGrid, quiet);
    const parallel = await tuning.GridSearchCV(mlpFit([]), scoreFn, X, y, badGrid, { ...quiet, workers: 2 });
    expect(sequential.results[1].error).toBeTruthy();
    expect(parallel.results).toEqual(sequential.results);
  });

  it('the GridSearchCV estimator takes workers and fit resolves to it', async () => {
    const make = (workers) => new GridSearchCV(
      (params) => new MLPRegressor({ ...settings, ...params }),
      grid,
      (yt, yp) => -metrics.mse(yt, yp),
      folds,
      { workers },
    );
    const sequential = make().fit(X, y);
    const search = make(2);
    const parallel = await search.fit(X, y);
    expect(parallel).toBe(search);
    expect(parallel.cvResults).toEqual(sequential.cvResults);
    expect(parallel.bestParams).toEqual(sequential.bestParams);
    expect(parallel.predict(X)).toEqual(sequential.predict(X));
  });
});
