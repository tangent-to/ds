import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { GridSearchCV } from '../src/ml/pipeline.js';
import { BranchPipeline } from '../src/pipeline/BranchPipeline.js';
import * as ml from '../src/ml/index.js';
import * as mva from '../src/mva/index.js';
import * as stats from '../src/stats/index.js';
import { decodeState, encodeState } from '../src/core/estimators/state.js';

const { DecisionTreeClassifier, KNNClassifier, metrics } = ml;
const { GLM } = stats;

// Penguins and scikit-learn's VotingClassifier(voting='hard') on fixed branch
// predictions (tests_compare-to-python/classifiers_reference.py)
const ref = JSON.parse(readFileSync(new URL('./fixtures/classifiers-sklearn.json', import.meta.url), 'utf8'));
const table = { X: ref.features, y: 'species' };

describe('GridSearchCV (pipeline)', () => {
  it('should accept table descriptors for fit()', () => {
    const data = [
      { feature: 1, target: 1 },
      { feature: 2, target: 2 },
      { feature: 3, target: 3 },
      { feature: 4, target: 4 },
    ];

    const grid = new GridSearchCV(
      (params) => ({
        offset: params.offset,
        mean: 0,
        fit(X, y) {
          this.mean = y.reduce((sum, val) => sum + val, 0) / y.length;
          return this;
        },
        predict(X) {
          return X.map(() => this.mean + this.offset);
        },
      }),
      { offset: [0, 0.5] },
      (yTrue, yPred) => -yTrue.reduce((acc, val, idx) => acc + Math.abs(val - yPred[idx]), 0),
      2,
    );

    grid.fit({ data, X: ['feature'], y: 'target' });

    expect(grid.bestParams).toHaveProperty('offset');
    expect(grid.bestEstimator).not.toBeNull();
    const preds = grid.predict([[10]]);
    expect(Array.isArray(preds)).toBe(true);
    expect(preds).toHaveLength(1);
  });

  it('should spread fold remainders evenly and reuse one split across candidates', () => {
    const X = [[1], [2], [3], [4], [5], [6], [7]];
    const y = [1, 2, 3, 4, 5, 6, 7];
    const seenByOffset = new Map();

    const grid = new GridSearchCV(
      (params) => ({
        offset: params.offset,
        fit(_X, yTrain) {
          if (yTrain.length < y.length) {
            if (!seenByOffset.has(params.offset)) {
              seenByOffset.set(params.offset, []);
            }
            seenByOffset.get(params.offset).push(yTrain);
          }
          return this;
        },
        predict(XTest) {
          return XTest.map(([v]) => v + this.offset);
        },
      }),
      { offset: [0, 1] },
      (yTrue, yPred) => -yTrue.reduce((acc, v, i) => acc + Math.abs(v - yPred[i]), 0),
      3,
    );

    grid.fit(X, y);

    const baseline = seenByOffset.get(0);
    // 7 samples across 3 folds => test sizes [3, 2, 2], train sizes [4, 5, 5]
    expect(baseline.map((arr) => arr.length)).toEqual([4, 5, 5]);
    expect(seenByOffset.get(1)).toEqual(baseline);
  });
});

describe('GridSearchCV (pipeline) on a table with a label column predicts labels', () => {
  // scikit-learn's GridSearchCV over KNeighborsClassifier, unshuffled KFold
  // (tests_compare-to-python/classifiers_reference.py)
  const g = ref.gridSearch;
  const testX = ref.test.map((r) => ref.features.map((f) => r[f]));

  it('KNN: sklearn\'s fold scores, best k and predictions, from a table or arrays', () => {
    const search = new GridSearchCV((p) => new KNNClassifier(p), g.grid, metrics.accuracy, g.folds)
      .fit({ ...table, data: ref.train });
    expect(search.cvResults.map((r) => r.meanScore)).toEqual(g.meanScores);
    expect(search.bestParams).toEqual({ k: g.bestK });
    expect(search.predict({ data: ref.test })).toEqual(g.predicted);
    expect(search.predict(testX)).toEqual(g.predicted);
  });

  it('GLM (multinomial or one-vs-rest): the classes, not their codes', () => {
    const search = new GridSearchCV(
      (p) => new GLM({ family: 'binomial', ...p }), { multiclass: ['multinomial', 'ovr'] }, metrics.accuracy, 3,
    ).fit({ ...table, data: ref.train });
    const predicted = search.predict({ data: ref.test });
    expect(new Set(predicted)).toEqual(new Set(['Adelie', 'Chinstrap', 'Gentoo']));
    const direct = new GLM({ family: 'binomial', ...search.bestParams }).fit({ ...table, data: ref.train });
    expect(predicted).toEqual(direct.predict({ data: ref.test }));
  });
});

describe('BranchPipeline vote combiners', () => {
  // A branch that predicts fixed labels
  const fixed = (labels) => ({ fit() { return this; }, predict: () => labels });

  it.each(ref.vote.map((c) => [`${c.predictions[0].length} branches, weights ${JSON.stringify(c.weights)}`, c]))(
    'match sklearn VotingClassifier(voting="hard"), ties included: %s',
    (_name, c) => {
      const branches = Object.fromEntries(c.predictions[0].map((_, j) => [`b${j}`, fixed(c.predictions.map((row) => row[j]))]));
      const pipe = new BranchPipeline({ branches, combiner: c.weights ? 'weighted_vote' : 'vote', weights: c.weights });
      const X = c.predictions.map((_, i) => [i]);
      pipe.fit(X);
      expect(pipe.predict(X)).toEqual(c.combined);
    },
  );

  it('keep numeric labels numbers', () => {
    const pipe = new BranchPipeline({
      branches: { a: fixed([1, 2, 2.5]), b: fixed([1, 3, 2.5]), c: fixed([0, 3, -1]) },
      combiner: 'vote',
    });
    pipe.fit([[0], [1], [2]]);
    expect(pipe.predict([[0], [1], [2]])).toEqual([1, 3, 2.5]);
  });

  it('vote the species of fitted classifiers, on a table', () => {
    const pipe = new BranchPipeline({
      branches: {
        knn1: new KNNClassifier({ k: 1 }),
        knn7: new KNNClassifier({ k: 7 }),
        tree: new DecisionTreeClassifier({ maxDepth: 3 }),
      },
      combiner: 'weighted_vote',
      weights: [1, 2, 2],
    });
    pipe.fit({ ...table, data: ref.train });
    const predicted = pipe.predict({ data: ref.test });
    expect(predicted).toHaveLength(ref.test.length);
    const all = pipe.predictAll({ data: ref.test });
    const weights = { knn1: 1, knn7: 2, tree: 2 };
    predicted.forEach((label, i) => {
      const votes = {};
      for (const [name, w] of Object.entries(weights)) votes[all[name][i]] = (votes[all[name][i]] || 0) + w;
      const top = Math.max(...Object.values(votes));
      // A tie goes to the first label in sort order
      expect(label).toBe(Object.keys(votes).filter((k) => votes[k] === top).sort()[0]);
    });
    expect(predicted.filter((p, i) => p === ref.test[i].species).length).toBeGreaterThan(ref.test.length * 0.8);
  });
});

// Every estimator with toJSON/fromJSON: restored from its JSON text, it gives
// the same predictions, probabilities, transforms or results, to the bit
describe('every estimator round-trips through JSON', () => {
  const toX = (rows) => rows.map((r) => ref.features.map((f) => r[f]));
  const X = toX(ref.train);
  const Xt = toX(ref.test);
  const species = ref.train.map((r) => r.species);
  const depth = ref.train.map((r) => r.bill_depth_mm);
  const tableFit = { ...table, data: ref.train };
  const tableTest = { data: ref.test };
  const classify = (x) => (m) => ({ predict: m.predict(x), proba: m.predictProba(x) });
  const cases = {
    'DecisionTreeClassifier (table)': [() => new ml.DecisionTreeClassifier({ maxDepth: 4 }).fit(tableFit), classify(tableTest)],
    'DecisionTreeClassifier (arrays)': [() => new ml.DecisionTreeClassifier({ maxDepth: 4 }).fit(X, species), classify(Xt)],
    DecisionTreeRegressor: [() => new ml.DecisionTreeRegressor({ maxDepth: 4 }).fit(X, depth), (m) => m.predict(Xt)],
    'RandomForestClassifier (table)': [() => new ml.RandomForestClassifier({ nEstimators: 7, seed: 2 }).fit(tableFit),
      classify(tableTest)],
    'RandomForestClassifier (arrays)': [() => new ml.RandomForestClassifier({ nEstimators: 7, seed: 2 }).fit(X, species),
      classify(Xt)],
    RandomForestRegressor: [() => new ml.RandomForestRegressor({ nEstimators: 7, seed: 2 }).fit(X, depth), (m) => m.predict(Xt)],
    GradientBoostingClassifier: [() => new ml.GradientBoostingClassifier({ nEstimators: 10, seed: 2 }).fit(tableFit),
      classify(tableTest)],
    GradientBoostingRegressor: [() => new ml.GradientBoostingRegressor({ nEstimators: 10, seed: 2 }).fit(X, depth),
      (m) => m.predict(Xt)],
    'KNNClassifier (table)': [() => new ml.KNNClassifier({ k: 5 }).fit(tableFit),
      (m) => ({ ...classify(tableTest)(m), neighbours: m.kneighbors(Xt) })],
    'KNNClassifier (arrays, distance weights)': [() => new ml.KNNClassifier({ k: 5, weights: 'distance' }).fit(X, species),
      classify(Xt)],
    KNNRegressor: [() => new ml.KNNRegressor({ k: 3 }).fit(X, depth), (m) => m.predict(Xt)],
    'GAMClassifier (three classes)': [() => new ml.GAMClassifier().fit(tableFit),
      (m) => ({ ...classify(tableTest)(m), summary: m.summary() })],
    'GAMClassifier (boolean labels, ps basis)': [() => new ml.GAMClassifier({ basis: 'ps', nSplines: 6 })
      .fit(X, species.map((s) => s === 'Adelie')), classify(Xt)],
    GAMRegressor: [() => new ml.GAMRegressor({ basis: 'bs', nSplines: 6 }).fit(X, depth),
      (m) => ({ predict: m.predict(Xt), interval: m.predictWithInterval(Xt), summary: m.summary() })],
    PolynomialRegressor: [() => new ml.PolynomialRegressor({ degree: 2 }).fit(X.map((r) => r[0]), depth),
      (m) => m.predict(Xt.map((r) => r[0]))],
    GaussianProcessRegressor: [() => new ml.GaussianProcessRegressor().fit(X.slice(0, 40), depth.slice(0, 40)),
      (m) => m.predict(Xt.slice(0, 10))],
    MLPRegressor: [() => new ml.MLPRegressor({ hiddenLayers: [4], epochs: 5, seed: 1 }).fit(X, depth), (m) => m.predict(Xt)],
    KMeans: [() => new ml.KMeans({ k: 3, seed: 1 }).fit(X), (m) => m.predict(Xt)],
    DBSCAN: [() => new ml.DBSCAN({ eps: 1, minSamples: 4 }).fit(X), (m) => ({ labels: m.labels, predict: m.predict(Xt) })],
    HDBSCAN: [() => new ml.HDBSCAN({ minClusterSize: 10 }).fit(X), (m) => ({ labels: m.labels, p: m.probabilities })],
    HCA: [() => new ml.HCA().fit(X.slice(0, 30)), (m) => m.cut(3)],
    ConsensusCluster: [() => new ml.ConsensusCluster({ estimators: [new ml.KMeans({ k: 3, seed: 1 }), new ml.KMeans({ k: 4, seed: 2 })] })
      .fit(X.slice(0, 40)), (m) => ({ labels: m.labels, strength: m.getConsensusStrength() })],
    PCA: [() => new mva.PCA().fit(X), (m) => m.transform(Xt)],
    LDA: [() => new mva.LDA().fit(tableFit), (m) => ({ predict: m.predict(tableTest), transform: m.transform(tableTest) })],
    CCA: [() => new mva.CCA().fit(X.map((r) => [r[0]]), X.map((r) => [r[1]])),
      (m) => m.transform(Xt.map((r) => [r[0]]), Xt.map((r) => [r[1]]))],
    RDA: [() => new mva.RDA().fit(X.map((r) => [r[0], 2 * r[1] + r[0]]), X.map((r) => [r[1]])), (m) => m.summary()],
    'GLM (binomial, labels)': [() => new GLM({ family: 'binomial' }).fit(X, species.map((s) => (s === 'Gentoo' ? 'G' : 'other'))),
      (m) => m.predict(Xt)],
    'GLM (multinomial)': [() => new GLM({ family: 'binomial', multiclass: 'multinomial' }).fit(X, species),
      (m) => ({ classes: m.predict(Xt), proba: m.predict(Xt, { type: 'proba' }) })],
    'GLM (one-vs-rest, table)': [() => new GLM({ family: 'binomial', multiclass: 'ovr' }).fit(tableFit),
      (m) => ({ classes: m.predict(tableTest), proba: m.predict(tableTest, { type: 'proba' }) })],
    StandardScaler: [() => new ml.preprocessing.StandardScaler().fit(X), (m) => m.transform(Xt)],
    'Pipeline (scaler, KNN)': [() => new ml.Pipeline([new ml.preprocessing.StandardScaler(), new ml.KNNClassifier({ k: 3 })])
      .fit(X, species), (m) => m.predict(Xt)],
    BranchPipeline: [() => new ml.BranchPipeline({
      branches: {
        knn: new ml.KNNClassifier({ k: 3 }),
        tree: new ml.DecisionTreeClassifier({ maxDepth: 3 }),
        forest: new ml.RandomForestClassifier({ nEstimators: 3, seed: 1 }),
      },
      combiner: 'weighted_vote',
      weights: [1, 2, 1],
    }).fit(X, species), (m) => ({ predict: m.predict(Xt), all: m.predictAll(Xt) })],
    GridSearchCV: [() => new ml.GridSearchCV((p) => new ml.KNNClassifier(p), { k: [3, 5] }, metrics.accuracy, 3).fit(tableFit),
      (m) => ({ table: m.predict(tableTest), arrays: m.predict(Xt), results: m.getResults() })],
    OneSampleTTest: [() => new stats.OneSampleTTest().fit(depth.slice(0, 30)), (m) => m.summary()],
    TwoSampleTTest: [() => new stats.TwoSampleTTest().fit(depth.slice(0, 30), depth.slice(100, 130)), (m) => m.summary()],
    OneWayAnova: [() => new stats.OneWayAnova().fit([depth.slice(0, 20), depth.slice(100, 120), depth.slice(200, 220)]),
      (m) => m.summary()],
    ChiSquareTest: [() => new stats.ChiSquareTest().fit([10, 20, 30], [20, 20, 20]), (m) => m.summary()],
    TukeyHSD: [() => new stats.TukeyHSD().fit([depth.slice(0, 20), depth.slice(100, 120), depth.slice(200, 220)]),
      (m) => m.summary()],
  };

  it.each(Object.keys(cases))('%s', (name) => {
    const [fit, outputs] = cases[name];
    const model = fit();
    const restored = model.constructor.fromJSON(JSON.parse(JSON.stringify(model)));
    expect(restored.constructor).toBe(model.constructor);
    expect(outputs(restored)).toEqual(outputs(model));
  });

  it('save() and load() round-trip as toJSON and fromJSON', () => {
    const forest = new ml.RandomForestClassifier({ nEstimators: 5, seed: 1 }).fit(tableFit);
    const restored = ml.RandomForestClassifier.load(forest.save());
    expect(restored.predict(tableTest)).toEqual(forest.predict(tableTest));
    expect(restored.predictProba(tableTest)).toEqual(forest.predictProba(tableTest));
  });

  it('preserves field names that are also inherited object properties', () => {
    const forest = new ml.RandomForestClassifier({ nEstimators: 5, seed: 1 }).fit(tableFit);
    forest.params.metadata = JSON.parse('{"__proto__":{"label":"value"},"constructor":"metadata"}');
    const restored = ml.RandomForestClassifier.load(forest.save());
    expect(restored.params.metadata).toEqual(forest.params.metadata);
    expect(Object.getPrototypeOf(restored.params.metadata)).toBe(Object.prototype);
    expect(restored.params.metadata.__proto__).toEqual({ label: 'value' });
  });

  it('a restored GridSearchCV predicts but cannot be fit again (its functions are not saved)', () => {
    const [fit] = cases.GridSearchCV;
    const restored = ml.GridSearchCV.fromJSON(JSON.parse(JSON.stringify(fit())));
    expect(() => restored.fit(tableFit)).toThrow(/restored from JSON/);
  });

  it('a parameter that is a function cannot be saved', () => {
    const custom = new ml.KNNClassifier({ k: 3, metric: (a, b) => Math.abs(a[0] - b[0]) }).fit(X, species);
    expect(() => JSON.stringify(custom)).toThrow(/'metric' is a function/);
    const vote = new ml.BranchPipeline({ branches: { knn: new ml.KNNClassifier() }, combiner: (r) => r[0].predictions });
    expect(() => JSON.stringify(vote)).toThrow(/'combiner' is a function/);
  });

  it('keeps the numbers JSON cannot hold, and Maps, Sets and typed arrays', () => {
    const value = {
      nan: NaN, inf: Infinity, ninf: -Infinity, nzero: -0, missing: undefined, list: [1, NaN, undefined],
      map: new Map([['a', 1], [2, NaN]]), set: new Set(['x', 3]), typed: Float64Array.of(1.5, -Infinity),
      tagged: { $ds: 'not a tag' },
    };
    const back = decodeState(JSON.parse(JSON.stringify(encodeState(value))));
    expect(back).toEqual(value);
    expect(Object.is(back.nzero, -0)).toBe(true);
    expect(back.typed).toBeInstanceOf(Float64Array);
  });
});
