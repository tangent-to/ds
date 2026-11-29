import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { recipe } from '../src/ml/recipe.js';
import {
  LabelEncoder,
  MinMaxScaler,
  OneHotEncoder,
  PolynomialFeatures,
  StandardScaler,
} from '../src/ml/preprocessing.js';

describe('Preprocessing', () => {
  describe('StandardScaler', () => {
    it('should scale to zero mean and unit variance', () => {
      const scaler = new StandardScaler();
      const X = [[1, 2], [3, 4], [5, 6]];

      scaler.fit(X);
      const Xscaled = scaler.transform(X);

      expect(Xscaled.length).toBe(3);
      expect(scaler.means.length).toBe(2);
    });

    it('should accept table descriptors and return scaled rows', () => {
      const scaler = new StandardScaler();
      const data = [
        { a: 1, b: 10, species: 'x' },
        { a: 2, b: 20, species: 'y' },
        { a: 3, b: 30, species: 'z' },
      ];

      scaler.fit({ data, columns: ['a', 'b'] });
      const result = scaler.transform({ data, columns: ['a', 'b'] });

      expect(result.columns).toEqual(['a', 'b']);
      expect(result.data).toHaveLength(3);
      expect(result.data[0].species).toBe('x');
      expect(Array.isArray(result.X)).toBe(true);
    });
  });

  describe('MinMaxScaler', () => {
    it('should scale to [0, 1]', () => {
      const scaler = new MinMaxScaler();
      const X = [[1], [2], [3]];

      scaler.fit(X);
      const Xscaled = scaler.transform(X);

      expect(Xscaled[0][0]).toBe(0);
      expect(Xscaled[2][0]).toBe(1);
    });
  });

  describe('LabelEncoder', () => {
    it('should encode labels to indices', () => {
      const encoder = new LabelEncoder();
      const y = ['cat', 'dog', 'cat', 'bird'];

      encoder.fit(y);
      const yEncoded = encoder.transform(y);

      expect(yEncoded.length).toBe(4);
      expect(yEncoded[0]).toBe(yEncoded[2]); // Both 'cat'
    });

    it('should accept table descriptors and return encoded rows', () => {
      const encoder = new LabelEncoder();
      const data = [
        { species: 'setosa', value: 1 },
        { species: 'versicolor', value: 2 },
        { species: 'setosa', value: 3 },
      ];

      encoder.fit({ data, column: 'species' });
      const encoded = encoder.transform({ data, column: 'species' });

      expect(Array.isArray(encoded.values)).toBe(true);
      expect(encoded.values[0]).toBe(encoder.classMap.get('setosa'));
      expect(encoded.data[0].species).toBe(encoded.values[0]);
    });
  });

  describe('OneHotEncoder', () => {
    it('should one-hot encode categories', () => {
      const encoder = new OneHotEncoder();
      const X = [['A'], ['B'], ['A']];

      encoder.fit(X);
      const Xencoded = encoder.transform(X);

      expect(Xencoded[0]).toEqual([1, 0]);
      expect(Xencoded[1]).toEqual([0, 1]);
    });

    it('should work with table descriptors and append encoded columns', () => {
      const encoder = new OneHotEncoder();
      const data = [
        { color: 'red', size: 'S' },
        { color: 'blue', size: 'M' },
        { color: 'red', size: 'L' },
      ];

      encoder.fit({ data, columns: ['color'] });
      const encoded = encoder.transform({ data, columns: ['color'] });

      expect(encoded.columns).toEqual(['color_blue', 'color_red']);
      expect(encoded.data[0].color_red).toBe(1);
      expect(encoded.data[1].color_blue).toBe(1);
    });
  });

  describe('PolynomialFeatures', () => {
    it('should expand table inputs and expose transformed rows', () => {
      const poly = new PolynomialFeatures({ degree: 2, includeBias: true });
      const data = [
        { x: 1, y: 2 },
        { x: 3, y: 4 },
      ];

      const transformed = poly.fitTransform({ data, columns: ['x', 'y'] });

      expect(transformed.columns).toEqual(['bias', 'x', 'y', 'x^2', 'x*y', 'y^2']);
      expect(transformed.data[0].x).toBe(1);
      expect(transformed.data[0]['x^2']).toBe(1);
      expect(transformed.data[0]['x*y']).toBe(2);
      expect(transformed.data[1]['y^2']).toBe(16);
    });
  });
});

// scikit-learn fitted on the training rows only: tests_compare-to-python/recipe_reference.py
const recipeRef = JSON.parse(readFileSync(new URL('./fixtures/recipe-sklearn.json', import.meta.url), 'utf8'));

describe('recipe', () => {
  const close = (actual, expected, label) => {
    expect(Math.abs(actual - expected), label).toBeLessThanOrEqual(1e-12 * (1 + Math.abs(expected)));
  };
  const imputedScaled = () => recipe({ data: recipeRef.data, X: ['a', 'b', 'c'], y: 'y' })
    .imputeMedian(['a'])
    .imputeMean(['b'])
    .scale(['a', 'b', 'c']);

  it('prep() fits the steps on the training rows only, as sklearn on the training rows', () => {
    const r = imputedScaled().split({ ratio: recipeRef.ratio, shuffle: false });
    const { train, test, transformers } = r.prep();

    close(transformers.imputeMedian.statistics_[0], recipeRef.median_a, 'median of a');
    close(transformers.imputeMean.statistics_[0], recipeRef.mean_b, 'mean of b');
    const scaler = transformers.scale.toJSON();
    scaler.means.forEach((m, j) => close(m, recipeRef.scaler_mean[j], `scaler mean ${j}`));
    scaler.stds.forEach((s, j) => close(s, recipeRef.scaler_scale[j], `scaler sd ${j}`));

    expect(train.data).toHaveLength(recipeRef.nTrain);
    expect(test.data).toHaveLength(recipeRef.data.length - recipeRef.nTrain);
    for (const [rows, expected, name] of [[train.data, recipeRef.train, 'train'], [test.data, recipeRef.test, 'test']]) {
      rows.forEach((row, i) => ['a', 'b', 'c'].forEach((col, j) => close(row[col], expected[i][j], `${name}[${i}].${col}`)));
    }
  });

  it('bake() applies the training fit to new rows, as sklearn transform', () => {
    const r = imputedScaled().split({ ratio: recipeRef.ratio, shuffle: false });
    r.prep();
    const baked = r.bake(recipeRef.data.slice(recipeRef.nTrain));
    baked.data.forEach((row, i) => ['a', 'b', 'c'].forEach((col, j) => close(row[col], recipeRef.test[i][j], `bake[${i}].${col}`)));
  });

  it('a shuffled split also fits on its training rows only', () => {
    const data = Array.from({ length: 20 }, (_, i) => ({ x: i < 10 ? i : 100 + i, y: i % 2 }));
    const { split, transformers, train } = recipe({ data, X: ['x'], y: 'y' })
      .scale(['x']).split({ ratio: 0.5, seed: 3 }).prep();
    const trainX = split.train.indices.map((i) => data[i].x);
    const mean = trainX.reduce((s, v) => s + v, 0) / trainX.length;
    close(transformers.scale.toJSON().means[0], mean, 'mean of the training rows');
    expect(train.data).toHaveLength(10);
    expect(new Set([...split.train.indices, ...split.test.indices]).size).toBe(20);
  });

  it('filters and resampling apply to the training rows only, not to test or baked rows (recipes skip = TRUE)', () => {
    const data = Array.from({ length: 24 }, (_, i) => ({ x: i, g: 'abc'[i % 3], y: i % 4 === 0 ? 1 : 0 }));
    const r = recipe({ data, X: ['x', 'g'], y: 'y' })
      .clean({ g: ['a', 'b'] })
      .upsample({ seed: 1 })
      .oneHot(['g'])
      .split({ ratio: 0.5, shuffle: false });
    const { train, test } = r.prep();
    // training rows: the 12 first, without g = 'c' (8 left: 6 of class 0, 2 of class 1), then upsampled to 6 + 6
    expect(train.data).toHaveLength(12);
    expect(train.data.filter((d) => d.y === 1)).toHaveLength(6);
    expect(test.data).toHaveLength(12);
    expect(test.data.filter((d) => d.g_c === undefined && d.g_b === 0)).toHaveLength(8); // 'a' and 'c' rows kept
    expect(r.bake(data).data).toHaveLength(24);
  });

  it('every imputation step returns the rows, filled', () => {
    const data = Array.from({ length: 12 }, (_, i) => ({ a: i % 5 === 1 ? null : i, b: (i * 7) % 5, y: i % 2 }));
    for (const step of ['imputeMean', 'imputeMedian', 'imputeMode', 'imputeKNN', 'imputeIterative']) {
      const r = recipe({ data, X: ['a', 'b'], y: 'y' })[step](['a', 'b']).split({ ratio: 0.5, shuffle: false });
      const { train, test } = r.prep();
      for (const rows of [train.data, test.data, r.bake(data).data]) {
        expect(rows, step).toHaveLength(6 + (rows.length > 6 ? 6 : 0));
        expect(rows.every((d) => Number.isFinite(d.a)), step).toBe(true);
      }
    }
  });

  it('lda and rda steps add the axis columns they list in X, fitted on the training rows', async () => {
    const { LDA, RDA } = await import('../src/mva/index.js');
    const rows = Array.from({ length: 30 }, (_, i) => ({
      a: (i % 7) + Math.sin(i), b: ((i * 3) % 5) + Math.cos(i), c: Math.cos(2 * i), g: 'xyz'[i % 3],
    }));
    const train = rows.slice(0, 15);
    const test = rows.slice(15);

    const ld = recipe({ data: rows, X: ['a', 'b', 'c'], y: 'g' })
      .lda({ columns: ['a', 'b', 'c'] }).split({ ratio: 0.5, shuffle: false }).prep();
    expect(ld.train.X).toEqual(['LD1', 'LD2']);
    const lda = new LDA().fit({ X: ['a', 'b', 'c'], y: 'g', data: train });
    const ldScores = lda.transform({ data: test });
    ld.test.data.forEach((row, i) => {
      expect(row.LD1).toBeCloseTo(ldScores[i].ld1, 12);
      expect(row.LD2).toBeCloseTo(ldScores[i].ld2, 12);
    });
    // nComponents keeps the first axes, without changing their scaling
    const ld1 = recipe({ data: rows, X: ['a', 'b', 'c'], y: 'g' })
      .lda({ columns: ['a', 'b', 'c'], nComponents: 1 }).split({ ratio: 0.5, shuffle: false }).prep();
    expect(ld1.train.X).toEqual(['LD1']);
    ld1.test.data.forEach((row, i) => expect(row.LD1).toBeCloseTo(ldScores[i].ld1, 12));

    const rd = recipe({ data: rows, X: ['a', 'b', 'c'] })
      .rda({ response: ['a', 'b'], predictors: ['c'] }).split({ ratio: 0.5, shuffle: false }).prep();
    const rda = new RDA().fit({ data: train, response: ['a', 'b'], predictors: ['c'] });
    const rdScores = rda.transform({ data: test, response: ['a', 'b'], predictors: ['c'] });
    expect(rd.train.X).toEqual(['c', 'RDA1']);
    rd.test.data.forEach((row, i) => expect(row.RDA1).toBeCloseTo(rdScores[i].rda1, 12));
  });

  it('selectByCorrelation drops the right column when names contain underscores', () => {
    const data = Array.from({ length: 20 }, (_, i) => ({ x_a: i, x_b: 2 * i + 1, z_c: Math.sin(i) }));
    const { train } = recipe({ data, X: ['x_a', 'x_b', 'z_c'] }).selectByCorrelation({ threshold: 0.9 }).prep();
    expect(train.X).toEqual(['x_a', 'z_c']);
    expect(Object.keys(train.data[0]).sort()).toEqual(['x_a', 'z_c']);
  });
});
