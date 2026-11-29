import { describe, it, expect } from 'vitest';
import { GLM } from '../src/stats/index.js';
import {
  compareModels,
  likelihoodRatioTest,
  pairwiseLRT,
  modelSelectionPlot,
  aicWeightPlot,
  coefficientComparisonPlot,
  crossValidate,
  crossValidateModels
} from '../src/stats/index.js';

describe('Model Comparison', () => {
  describe('compareModels', () => {
    it('should compare multiple models by AIC', () => {
      // Create some test data: y = 1 + 2*x1 + 3*x2 + noise
      const X1 = [[1], [2], [3], [4], [5]];
      const X2 = [[1, 1], [2, 1], [3, 2], [4, 2], [5, 3]];
      const y = [6.1, 8.0, 10.9, 13.1, 16.0];

      // Fit two models
      const model1 = new GLM({ family: 'gaussian' });
      model1.fit(X1, y);
      model1._name = 'Simple';

      const model2 = new GLM({ family: 'gaussian' });
      model2.fit(X2, y);
      model2._name = 'Multiple';

      const comparison = compareModels([model1, model2], { criterion: 'aic' });

      expect(comparison.comparison).toHaveLength(2);
      expect(comparison.comparison[0]).toHaveProperty('name');
      expect(comparison.comparison[0]).toHaveProperty('aic');
      expect(comparison.comparison[0]).toHaveProperty('deltaAIC');
      expect(comparison.comparison[0]).toHaveProperty('aicWeight');
      expect(comparison.best).toHaveProperty('name');
      expect(comparison.table).toHaveLength(2);

      // Model 2 should be better (lower AIC)
      expect(comparison.best.name).toBe('Multiple');
    });

    it('should sort models by criterion', () => {
      const X1 = [[1], [2], [3], [4]];
      const X2 = [[1, 1], [2, 1], [3, 2], [4, 2]];
      const X3 = [[1, 1, 1], [2, 1, 0], [3, 2, 1], [4, 2, 0]];
      const y = [6, 8, 11, 13];

      const m1 = new GLM({ family: 'gaussian' });
      m1.fit(X1, y);

      const m2 = new GLM({ family: 'gaussian' });
      m2.fit(X2, y);

      const m3 = new GLM({ family: 'gaussian' });
      m3.fit(X3, y);

      const comparison = compareModels([m1, m2, m3], { sort: true });

      // Models should be sorted by AIC (ascending)
      for (let i = 1; i < comparison.comparison.length; i++) {
        expect(comparison.comparison[i].aic).toBeGreaterThanOrEqual(
          comparison.comparison[i - 1].aic
        );
      }
    });

    it("gives the best model's AIC as best.value with criterion 'both'", () => {
      const X1 = [[1], [2], [3], [4], [5]];
      const X2 = [[1, 1], [2, 1], [3, 2], [4, 2], [5, 3]];
      const y = [6.1, 8.0, 10.9, 13.1, 16.0];
      const m1 = new GLM().fit(X1, y);
      const m2 = new GLM().fit(X2, y);
      const { best, comparison } = compareModels([m1, m2], { criterion: 'both' });
      expect(best.criterion).toBe('aic');
      expect(best.value).toBe(Math.min(m1.aic, m2.aic));
      expect(best.name).toBe(comparison[0].name);
      expect(modelSelectionPlot([m1, m2], { criterion: 'both' }).data.every((d) => Number.isFinite(d.value))).toBe(true);
    });

    it('compares mixed and multinomial fits, which have no pseudo-R² or no df field', () => {
      const rows = Array.from({ length: 40 }, (_, i) => ({ y: Math.sin(i) + i / 10 + (i % 4), x: i / 10, g: `g${i % 4}` }));
      const mixed = new GLM({ REML: false }).fit('y ~ x + (1 | g)', rows);
      const fixed = new GLM().fit('y ~ x', rows);
      const { comparison, table } = compareModels([mixed, fixed]);
      expect(comparison.find((m) => m.model === mixed).pseudoR2).toBeNull();
      expect(table.find((row) => row.Model === 'y ~ x + (1 | g)')['Pseudo-R²']).toBe('NA');
      expect(likelihoodRatioTest(fixed, mixed).df).toBe(1);

      const one = new GLM({ family: 'binomial', multiclass: 'multinomial' }).fit('g ~ 1', rows);
      const two = new GLM({ family: 'binomial', multiclass: 'multinomial' }).fit('g ~ x', rows);
      // nnet::multinom: (K - 1) * p parameters
      expect(compareModels([one, two]).comparison.map((m) => m.df).sort()).toEqual([3, 6]);
      expect(likelihoodRatioTest(one, two).df).toBe(3);
    });

    it('should compute AIC weights', () => {
      const X1 = [[1], [2], [3], [4]];
      const X2 = [[1, 1], [2, 1], [3, 2], [4, 2]];
      const y = [6, 8, 11, 13];

      const m1 = new GLM({ family: 'gaussian' });
      m1.fit(X1, y);

      const m2 = new GLM({ family: 'gaussian' });
      m2.fit(X2, y);

      const comparison = compareModels([m1, m2]);

      // AIC weights should sum to approximately 1 after normalization
      const totalWeight = comparison.comparison.reduce((sum, m) => sum + m.aicWeight, 0);
      expect(totalWeight).toBeGreaterThan(0);

      // Best model should have weight = 1 (before normalization)
      expect(comparison.comparison[0].aicWeight).toBe(1);
    });
  });

  describe('likelihoodRatioTest', () => {
    it('should perform LRT for nested models', () => {
      // Nested models: y ~ x1 vs y ~ x1 + x2
      const X1 = [[1], [2], [3], [4], [5]];
      const X2 = [[1, 1], [2, 1], [3, 2], [4, 2], [5, 3]];
      const y = [6, 8, 11, 13, 16];

      const m1 = new GLM({ family: 'gaussian' });
      m1.fit(X1, y);

      const m2 = new GLM({ family: 'gaussian' });
      m2.fit(X2, y);

      const lrt = likelihoodRatioTest(m1, m2);

      expect(lrt).toHaveProperty('statistic');
      expect(lrt).toHaveProperty('df');
      expect(lrt).toHaveProperty('pValue');
      expect(lrt).toHaveProperty('significant');
      expect(lrt).toHaveProperty('summary');

      expect(lrt.statistic).toBeGreaterThanOrEqual(0);
      expect(lrt.df).toBe(1); // One additional parameter
      expect(lrt.pValue).toBeGreaterThanOrEqual(0);
      expect(lrt.pValue).toBeLessThanOrEqual(1);
    });

    it('gives the chi-squared upper tail to full precision, as R\'s pchisq(lower.tail = FALSE)', () => {
      const fake = (logLikelihood, df) => ({ fitted: true, _model: { n: 50, df, logLikelihood } });
      const relErr = (p, ref) => Math.abs(p / ref - 1);
      expect(relErr(likelihoodRatioTest(fake(-100, 2), fake(-50, 3)).pValue, 1.5239706048321054e-23))
        .toBeLessThan(1e-12);
      expect(relErr(likelihoodRatioTest(fake(-100, 2), fake(-98.5, 4)).pValue, 0.22313016014842982))
        .toBeLessThan(1e-14);
    });

    it('should throw error if models not nested', () => {
      const X = [[1], [2], [3], [4]];
      const y = [6, 8, 10, 12];

      const m1 = new GLM({ family: 'gaussian' });
      m1.fit(X, y);

      const m2 = new GLM({ family: 'gaussian' });
      m2.fit(X, y);

      // Same model, same df - not nested
      expect(() => likelihoodRatioTest(m1, m2)).toThrow();
    });

    it('should detect significant improvement', () => {
      // y depends strongly on x2, which is nearly uncorrelated with x1,
      // and carries a little noise so neither model fits perfectly
      const x1 = [1, 2, 3, 4, 5, 6, 7, 8];
      const x2 = [5, 3, 8, 1, 9, 2, 7, 4];
      const noise = [0.05, -0.1, 0.08, -0.03, 0.12, -0.07, 0.02, -0.06];

      const X1 = x1.map((v) => [v]);
      const X2 = x1.map((v, i) => [v, x2[i]]);
      const y = x1.map((v, i) => 0.1 * v + 3 * x2[i] + noise[i]);

      const m1 = new GLM({ family: 'gaussian' });
      m1.fit(X1, y);

      const m2 = new GLM({ family: 'gaussian' });
      m2.fit(X2, y);

      const lrt = likelihoodRatioTest(m1, m2);

      // Should detect significant improvement
      expect(lrt.pValue).toBeLessThan(0.05);
      expect(lrt.significant).toBe(true);
    });
  });

  describe('pairwiseLRT', () => {
    it('should perform pairwise LRT for multiple models', () => {
      const X1 = [[1], [2], [3], [4]];
      const X2 = [[1, 1], [2, 1], [3, 2], [4, 2]];
      const X3 = [[1, 1, 1], [2, 1, 0], [3, 2, 1], [4, 2, 0]];
      const y = [6, 8, 11, 13];

      const m1 = new GLM({ family: 'gaussian' });
      m1.fit(X1, y);

      const m2 = new GLM({ family: 'gaussian' });
      m2.fit(X2, y);

      const m3 = new GLM({ family: 'gaussian' });
      m3.fit(X3, y);

      const pairwise = pairwiseLRT([m1, m2, m3]);

      expect(pairwise.results).toBeDefined();
      expect(pairwise.table).toBeDefined();
      expect(Array.isArray(pairwise.results)).toBe(true);

      // Should have comparisons for nested models
      expect(pairwise.results.length).toBeGreaterThan(0);

      pairwise.results.forEach(result => {
        expect(result).toHaveProperty('statistic');
        expect(result).toHaveProperty('pValue');
        expect(result).toHaveProperty('nested');
        expect(result).toHaveProperty('full');
      });
    });
  });

  describe('modelSelectionPlot', () => {
    it('should generate plot specification for model selection', () => {
      const X1 = [[1], [2], [3], [4]];
      const X2 = [[1, 1], [2, 1], [3, 2], [4, 2]];
      const y = [6, 8, 11, 13];

      const m1 = new GLM({ family: 'gaussian' });
      m1.fit(X1, y);
      m1._name = 'Model 1';

      const m2 = new GLM({ family: 'gaussian' });
      m2.fit(X2, y);
      m2._name = 'Model 2';

      const plotSpec = modelSelectionPlot([m1, m2]);

      expect(plotSpec).toHaveProperty('criterion');
      expect(plotSpec).toHaveProperty('delta');
      expect(plotSpec).toHaveProperty('data');
      expect(plotSpec).toHaveProperty('best');

      // Check criterion plot structure
      expect(plotSpec.criterion).toHaveProperty('marks');
      expect(plotSpec.criterion).toHaveProperty('x');
      expect(plotSpec.criterion).toHaveProperty('y');

      // Check delta plot structure
      expect(plotSpec.delta).toHaveProperty('marks');
      expect(plotSpec.delta).toHaveProperty('x');
      expect(plotSpec.delta).toHaveProperty('y');

      // Check data
      expect(Array.isArray(plotSpec.data)).toBe(true);
      expect(plotSpec.data.length).toBe(2);
    });
  });

  describe('aicWeightPlot', () => {
    it('should generate AIC weight plot specification', () => {
      const X1 = [[1], [2], [3], [4]];
      const X2 = [[1, 1], [2, 1], [3, 2], [4, 2]];
      const y = [6, 8, 11, 13];

      const m1 = new GLM({ family: 'gaussian' });
      m1.fit(X1, y);

      const m2 = new GLM({ family: 'gaussian' });
      m2.fit(X2, y);

      const plotSpec = aicWeightPlot([m1, m2]);

      expect(plotSpec).toHaveProperty('marks');
      expect(plotSpec).toHaveProperty('x');
      expect(plotSpec).toHaveProperty('y');
      expect(Array.isArray(plotSpec.marks)).toBe(true);
      expect(plotSpec.marks.length).toBeGreaterThan(0);
    });
  });

  describe('coefficientComparisonPlot', () => {
    it('should generate coefficient comparison plot', () => {
      const X = [[1, 1], [2, 1], [3, 2], [4, 2]];
      const y = [6, 8, 11, 13];

      const m1 = new GLM({ family: 'gaussian' });
      m1.fit(X, y);
      m1._name = 'Gaussian';

      const m2 = new GLM({ family: 'poisson' });
      m2.fit(X, y);
      m2._name = 'Poisson';

      const plotSpec = coefficientComparisonPlot([m1, m2]);

      // One point per coefficient of each model, named and with confint()'s intervals
      const data = plotSpec.marks.find((mark) => mark.mark === 'dot').data;
      expect(data).toHaveLength(6);
      expect(data.map((d) => d.coefficient)).toEqual(['(Intercept)', 'X1', 'X2', '(Intercept)', 'X1', 'X2']);
      const ci = m2.confint();
      expect(data[4]).toMatchObject({
        model: 'Poisson', estimate: m2.coefficients[1], lower: ci[1].lower, upper: ci[1].upper,
      });
      expect(plotSpec.marks.find((mark) => mark.mark === 'errorbarX').data).toHaveLength(6);

      expect(plotSpec).toHaveProperty('marks');
      expect(plotSpec).toHaveProperty('x');
      expect(plotSpec).toHaveProperty('y');
      expect(Array.isArray(plotSpec.marks)).toBe(true);
    });

    it('labels formula fits by their coefficient names', () => {
      const rows = [[1, 6, 'a'], [2, 8, 'b'], [3, 11, 'a'], [4, 13, 'b'], [5, 15, 'a'], [6, 18, 'b']]
        .map(([x, y, g]) => ({ x, y, g }));
      const m = new GLM().fit('y ~ x + g', rows);
      const data = coefficientComparisonPlot([m]).marks.find((mark) => mark.mark === 'dot').data;
      expect(data.map((d) => d.coefficient)).toEqual(['(Intercept)', 'x', 'gb']);
      expect(data.map((d) => d.model)).toEqual(['y ~ x + g', 'y ~ x + g', 'y ~ x + g']);
    });
  });

  describe('crossValidate', () => {
    it('should perform k-fold cross-validation', () => {
      const X = [[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]];
      const y = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20];

      const modelFactory = () => new GLM({ family: 'gaussian' });

      const cv = crossValidate(modelFactory, X, y, { k: 5, metric: 'mse' });

      expect(cv).toHaveProperty('scores');
      expect(cv).toHaveProperty('mean');
      expect(cv).toHaveProperty('std');
      expect(cv).toHaveProperty('metric');
      expect(cv).toHaveProperty('k');

      expect(cv.scores).toHaveLength(5);
      expect(cv.k).toBe(5);
      expect(cv.metric).toBe('mse');

      // MSE should be low for this perfect linear relationship
      expect(cv.mean).toBeLessThan(1);
    });

    it('should shuffle data if requested', () => {
      const X = [[1], [2], [3], [4], [5], [6]];
      const y = [2, 4, 6, 8, 10, 12];

      const modelFactory = () => new GLM({ family: 'gaussian' });

      const cv1 = crossValidate(modelFactory, X, y, { k: 3, shuffle: false });
      const cv2 = crossValidate(modelFactory, X, y, { k: 3, shuffle: true, seed: 42 });

      // Both should complete successfully
      expect(cv1.scores).toHaveLength(3);
      expect(cv2.scores).toHaveLength(3);
    });

    it('should support different metrics', () => {
      const X = [[1], [2], [3], [4]];
      const y = [2, 4, 6, 8];

      const modelFactory = () => new GLM({ family: 'gaussian' });

      const cvMSE = crossValidate(modelFactory, X, y, { k: 2, metric: 'mse' });
      const cvMAE = crossValidate(modelFactory, X, y, { k: 2, metric: 'mae' });
      const cvRMSE = crossValidate(modelFactory, X, y, { k: 2, metric: 'rmse' });

      expect(cvMSE.metric).toBe('mse');
      expect(cvMAE.metric).toBe('mae');
      expect(cvRMSE.metric).toBe('rmse');

      expect(cvMSE.mean).toBeGreaterThanOrEqual(0);
      expect(cvMAE.mean).toBeGreaterThanOrEqual(0);
      expect(cvRMSE.mean).toBeGreaterThanOrEqual(0);
    });

    it('should spread remainders evenly across folds and share one split in crossValidateModels', () => {
      const X = [[1], [2], [3], [4], [5], [6], [7]];
      const y = [2, 4, 6, 8, 10, 12, 14];
      const splitsA = [];
      const splitsB = [];

      const makeRecorder = (sink) => () => ({
        fit(_XTrain, yTrain) {
          sink.push(yTrain);
        },
        predict(XTest) {
          return XTest.map(([v]) => 2 * v);
        }
      });

      const compared = crossValidateModels(
        [makeRecorder(splitsA), makeRecorder(splitsB)],
        X,
        y,
        { k: 3, shuffle: true }
      );

      expect(compared.results).toHaveLength(2);
      // 7 samples across 3 folds => test sizes [3, 2, 2], train sizes [4, 5, 5]
      expect(splitsA.map(s => s.length)).toEqual([4, 5, 5]);
      expect(splitsB).toEqual(splitsA);
    });
  });
});
