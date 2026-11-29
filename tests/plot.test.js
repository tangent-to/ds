import { readFileSync } from 'node:fs';
import * as Plot from '@observablehq/plot';
import { describe, expect, it } from 'vitest';
import * as plot from '../src/plot/index.js';
import * as mva from '../src/mva/index.js';
import * as ml from '../src/ml/index.js';
import * as interpret from '../src/ml/interpret.js';
import { GLM } from '../src/stats/index.js';

// Helper to create and fit a linear model using GLM
function fitLinearModel(X, y, options = {}) {
  const model = new GLM({ family: 'gaussian', intercept: options.intercept !== false });
  model.fit(X, y);
  return model;
}

describe('Plot Configuration Generators', () => {
  describe('ordiplot - PCA', () => {
    const data = [
      [2.5, 2.4],
      [0.5, 0.7],
      [2.2, 2.9],
      [1.9, 2.2],
      [3.1, 3.0],
    ];

    it('should generate PCA plot config', () => {
      const pcaResult = mva.pca.fit(data, { nComponents: 2 });
      const config = plot.ordiplot(pcaResult, { type: 'pca' });

      expect(config).toHaveProperty('type', 'ordiplot');
      expect(config).toHaveProperty('ordinationType', 'pca');
      expect(config).toHaveProperty('width');
      expect(config).toHaveProperty('height');
      expect(config).toHaveProperty('data');
      expect(config).toHaveProperty('axes');
      expect(config).toHaveProperty('marks');

      expect(config.data.scores).toBeDefined();
      expect(config.marks.length).toBeGreaterThan(0);
    });

    it('should include loadings when requested', () => {
      const pcaResult = mva.pca.fit(data, { nComponents: 2 });
      const config = plot.ordiplot(pcaResult, { type: 'pca', showLoadings: true });

      expect(config.data.loadings).toBeDefined();
      expect(config.marks.length).toBeGreaterThanOrEqual(2);
    });

    it('should handle color grouping', () => {
      const pcaResult = mva.pca.fit(data, { nComponents: 2 });
      const colorBy = [0, 0, 1, 1, 1];
      const config = plot.ordiplot(pcaResult, { type: 'pca', colorBy });

      config.data.scores.forEach((point, i) => {
        expect(point.color).toBe(colorBy[i]);
      });
    });

    it('should support custom dimensions', () => {
      const pcaResult = mva.pca.fit(data, { nComponents: 2 });
      const config = plot.ordiplot(pcaResult, { type: 'pca', width: 800, height: 600 });

      expect(config.width).toBe(800);
      expect(config.height).toBe(600);
    });

    it('should support loadingFactor parameter', () => {
      const pcaResult = mva.pca.fit(data, { nComponents: 2 });
      const config = plot.ordiplot(pcaResult, {
        type: 'pca',
        showLoadings: true,
        loadingFactor: 0,
      });

      expect(config.data.loadings).toBeDefined();
      // loadingFactor: 0 means auto-scale
    });

    it('shows every loading at true length by default (no rescaling of small ones)', () => {
      const wide = [
        [10, 1.0, 1.0, 1.0],
        [ 1, 1.1, 0.9, 1.0],
        [20, 0.9, 1.1, 1.0],
        [ 2, 1.0, 1.0, 1.1],
        [15, 1.05, 0.95, 1.0],
        [ 3, 0.95, 1.05, 1.0],
      ];
      const pcaResult = mva.pca.fit(wide, { nComponents: 2 });
      const config = plot.ordiplot(pcaResult, { type: 'pca', showLoadings: true, loadingFactor: 0 });
      // default: all loadings kept, none removed
      expect(config.data.loadings.length).toBe(4);
    });

    it('minLoadingContribution filters out negligible loadings (honest magnitudes)', () => {
      const wide = [
        [10, 1.0, 1.0, 1.0],
        [ 1, 1.1, 0.9, 1.0],
        [20, 0.9, 1.1, 1.0],
        [ 2, 1.0, 1.0, 1.1],
        [15, 1.05, 0.95, 1.0],
        [ 3, 0.95, 1.05, 1.0],
      ];
      const pcaResult = mva.pca.fit(wide, { nComponents: 2 });
      const all = plot.ordiplot(pcaResult, { type: 'pca', showLoadings: true, loadingFactor: 0 });
      const filtered = plot.ordiplot(pcaResult, {
        type: 'pca', showLoadings: true, loadingFactor: 0, minLoadingContribution: 0.05,
      });
      // filtering removes at least one near-zero loading, keeps the dominant ones
      expect(filtered.data.loadings.length).toBeLessThan(all.data.loadings.length);
      expect(filtered.data.loadings.length).toBeGreaterThan(0);
      // kept vectors are NOT rescaled: each kept loading's length matches the unfiltered one
      const lenOf = (v) => Math.hypot(v.x2 || 0, v.y2 || 0);
      for (const kept of filtered.data.loadings) {
        const match = all.data.loadings.find((l) => l.variable === kept.variable);
        expect(lenOf(kept)).toBeCloseTo(lenOf(match), 10);
      }
    });

    describe('minPredictorContribution', () => {
      // Two responses that the constraints explain well, plus one they barely
      // touch; several predictors, some of them near-inert. The point is that the
      // two groups want different thresholds.
      const Y = [
        [10, 2.0, 5.01], [12, 2.4, 4.99], [14, 2.9, 5.00], [16, 3.3, 5.02],
        [18, 3.8, 4.98], [20, 4.2, 5.01], [22, 4.7, 5.00], [24, 5.1, 4.99],
      ];
      const X = [
        [1, 0.5, 1.00], [2, 0.6, 1.01], [3, 0.4, 0.99], [4, 0.5, 1.00],
        [5, 0.6, 1.01], [6, 0.4, 0.99], [7, 0.5, 1.00], [8, 0.6, 1.01],
      ];
      const fit = () => mva.rda.fit(Y, X, {
        scale: true, scaling: 2,
        responseNames: ['strong', 'medium', 'inert'],
        predictorNames: ['p1', 'p2', 'p3'],
      });
      const opts = { type: 'rda', showLoadings: true, loadingFactor: 0, predictorFactor: 0 };

      it('defaults to minLoadingContribution, so existing callers are unchanged', () => {
        const inherited = plot.ordiplot(fit(), { ...opts, minLoadingContribution: 0.02 });
        const explicit = plot.ordiplot(fit(), {
          ...opts, minLoadingContribution: 0.02, minPredictorContribution: 0.02,
        });
        expect(inherited.data.predictors.map((p) => p.variable))
          .toEqual(explicit.data.predictors.map((p) => p.variable));
      });

      it('filters predictors without touching responses', () => {
        const config = plot.ordiplot(fit(), {
          ...opts, minLoadingContribution: 0, minPredictorContribution: 0.05,
        });
        const unfiltered = plot.ordiplot(fit(), { ...opts, minLoadingContribution: 0 });
        // every response survives, because its own threshold is 0
        expect(config.data.loadings.length).toBe(3);
        expect(config.data.predictors.length)
          .toBeLessThanOrEqual(unfiltered.data.predictors.length);
      });

      it('filters responses without touching predictors', () => {
        const config = plot.ordiplot(fit(), {
          ...opts, minLoadingContribution: 0.05, minPredictorContribution: 0,
        });
        const unfiltered = plot.ordiplot(fit(), { ...opts, minLoadingContribution: 0 });
        expect(config.data.predictors.length).toBe(unfiltered.data.predictors.length);
        expect(config.data.loadings.length).toBeLessThanOrEqual(3);
      });

      it('0 means keep everything, even when the other group filters', () => {
        const config = plot.ordiplot(fit(), {
          ...opts, minLoadingContribution: 0.5, minPredictorContribution: 0,
        });
        expect(config.data.predictors.length).toBe(3);
      });

      it('leaves kept predictor magnitudes alone', () => {
        const lenOf = (v) => Math.hypot(v.x2 || 0, v.y2 || 0);
        const all = plot.ordiplot(fit(), { ...opts, minLoadingContribution: 0 });
        const filtered = plot.ordiplot(fit(), {
          ...opts, minLoadingContribution: 0, minPredictorContribution: 0.05,
        });
        for (const kept of filtered.data.predictors) {
          const match = all.data.predictors.find((p) => p.variable === kept.variable);
          expect(lenOf(kept)).toBeCloseTo(lenOf(match), 10);
        }
      });
    });
  });

  describe('plotScree', () => {
    it('should generate scree plot config', () => {
      const data = [
        [2.5, 2.4, 1.0],
        [0.5, 0.7, 0.3],
        [2.2, 2.9, 1.2],
        [1.9, 2.2, 0.9],
        [3.1, 3.0, 1.5],
      ];

      const pcaResult = mva.pca.fit(data, { nComponents: 3 });
      const config = plot.plotScree(pcaResult);

      expect(config).toHaveProperty('type', 'scree');
      expect(config).toHaveProperty('data');
      expect(config.data.components).toHaveLength(3);

      config.data.components.forEach((comp, i) => {
        expect(comp).toHaveProperty('component', i + 1);
        expect(comp).toHaveProperty('variance');
        expect(comp.variance).toBeGreaterThan(0);
      });
    });
  });

  describe('ordiplot - LDA', () => {
    const X = [
      [1, 2],
      [1.5, 1.8],
      [5, 8],
      [5.5, 8.2],
      [9, 5],
      [9.2, 5.5],
    ];
    const y = [0, 0, 1, 1, 2, 2];

    it('should generate LDA plot config', () => {
      const ldaResult = mva.lda.fit(X, y);
      const config = plot.ordiplot(ldaResult, { type: 'lda' });

      expect(config).toHaveProperty('type', 'ordiplot');
      expect(config).toHaveProperty('ordinationType', 'lda');
      expect(config).toHaveProperty('data');
      expect(config.data.scores).toBeDefined();
      expect(config.data.scores.length).toBe(X.length);

      config.data.scores.forEach((point) => {
        expect(point).toHaveProperty('x');
        expect(point).toHaveProperty('y');
        expect(point).toHaveProperty('class');
      });
    });

    it('should handle 2D discriminants', () => {
      const ldaResult = mva.lda.fit(X, y);
      const config = plot.ordiplot(ldaResult, { type: 'lda', axis1: 1, axis2: 2 });

      expect(config.axes.x.label).toBe('LD1');
      expect(config.axes.y.label).toBe('LD2');
    });
  });

  describe('plotHCA', () => {
    const data = [
      [1, 2],
      [1.5, 1.8],
      [5, 8],
      [5.5, 8.2],
    ];

    it('should generate dendrogram config', () => {
      const hcaResult = ml.hca.fit(data);
      const config = plot.plotHCA(hcaResult);

      expect(config).toHaveProperty('type', 'dendrogram');
      expect(config).toHaveProperty('data');
      expect(config).toHaveProperty('config');

      expect(config.data.nodes).toBeDefined();
      expect(config.data.merges).toBeDefined();
      expect(config.data.nodes.length).toBe(data.length);
    });

    it('should include linkage method', () => {
      const hcaResult = ml.hca.fit(data, { linkage: 'complete' });
      const config = plot.plotHCA(hcaResult);

      expect(config.config.linkage).toBe('complete');
    });
  });

  describe('dendrogramLayout', () => {
    it('should generate layout coordinates', () => {
      const data = [
        [1, 2],
        [1.5, 1.8],
        [5, 8],
        [5.5, 8.2],
      ];

      const hcaResult = ml.hca.fit(data);
      const dendroConfig = plot.plotHCA(hcaResult);
      const layout = plot.dendrogramLayout(dendroConfig, { width: 640, height: 400 });

      expect(layout).toHaveProperty('type', 'dendrogramLayout');
      expect(layout).toHaveProperty('data');
      expect(layout.data).toHaveProperty('nodes');
      expect(layout.data).toHaveProperty('links');

      // Check that nodes have coordinates
      layout.data.nodes.forEach((node) => {
        expect(node).toHaveProperty('x');
        expect(node).toHaveProperty('y');
        expect(node).toHaveProperty('isLeaf');
      });

      // Check links
      layout.data.links.forEach((link) => {
        expect(link).toHaveProperty('source');
        expect(link).toHaveProperty('target');
      });
    });
  });

  describe('ordiplot - RDA', () => {
    const Y = [
      [2.0, 1.5],
      [3.5, 2.0],
      [1.0, 0.5],
      [4.0, 3.0],
    ];

    const X = [
      [1.0, 2.0],
      [2.0, 3.0],
      [0.5, 1.0],
      [3.0, 4.0],
    ];

    it('should generate RDA triplot config', () => {
      const rdaResult = mva.rda.fit(Y, X, { nComponents: 2 });
      const config = plot.ordiplot(rdaResult, { type: 'rda' });

      expect(config).toHaveProperty('type', 'ordiplot');
      expect(config).toHaveProperty('ordinationType', 'rda');
      expect(config).toHaveProperty('data');
      expect(config.data).toHaveProperty('scores');
      expect(config.data.scores.length).toBe(Y.length);
    });

    it('should reserve horizontal margins so edge labels are not clipped', () => {
      const rdaResult = mva.rda.fit(Y, X, { nComponents: 2 });
      const config = plot.ordiplot(rdaResult, { type: 'rda' });
      expect(config.marginLeft).toBeGreaterThan(0);
      expect(config.marginRight).toBeGreaterThan(0);
    });

    it('de-collides response and predictor labels together (ggrepel-style)', () => {
      const rdaResult = mva.rda.fit(Y, X, { nComponents: 2 });
      const config = plot.ordiplot(rdaResult, { type: 'rda', showLoadings: true });
      // One combined, de-collided label set (loadings + predictors), each with a
      // finite position and a remembered tip for an optional leader line.
      expect(config.data).toHaveProperty('arrowLabels');
      const labels = config.data.arrowLabels;
      expect(labels.length).toBeGreaterThan(0);
      expect(labels.every((d) =>
        Number.isFinite(d.lx) && Number.isFinite(d.ly) &&
        Number.isFinite(d.tipx) && Number.isFinite(d.tipy)
      )).toBe(true);
      // labels are drawn by ONE text mark bound to arrowLabels (not per-set marks)
      const textMarks = config.marks.filter((m) => m.type === 'text' && m.data === 'arrowLabels');
      expect(textMarks.length).toBe(1);
      // no stray text mark bound to the old per-set data keys
      expect(config.marks.some((m) => m.data === 'predictorLabelsRight')).toBe(false);
    });

    it('auto-scaled arrows (factor 0) stay within the score-cloud radius', () => {
      const rdaResult = mva.rda.fit(Y, X, { nComponents: 2 });
      const config = plot.ordiplot(rdaResult, {
        type: 'rda', showLoadings: true, loadingFactor: 0, predictorFactor: 0,
      });
      const maxScoreR = Math.max(
        ...config.data.scores.map((p) => Math.hypot(p.x || 0, p.y || 0))
      );
      const arrowTipR = (arr) => Math.max(
        ...arr.map((v) => Math.hypot(v.x2 || 0, v.y2 || 0))
      );
      // longest arrow tip must not exceed the score cloud (headroom leaves room for labels)
      expect(arrowTipR(config.data.loadings)).toBeLessThanOrEqual(maxScoreR + 1e-9);
      if (config.data.predictors) {
        expect(arrowTipR(config.data.predictors)).toBeLessThanOrEqual(maxScoreR + 1e-9);
      }
    });
  });

  describe('plotSilhouette', () => {
    it('should plot silhouette scores from raw data', () => {
      const data = [
        [0, 0],
        [0, 1],
        [5, 5],
        [6, 5],
        [5, 6],
      ];
      const labels = [0, 0, 1, 1, 1];

      const config = plot.plotSilhouette({ data, labels });

      expect(config.type).toBe('silhouette');
      expect(config.data.values.length).toBe(data.length);
      expect(config.axes.x.label).toBe('Silhouette score');
      expect(typeof config.show).toBe('function');
    });

    it('should accept precomputed samples', () => {
      const samples = [
        { index: 0, cluster: '0', silhouette: 0.8, a: 0.1, b: 0.5 },
        { index: 1, cluster: '1', silhouette: 0.2, a: 0.4, b: 0.5 },
      ];

      const config = plot.plotSilhouette({ samples });

      expect(config.data.values[0].silhouette).toBe(0.8);
      expect(config.data.values[1].cluster).toBe('1');
    });
  });

  describe('plotFeatureImportance', () => {
    it('should generate feature importance plot config', () => {
      const importances = [
        { feature: 0, importance: 0.5, std: 0.1 },
        { feature: 1, importance: 0.3, std: 0.05 },
        { feature: 2, importance: 0.15, std: 0.03 },
        { feature: 3, importance: 0.05, std: 0.01 },
      ];

      const config = plot.plotFeatureImportance(importances);

      expect(config).toHaveProperty('type', 'featureImportance');
      expect(config).toHaveProperty('data');
      expect(config.data.features).toBeDefined();
      expect(config.data.features.length).toBeLessThanOrEqual(10);
    });

    it('should respect topN parameter', () => {
      const importances = Array.from({ length: 20 }, (_, i) => ({
        feature: i,
        importance: 1 - i * 0.05,
        std: 0.1,
      }));

      const config = plot.plotFeatureImportance(importances, { topN: 5 });

      expect(config.data.features).toHaveLength(5);
    });
  });

  describe('plotPartialDependence', () => {
    it('should generate PD plot config', () => {
      const X = [[1], [2], [3], [4], [5]];
      const y = [2, 4, 6, 8, 10];
      const model = fitLinearModel(X, y, { intercept: true });

      const pd = interpret.partialDependence(model, X, 0, { gridSize: 10 });
      const config = plot.plotPartialDependence(pd);

      expect(config).toHaveProperty('type', 'partialDependence');
      expect(config).toHaveProperty('data');
      expect(config.data.points).toHaveLength(10);

      config.data.points.forEach((point) => {
        expect(point).toHaveProperty('value');
        expect(point).toHaveProperty('prediction');
      });
    });

    it('should use custom feature name', () => {
      const X = [[1], [2], [3]];
      const y = [2, 4, 6];
      const model = fitLinearModel(X, y, { intercept: true });

      const pd = interpret.partialDependence(model, X, 0);
      const config = plot.plotPartialDependence(pd, { featureName: 'Temperature' });

      expect(config.axes.x.label).toBe('Temperature');
    });
  });

  describe('plotCorrelationMatrix', () => {
    it('should generate correlation heatmap config', () => {
      const X = [
        [1, 2, 3],
        [2, 3, 4],
        [3, 4, 5],
        [4, 5, 6],
      ];

      const corrResult = interpret.correlationMatrix(X, ['A', 'B', 'C']);
      const config = plot.plotCorrelationMatrix(corrResult);

      expect(config).toHaveProperty('type', 'correlationMatrix');
      expect(config).toHaveProperty('data');
      expect(config.data.cells).toHaveLength(9); // 3x3 matrix

      config.data.cells.forEach((cell) => {
        expect(cell).toHaveProperty('feature1');
        expect(cell).toHaveProperty('feature2');
        expect(cell).toHaveProperty('correlation');
        expect(cell.correlation).toBeGreaterThanOrEqual(-1);
        expect(cell.correlation).toBeLessThanOrEqual(1.01); // Allow small float error
      });
    });
  });

  describe('plotResiduals', () => {
    it('should generate residual plot config', () => {
      const X = [[1], [2], [3], [4], [5]];
      const y = [2, 4, 6, 8, 10];
      const model = fitLinearModel(X, y, { intercept: true });

      const residuals = interpret.residualPlotData(model, X, y);
      const config = plot.plotResiduals(residuals);

      expect(config).toHaveProperty('type', 'residuals');
      expect(config).toHaveProperty('data');
      expect(config.data.points).toHaveLength(y.length);

      config.data.points.forEach((point) => {
        expect(point).toHaveProperty('fitted');
        expect(point).toHaveProperty('residual');
      });
    });

    it('should support standardized residuals', () => {
      const X = [[1], [2], [3], [4]];
      const y = [2, 4, 6, 8];
      const model = fitLinearModel(X, y, { intercept: true });

      const residuals = interpret.residualPlotData(model, X, y);
      const config = plot.plotResiduals(residuals, { standardized: true });

      expect(config.axes.y.label).toBe('Standardized Residuals');
    });
  });

  describe('plotQQ', () => {
    it('should generate Q-Q plot config', () => {
      const X = [[1], [2], [3], [4], [5]];
      const y = [2, 4, 6, 8, 10];
      const model = fitLinearModel(X, y, { intercept: true });

      const residuals = interpret.residualPlotData(model, X, y);
      const config = plot.plotQQ(residuals);

      expect(config).toHaveProperty('type', 'qq');
      expect(config).toHaveProperty('data');
      expect(config.data.points).toBeDefined();
      expect(config.data.reference).toBeDefined();

      config.data.points.forEach((point) => {
        expect(point).toHaveProperty('theoretical');
        expect(point).toHaveProperty('observed');
      });
    });
  });

  describe('plotLearningCurve', () => {
    it('should generate learning curve plot config', () => {
      const lcResult = {
        trainSizes: [10, 20, 30],
        trainScores: [0.7, 0.8, 0.85],
        testScores: [0.65, 0.75, 0.8],
      };

      const config = plot.plotLearningCurve(lcResult);

      expect(config).toHaveProperty('type', 'learningCurve');
      expect(config).toHaveProperty('data');
      expect(config.data.points).toHaveLength(6); // 3 train + 3 test

      const trainPoints = config.data.points.filter((p) => p.type === 'train');
      const testPoints = config.data.points.filter((p) => p.type === 'test');

      expect(trainPoints).toHaveLength(3);
      expect(testPoints).toHaveLength(3);
    });
  });

  describe('Plot Config Structure', () => {
    it('should return objects, not DOM elements', () => {
      const data = [[1, 2], [2, 3], [3, 4]];
      const pcaResult = mva.pca.fit(data);
      const config = plot.ordiplot(pcaResult, { type: 'pca' });

      // Ensure it's a plain object, not a DOM element
      expect(typeof config).toBe('object');
      expect(config.constructor.name).toBe('Object');
      expect(config.nodeType).toBeUndefined();
    });

    it('should have consistent structure across plot types', () => {
      const data = [[1, 2], [2, 3], [3, 4]];
      const pcaResult = mva.pca.fit(data);
      const config = plot.ordiplot(pcaResult, { type: 'pca' });

      // All plot configs should have these properties
      expect(config).toHaveProperty('type');
      expect(config).toHaveProperty('width');
      expect(config).toHaveProperty('height');
      expect(config).toHaveProperty('data');
      expect(config).toHaveProperty('marks');
    });
  });
});

describe('ordiplot colorBy resolution', () => {
  const data = [
    { a: 1, b: 2.0, sp: 'x' },
    { a: 2, b: 3.1, sp: 'x' },
    { a: 3, b: 4.2, sp: 'y' },
    { a: 4, b: null, sp: 'y' }, // dropped by naOmit
    { a: 5, b: 6.1, sp: 'z' },
    { a: 6, b: 7.3, sp: 'z' },
  ];

  it('resolves a column-name string against the model source rows (naOmit aligned)', () => {
    const model = mva.pca.fit({ data, columns: ['a', 'b'] });
    const config = plot.ordiplot(model, { colorBy: 'sp' });

    expect(config.data.scores.map((s) => s.color)).toEqual(['x', 'x', 'y', 'z', 'z']);
  });

  it('accepts iterables such as typed arrays and Arquero-style columns', () => {
    const model = mva.pca.fit({ data, columns: ['a', 'b'] });
    const groups = new Float64Array([0, 0, 1, 2, 2]);
    const config = plot.ordiplot(model, { colorBy: groups });

    expect(config.data.scores.map((s) => s.color)).toEqual([0, 0, 1, 2, 2]);
  });

  it('accepts a { data, column } descriptor', () => {
    const model = mva.pca.fit({ data, columns: ['a', 'b'] });
    const kept = data.filter((d) => d.b !== null);
    const config = plot.ordiplot(model, { colorBy: { data: kept, column: 'sp' } });

    expect(config.data.scores.map((s) => s.color)).toEqual(['x', 'x', 'y', 'z', 'z']);
  });

  it('realigns a full-length colorBy array to the rows kept after naOmit', () => {
    const model = mva.pca.fit({ data, columns: ['a', 'b'] });
    // `data` has 6 rows; one is dropped by naOmit -> 5 scores. A 6-long array
    // (one value per ORIGINAL row) is realigned to the 5 kept rows instead of
    // throwing, so callers don't have to filter colorBy the same way by hand.
    const config = plot.ordiplot(model, { colorBy: data.map((d) => d.sp) });
    expect(config.data.scores.map((s) => s.color)).toEqual(['x', 'x', 'y', 'z', 'z']);
  });

  it('throws when colorBy length matches neither the source nor the scores', () => {
    const model = mva.pca.fit({ data, columns: ['a', 'b'] });
    expect(() => plot.ordiplot(model, { colorBy: ['a', 'b', 'c'] }))
      .toThrow(/3 values but the ordination has 5 scores/);
  });

  it('throws an informative error for string colorBy on a matrix-fitted model', () => {
    const model = mva.pca.fit(data.filter((d) => d.b !== null).map((d) => [d.a, d.b]));
    expect(() => plot.ordiplot(model, { colorBy: 'sp' }))
      .toThrow(/no source rows/);
  });

  it('does not serialize the retained source rows', () => {
    const model = mva.pca.fit({ data, columns: ['a', 'b'] });
    expect(model.rows).toHaveLength(5);
    expect(JSON.stringify(model)).not.toContain('"sp"');
  });

  it('resolves labels with the same forms', () => {
    const model = mva.pca.fit({ data, columns: ['a', 'b'] });
    const config = plot.ordiplot(model, { colorBy: 'sp', labels: 'sp' });
    expect(config.data.scores.map((s) => s.label)).toEqual(['x', 'x', 'y', 'z', 'z']);
  });
});

describe('GLM diagnostic plots match R\'s plot.lm panels 1 to 3', () => {
  // tests_compare-to-R/glm_diagnostics.R
  const ref = JSON.parse(readFileSync(new URL('./fixtures/glm-diagnostics-r.json', import.meta.url), 'utf8'));
  const close = (a, b, tol) => expect(Math.abs(a - b)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b)));
  for (const c of ref.cases) {
    it(`${c.family}, n = ${c.n}`, () => {
      const rows = c.y.map((y, i) => ({ y, x: c.x[i], z: c.z[i] }));
      const params = c.family === 'gamma' ? { family: 'gamma', link: 'log' } : { family: c.family };
      // R and ds both stop once the deviance stops changing in double
      // precision; with Gamma's log link that leaves the coefficients ~1e-8 apart
      const model = new GLM({ ...params, tol: 1e-30, maxIter: 100, warnOnNoConvergence: false }).fit('y ~ x + z', rows);
      const tol = c.family === 'gamma' ? 1e-7 : 1e-9;
      const res = plot.residualPlot(model).data.points;
      res.forEach((p) => { close(p.predicted, c.predicted[p.index], tol); close(p.residual, c.residuals[p.index], tol); });
      const qq = plot.qqPlot(model).data.points;
      expect(qq).toHaveLength(c.n);
      qq.forEach((p) => { close(p.sample, c.rstandard[p.index], tol); close(p.theoretical, c.theoretical[p.index], 1e-12); });
      const sl = plot.scaleLocationPlot(model).data.points;
      sl.forEach((p) => {
        close(p.predicted, c.predicted[p.index], tol);
        close(p.sqrtAbsStdResid, Math.sqrt(Math.abs(c.rstandard[p.index])), tol);
      });
    });
  }
});

describe('GLM diagnostic plots', () => {
  const rows = Array.from({ length: 30 }, (_, i) => {
    const x = i / 3;
    const z = Math.cos(i);
    return { x, z, y: 1 + 2 * x - z + Math.sin(3 * i) };
  });
  const model = new GLM({ family: 'gaussian' }).fit({ X: ['x', 'z'], y: 'y', data: rows });
  const X = rows.map((d) => [d.x, d.z]);
  // The Observable Plot module, with plot() returning the spec instead of an SVG
  const renderer = { ...Plot, plot: (spec) => spec };
  const specs = {
    residualPlot: () => plot.residualPlot(model),
    qqPlot: () => plot.qqPlot(model),
    scaleLocationPlot: () => plot.scaleLocationPlot(model),
    residualsLeveragePlot: () => plot.residualsLeveragePlot(model),
    effectPlot: () => plot.effectPlot(model, 'x', rows),
    partialResidualPlot: () => plot.partialResidualPlot(model, 'x', X),
  };

  for (const [name, make] of Object.entries(specs)) {
    it(`${name} returns a specification that show(Plot) renders`, () => {
      const spec = make();
      for (const key of ['type', 'width', 'height', 'data', 'marks']) expect(spec, `${name}.${key}`).toHaveProperty(key);
      expect(typeof spec.show).toBe('function');
      const rendered = spec.show(renderer, { width: 500 });
      expect(rendered.width).toBe(500);
      expect(rendered.marks).toHaveLength(spec.marks.length);
      for (const mark of rendered.marks) expect(mark).toBeInstanceOf(Plot.Mark);
    });
  }

  it('diagnosticDashboard returns four renderable specifications', () => {
    const dashboard = plot.diagnosticDashboard(model, { width: 300, height: 200 });
    expect(dashboard.map((d) => d.type)).toEqual(['residuals', 'qq', 'scaleLocation', 'residualsLeverage']);
    for (const spec of dashboard) {
      expect(spec.width).toBe(300);
      expect(spec.show(renderer).marks.every((m) => m instanceof Plot.Mark)).toBe(true);
    }
  });

  // R's plot.lm(which = 5): rstandard(type = 'pearson') against hatvalues(),
  // Cook's distance contours sqrt(c p (1 - h) / h) at 0.5 and 1, the three
  // largest cooks.distance() labelled (fixture: tests_compare-to-R/glm_loglik.R)
  it('residualsLeveragePlot is R\'s plot.lm panel 5', () => {
    const r = JSON.parse(readFileSync(new URL('./fixtures/glm-loglik-r.json', import.meta.url), 'utf8'));
    const data = r.data.x.map((_, i) => Object.fromEntries(Object.keys(r.data).map((k) => [k, r.data[k][i]])));
    const rel = (a, b) => Math.abs(a - b) / (1 + Math.abs(b));
    for (const [name, ref] of Object.entries(r.influence)) {
      const glm = new GLM({ family: ref.family, link: ref.link, tol: 1e-12 })
        .fit({ formula: ref.formula, data, ...(ref.weights ? { weights: 'w' } : {}) });
      const spec = plot.residualsLeveragePlot(glm);
      expect(spec.axes.x.label).toBe('Leverage');
      expect(spec.axes.y.label).toBe('Std. Pearson resid.');
      expect(spec.data.points).toHaveLength(ref.hat.length);
      for (const d of spec.data.points) {
        expect(rel(d.leverage, ref.hat[d.index]), `${name} hat ${d.index}`).toBeLessThan(1e-9);
        expect(rel(d.stdResidual, ref.rstandardPearson[d.index]), `${name} rstandard ${d.index}`).toBeLessThan(1e-9);
        expect(rel(d.cooksDistance, ref.cooks[d.index]), `${name} cooks ${d.index}`).toBeLessThan(1e-9);
      }
      const top = ref.cooks.map((c, i) => [c, i]).sort((a, b) => b[0] - a[0]).slice(0, 3).map(([, i]) => i);
      expect(spec.data.largest.map((d) => d.index)).toEqual(top);
      const p = glm.coefficients.length;
      expect(new Set(spec.data.cook.map((d) => d.series))).toEqual(new Set(['0.5+', '0.5-', '1+', '1-']));
      for (const d of spec.data.cook) {
        expect(d.stdResidual).toBeCloseTo(Math.sign(d.stdResidual) * Math.sqrt(d.level * p * (1 - d.leverage) / d.leverage), 12);
      }
      expect(spec.show(renderer).marks.every((m) => m instanceof Plot.Mark)).toBe(true);
    }
  });

  it('options set the plot size, and effectPlot its grid', () => {
    expect(plot.residualPlot(model, { width: 320, height: 240 })).toMatchObject({ width: 320, height: 240 });
    expect(plot.effectPlot(model, 'x', rows, { grid: 7 }).data.predictions).toHaveLength(7);
  });
});
