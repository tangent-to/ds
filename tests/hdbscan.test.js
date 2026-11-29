import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as Plot from '@observablehq/plot';
import { describe, expect, it } from 'vitest';
import { ml, plot } from '../src/index.js';
import { argsortLikeNumpy } from '../src/ml/hdbscan.js';

const { HDBSCAN, hdbscan } = ml;
const FIXTURE = fileURLToPath(new URL('./fixtures/hdbscan-sklearn.json', import.meta.url));
const SCRIPT = fileURLToPath(new URL('../tests_compare-to-python/hdbscan_reference.py', import.meta.url));
const readFixture = (path) => JSON.parse(readFileSync(path, 'utf8'), (_k, v) => (v === 'Infinity' ? Infinity : v));
const fixture = readFixture(FIXTURE);
const TOL = 1e-12;

const sltRows = (m) => m.singleLinkageTree.map((r) => [r.left, r.right, r.distance, r.size]);
const ctRows = (m) => m.condensedTree.map((r) => [r.parent, r.child, r.lambdaVal, r.childSize]);
const maxAbsDiff = (a, b) => a.reduce((m, v, i) => Math.max(m, v === b[i] ? 0 : Math.abs(v - b[i])), 0);

// Integer columns must agree exactly, real ones (distance, lambda) to TOL.
function expectTreeRows(actual, expected, label) {
  expect(actual.length, label).toBe(expected.length);
  actual.forEach((row, i) => {
    expect([row[0], row[1], row[3]], `${label} row ${i}`).toEqual([expected[i][0], expected[i][1], expected[i][3]]);
    const diff = row[2] === expected[i][2] ? 0 : Math.abs(row[2] - expected[i][2]);
    expect(diff, `${label} row ${i} value`).toBeLessThanOrEqual(TOL);
  });
}

describe('HDBSCAN against scikit-learn 1.3', () => {
  const caseName = (c) => `${c.dataset} ${JSON.stringify(c.options)}`;

  it.each(fixture.cases.map((c) => [caseName(c), c]))('%s', (_name, c) => {
    const model = new HDBSCAN(c.options).fit(fixture.datasets[c.dataset]);
    expect(maxAbsDiff(model.coreDistances, c.coreDistances)).toBeLessThanOrEqual(TOL);
    expectTreeRows(sltRows(model), c.singleLinkageTree, 'single-linkage tree');
    expectTreeRows(ctRows(model), c.condensedTree, 'condensed tree');
    expect(model.labels).toEqual(c.labels);
    expect(model.probabilities).toHaveLength(c.probabilities.length);
    expect(maxAbsDiff(model.probabilities, c.probabilities)).toBeLessThanOrEqual(TOL);
  });

  it('covers the behaviours the cases are meant to exercise', () => {
    const byKey = new Map(fixture.cases.map((c) => [caseName(c), c]));
    const labelsOf = (dataset, options) => byKey.get(`${dataset} ${JSON.stringify(options)}`).labels;
    const clusters = (labels) => new Set(labels.filter((l) => l >= 0)).size;
    // 'leaf' splits the group 'eom' keeps whole.
    expect(clusters(labelsOf('nested', { minClusterSize: 10 }))).toBe(2);
    expect(clusters(labelsOf('nested', { minClusterSize: 10, clusterSelectionMethod: 'leaf' }))).toBe(3);
    // Without allowSingleCluster a single blob is all noise.
    expect(clusters(labelsOf('single', { minClusterSize: 5 }))).toBe(0);
    expect(clusters(labelsOf('single', { minClusterSize: 5, allowSingleCluster: true }))).toBe(1);
    // A selection epsilon merges small splits.
    expect(clusters(labelsOf('noise', { minClusterSize: 3, minSamples: 2, clusterSelectionEpsilon: 0.3 })))
      .toBeLessThan(clusters(new HDBSCAN({ minClusterSize: 3, minSamples: 2 }).fit(fixture.datasets.noise).labels));
    // Duplicates give infinite lambda.
    expect(fixture.cases.some((c) => c.condensedTree.some((r) => r[2] === Infinity))).toBe(true);
  });

  it('sorts tied MST edges as NumPy does (a stable sort orders them differently)', () => {
    const v = [3, 1, 2, 1, 3, 0, 2, 2, 1, 1, 3, 0, 1, 2, 2, 1, 1, 0, 3, 2, 1];
    const order = Array.from(argsortLikeNumpy(v));
    expect(order.map((i) => v[i])).toEqual([...v].sort((a, b) => a - b));
    // np.argsort(v) with NumPy 1.26 (introsort; this input is longer than its insertion-sort cutoff).
    expect(order).toEqual([17, 11, 5, 15, 12, 9, 16, 20, 3, 1, 8, 6, 19, 2, 13, 14, 7, 18, 0, 4, 10]);
  });

  it.skipIf(process.env.TANGENT_REGRESSION_REFERENCES !== '1')(
    'the Python script still reproduces the committed fixture',
    () => {
      const dir = mkdtempSync(join(tmpdir(), 'hdbscan-ref-'));
      try {
        const out = join(dir, 'hdbscan-sklearn.json');
        execFileSync('python3', [SCRIPT, out], { encoding: 'utf8', timeout: 60_000 });
        const { meta: _m1, ...fresh } = readFixture(out);
        const { meta: _m2, ...committed } = fixture;
        expect(fresh).toEqual(committed);
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    },
  );
});

describe('HDBSCAN estimator', () => {
  const X = fixture.datasets.nested;
  const records = X.map(([a, b]) => ({ a, b, tag: 'x' }));

  it('uses minClusterSize as minSamples by default and agrees across input forms', () => {
    const model = new HDBSCAN({ minClusterSize: 10 });
    expect(model.minClusterSize).toBe(10);
    expect(model.minSamples).toBeNull();
    model.fit(X);
    expect(model.model.minSamples).toBe(10);
    expect(new HDBSCAN({ minClusterSize: 10, minSamples: 10 }).fitPredict(X)).toEqual(model.labels);
    expect(new HDBSCAN({ minClusterSize: 10 }).fit({ data: records, columns: ['a', 'b'] }).labels)
      .toEqual(model.labels);
    expect(hdbscan.fit(X, { minClusterSize: 10 }).probabilities).toEqual(model.probabilities);
    expect(model.nClusters).toBe(2);
    expect(model.nNoise).toBe(0);
    expect(model.stabilities.map((s) => s.clusterId)).toEqual([0, 1]);
    const summary = model.summary();
    expect(summary.clusterSizes).toEqual([30, 40]);
    expect(summary.minClusterSize).toBe(10);
  });

  it('round-trips through JSON, infinite lambdas included', () => {
    const model = new HDBSCAN({ minClusterSize: 3, minSamples: 2 }).fit(fixture.datasets.ties);
    expect(model.condensedTree.some((r) => r.lambdaVal === Infinity)).toBe(true);
    const restored = HDBSCAN.fromJSON(JSON.parse(JSON.stringify(model.toJSON())));
    expect(restored.getParams()).toEqual(model.getParams());
    for (const key of ['labels', 'probabilities', 'condensedTree', 'singleLinkageTree', 'stabilities']) {
      expect(restored[key], key).toEqual(model[key]);
    }
  });

  it('applies setParams to the next fit', () => {
    const model = new HDBSCAN({ minClusterSize: 10 }).fit(X);
    model.setParams({ clusterSelectionMethod: 'leaf' }).fit(X);
    expect(model.clusterSelectionMethod).toBe('leaf');
    expect(model.nClusters).toBe(3);
    expect(() => model.setParams({ metric: 'cosine' })).toThrow(/unknown metric/);
  });

  it('rejects invalid options and data', () => {
    expect(() => new HDBSCAN({ minClusterSize: 1 })).toThrow(/minClusterSize/);
    expect(() => new HDBSCAN({ clusterSelectionMethod: 'max' })).toThrow(/clusterSelectionMethod/);
    expect(() => new HDBSCAN({ alpha: 0 })).toThrow(/alpha/);
    expect(() => new HDBSCAN({ clusterSelectionEpsilon: -1 })).toThrow(/clusterSelectionEpsilon/);
    expect(() => new HDBSCAN({ minSamples: 20 }).fit(X.slice(0, 10))).toThrow(/minSamples \(20\)/);
    expect(() => new HDBSCAN().fit([[1, 2]])).toThrow(/at least 2/);
    expect(() => new HDBSCAN({ minClusterSize: 2 }).fit([[1, 2], [NaN, 1], [0, 0]])).toThrow(/finite/);
    expect(() => new HDBSCAN().summary()).toThrow(/fitted/);
  });
});

describe('HDBSCAN plot helpers', () => {
  const X = fixture.datasets.nested;
  const model = new HDBSCAN({ minClusterSize: 10, clusterSelectionMethod: 'leaf' }).fit(X);
  // Real Observable Plot marks; only the final plot() call, which needs a DOM, is stubbed.
  const renderer = { ...Plot, plot: (spec) => spec };

  it('plotCondensedTree draws one box per condensed-tree cluster and marks the selected ones', () => {
    const spec = plot.plotCondensedTree(model);
    expect(spec.type).toBe('condensedTree');
    expect(spec.marks.map((m) => m.type)).toEqual(['rect', 'link', 'text']);
    const nodes = new Set(model.condensedTree.filter((r) => r.childSize > 1).map((r) => r.child));
    expect(spec.data.clusters).toHaveLength(nodes.size + 1);
    expect(spec.data.clusters.filter((c) => c.selected === 'selected').map((c) => c.node).sort())
      .toEqual(model.stabilities.map((s) => s.node).sort());
    expect(spec.data.splits.length).toBeGreaterThan(0);
    for (const c of spec.data.clusters) {
      expect(c.y2).toBeGreaterThanOrEqual(c.y1);
      expect(c.x2 - c.x1).toBe(c.size);
    }
    expect(spec.data.condensedTree).toBe(model.condensedTree);
    const rendered = spec.show(renderer);
    expect(rendered.marks).toHaveLength(3);
    expect(plot.plotHDBSCAN(model, { showStability: false }).marks).toHaveLength(2);
  });

  it('plotCondensedTree clips infinite lambdas', () => {
    const ties = new HDBSCAN({ minClusterSize: 3, minSamples: 2 }).fit(fixture.datasets.ties);
    const spec = plot.plotCondensedTree(ties);
    expect(spec.data.clusters.some((c) => c.death === Infinity)).toBe(true);
    expect(spec.data.clusters.every((c) => Number.isFinite(c.y1) && Number.isFinite(c.y2))).toBe(true);
    spec.show(renderer);
  });

  it('plotHDBSCANDendrogram gives merges the dendrogram renderer can follow', () => {
    const spec = plot.plotHDBSCANDendrogram(model);
    const { nodes, merges } = spec.data;
    expect(nodes).toHaveLength(X.length);
    expect(merges).toHaveLength(X.length - 1);
    const key = (ids) => [...ids].sort((a, b) => a - b).join('|');
    const known = new Set(nodes.map((n) => key([n.id])));
    merges.forEach((m, i) => {
      expect(known.has(key(m.cluster1)) && known.has(key(m.cluster2))).toBe(true);
      expect(m.cluster1.length + m.cluster2.length).toBe(m.size);
      expect(m.height).toBe(model.singleLinkageTree[i].distance);
      known.add(key([...m.cluster1, ...m.cluster2]));
    });
    expect(merges.at(-1).size).toBe(X.length);
    const rendered = spec.show((s) => s);
    expect(rendered.config.linkage).toBe('hdbscan');
  });

  it('plotClusterMembership plots points when given data, bars otherwise', () => {
    const withData = plot.plotClusterMembership(model, X);
    expect(withData.marks[0].type).toBe('dot');
    expect(withData.data.values[0]).toMatchObject({ x: X[0][0], y: X[0][1], cluster: String(model.labels[0]) });
    withData.show(renderer);
    const records = X.map(([u, v]) => ({ u, v }));
    const fromRecords = plot.plotClusterMembership(model, records, { columns: ['u', 'v'], showNoise: false });
    expect(fromRecords.data.values).toHaveLength(X.length - model.nNoise);
    expect(fromRecords.data.values.every((v) => v.x !== undefined && v.cluster !== 'noise')).toBe(true);
    const bars = plot.plotClusterMembership(model);
    expect(bars.marks[0].type).toBe('barX');
    expect(bars.data.values.map((v) => v.probability)).toEqual(model.probabilities);
  });

  it('plotClusterStability and the dashboard', () => {
    const spec = plot.plotClusterStability(model);
    expect(spec.marks[0].type).toBe('barY');
    expect(spec.data.values.map((v) => v.stability)).toEqual(model.stabilities.map((s) => s.stability));
    expect(spec.data.values.map((v) => v.size)).toEqual(model.summary().clusterSizes);
    spec.show(renderer);
    const dashboard = plot.plotHDBSCANDashboard(model, X);
    expect(Object.keys(dashboard.plots)).toEqual(['membership', 'condensedTree', 'stability']);
    const allNoise = new HDBSCAN({ minClusterSize: 5 }).fit(fixture.datasets.single);
    expect(plot.plotClusterStability(allNoise).data.values).toEqual([]);
    expect(() => plot.plotCondensedTree({ labels: [] })).toThrow(/fitted HDBSCAN/);
  });
});
