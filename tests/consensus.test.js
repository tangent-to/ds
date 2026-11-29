import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { ConsensusCluster } from '../src/clustering/ConsensusCluster.js';
import { HCA } from '../src/ml/estimators/HCA.js';
import { KMeans } from '../src/ml/estimators/KMeans.js';
import { adjustedRandIndex } from '../src/ml/metrics.js';

// SciPy connected components and sklearn adjusted_rand_score:
// tests_compare-to-python/consensus_reference.py
const ref = JSON.parse(readFileSync(new URL('./fixtures/consensus-sklearn.json', import.meta.url), 'utf8'));
const TOL = 1e-12;

// An "estimator" whose labels are given, to feed the reference labelings in
class Fixed {
  constructor(labels) { this.labels = labels; }
  fit() { return this; }
}

const consensusOf = ({ labelings, threshold }) => new ConsensusCluster({
  estimators: labelings.map((l) => new Fixed(l)),
  threshold,
}).fit(labelings[0].map((_, i) => [i]));

describe('ConsensusCluster against SciPy and scikit-learn', () => {
  it('co-association and consensus clusters match the reference', () => {
    for (const c of ref.cases) {
      const cc = consensusOf(c);
      cc.coAssocMatrix.forEach((row, i) => row.forEach((v, j) => expect(Math.abs(v - c.coAssoc[i][j])).toBeLessThanOrEqual(TOL)));
      // Same partition (the cluster numbers may differ)
      expect(cc._adjustedRandIndex(cc.labels, c.consensus)).toBe(1);
      expect(cc.nClusters).toBe(new Set(c.consensus).size);
    }
  });

  it("getEstimatorAgreement's ari is sklearn's adjusted_rand_score", () => {
    for (const c of ref.cases) {
      const agreement = consensusOf(c).getEstimatorAgreement();
      agreement.forEach((a, i) => expect(Math.abs(a.ari - c.ari[i]), `labeling ${i}`).toBeLessThanOrEqual(TOL));
    }
  });

  it('the adjusted Rand index matches sklearn, degenerate partitions included', () => {
    const cc = consensusOf(ref.cases[0]);
    for (const { a, b, ari } of ref.pairs) {
      expect(Math.abs(cc._adjustedRandIndex(a, b) - ari)).toBeLessThanOrEqual(TOL);
      expect(Math.abs(cc._adjustedRandIndex(b, a) - ari)).toBeLessThanOrEqual(TOL);
    }
  });
});

// sklearn's adjusted_rand_score on edge cases (tests_compare-to-python/clustering_metrics.py)
const metricsRef = JSON.parse(readFileSync(new URL('./fixtures/clustering-metrics-sklearn.json', import.meta.url), 'utf8'));

describe('ml.metrics.adjustedRandIndex is sklearn\'s adjusted_rand_score', () => {
  it.each(metricsRef.ari.map((c) => [c.name, c]))('%s', (_name, { a, b, ari }) => {
    // The pair counts are exact integers, so the score is sklearn's to the bit
    expect(adjustedRandIndex(a, b)).toBe(ari);
    expect(adjustedRandIndex(b, a)).toBe(ari);
  });

  it('on the consensus pairs, degenerate partitions included', () => {
    for (const { a, b, ari } of ref.pairs) {
      expect(Math.abs(adjustedRandIndex(a, b) - ari)).toBeLessThanOrEqual(TOL);
    }
  });

  it('keeps labels of different types apart (1 is not "1")', () => {
    expect(adjustedRandIndex([1, 1, '1', '1'], [0, 0, 1, 1])).toBe(1);
  });

  it.skipIf(process.env.TANGENT_REGRESSION_REFERENCES !== '1')('the Python script still reproduces the fixture', () => {
    const dir = mkdtempSync(join(tmpdir(), 'clustering-metrics-'));
    try {
      const out = join(dir, 'clustering-metrics-sklearn.json');
      const script = fileURLToPath(new URL('../tests_compare-to-python/clustering_metrics.py', import.meta.url));
      execFileSync('python3', [script, out], { encoding: 'utf8', timeout: 60_000 });
      const { meta: _m1, ...fresh } = JSON.parse(readFileSync(out, 'utf8'));
      const { meta: _m2, ...committed } = metricsRef;
      expect(fresh).toEqual(committed);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('ConsensusCluster', () => {
  const X = [[0, 0], [0, 1], [1, 0], [1, 1], [5, 5], [5, 6], [6, 5], [10, 0], [10, 1], [11, 0]];
  const rows = X.map(([u, v]) => ({ u, v, name: `p${u}${v}` }));
  const arqueroLike = { objects: () => rows.map((r) => ({ ...r })), numRows: () => rows.length };
  const estimators = () => [new KMeans({ k: 3, seed: 1 }), new HCA({ k: 3, linkage: 'average' })];

  it('fits a matrix, a table (rows or Arquero) with columns, and rows or an Arquero table alone', () => {
    const expected = new ConsensusCluster({ estimators: estimators() }).fit(X).labels;
    const inputs = [
      { data: rows, columns: ['u', 'v'] },
      { data: arqueroLike, columns: ['u', 'v'] },
      { data: arqueroLike, X: ['u', 'v'] },
      rows,
      arqueroLike,
    ];
    for (const input of inputs) {
      expect(new ConsensusCluster({ estimators: estimators() }).fit(input).labels).toEqual(expected);
    }
  });

  it('round-trips through toJSON/fromJSON', () => {
    const cc = new ConsensusCluster({ estimators: estimators(), threshold: 0.6 }).fit(X);
    const back = ConsensusCluster.fromJSON(JSON.parse(JSON.stringify(cc.toJSON())));
    expect(back.labels).toEqual(cc.labels);
    expect(back.coAssocMatrix).toEqual(cc.coAssocMatrix);
    expect(back.threshold).toBe(0.6);
    expect(back.getConsensusStrength()).toEqual(cc.getConsensusStrength());
    expect(back.getClusterStrength()).toEqual(cc.getClusterStrength());
    expect(back.getEstimatorAgreement()).toEqual(cc.getEstimatorAgreement());
    expect(back.summary()).toEqual(cc.summary());
    expect(() => back.fit(X)).toThrow(/estimator/);
  });
});
