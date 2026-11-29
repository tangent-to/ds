import { describe, it, expect } from 'vitest';
import { OneSampleTTest, TwoSampleTTest, ChiSquareTest, OneWayAnova, TukeyHSD, hypothesis, pearsonCorrelation } from '../src/stats/index.js';
import { approxEqual } from '../src/core/math.js';

describe('statistical tests', () => {
  describe('oneSampleTTest', () => {
    it('should perform one-sample t-test', () => {
      const sample = [5, 6, 7, 8, 9];
      const test = new OneSampleTTest();
      test.fit(sample, { mu: 5 });
      const result = test.summary();
      
      expect(result.mean).toBe(7);
      expect(result.df).toBe(4);
      expect(result.statistic).toBeGreaterThan(0);
      expect(result.pValue).toBeGreaterThan(0);
      expect(result.pValue).toBeLessThan(1);
    });

    it('should test against different hypothesized mean', () => {
      const sample = [10, 11, 12, 13, 14];
      const test = new OneSampleTTest();
      test.fit(sample, { mu: 12 });
      const result = test.summary();
      
      expect(result.mean).toBe(12);
      expect(approxEqual(result.pValue, 1, 0.5)).toBe(true); // should be close to 1
    });

    it('should support one-sided tests', () => {
      const sample = [10, 11, 12, 13, 14];
      const test = new OneSampleTTest();
      test.fit(sample, { mu: 8, alternative: 'greater' });
      const resultLess = test.summary();
      expect(resultLess.pValue).toBeLessThan(0.5);
    });
  });

  describe('twoSampleTTest', () => {
    it('should perform two-sample t-test', () => {
      const sample1 = [1, 2, 3, 4, 5];
      const sample2 = [3, 4, 5, 6, 7];
      const test = new TwoSampleTTest();
      test.fit(sample1, sample2);
      const result = test.summary();
      
      expect(result.mean1).toBe(3);
      expect(result.mean2).toBe(5);
      expect(result.df).toBe(8);
      expect(result.statistic).toBeLessThan(0); // mean1 < mean2
    });

    it('should detect no difference when samples are similar', () => {
      const sample1 = [5, 6, 7, 8, 9];
      const sample2 = [5, 6, 7, 8, 9];
      const test = new TwoSampleTTest();
      test.fit(sample1, sample2);
      const result = test.summary();
      
      expect(approxEqual(result.statistic, 0, 0.001)).toBe(true);
    });
  });

  describe('chiSquareTest', () => {
    it('should perform chi-square goodness of fit test', () => {
      const observed = [10, 20, 30];
      const expected = [15, 20, 25];
      const test = new ChiSquareTest();
      test.fit(observed, expected);
      const result = test.summary();
      
      expect(result.df).toBe(2);
      expect(result.statistic).toBeGreaterThan(0);
      expect(result.pValue).toBeGreaterThan(0);
      expect(result.pValue).toBeLessThan(1);
    });

    it('should return perfect fit for identical distributions', () => {
      const observed = [10, 20, 30];
      const expected = [10, 20, 30];
      const test = new ChiSquareTest();
      test.fit(observed, expected);
      const result = test.summary();
      
      expect(result.statistic).toBe(0);
    });
  });

  describe('oneWayAnova', () => {
    it('should perform one-way ANOVA', () => {
      const group1 = [1, 2, 3];
      const group2 = [4, 5, 6];
      const group3 = [7, 8, 9];
      const test = new OneWayAnova();
      test.fit([group1, group2, group3]);
      const result = test.summary();
      
      expect(result.dfBetween).toBe(2);
      expect(result.dfWithin).toBe(6);
      expect(result.statistic).toBeGreaterThan(0);
      expect(result.MSbetween).toBeGreaterThan(result.MSwithin);
    });

    it('should detect no difference for identical groups', () => {
      const group1 = [5, 5, 5];
      const group2 = [5, 5, 5];
      const group3 = [5, 5, 5];
      const test = new OneWayAnova();
      test.fit([group1, group2, group3]);
      const result = test.summary();

      expect(result.MSbetween).toBe(0);
    });
  });

  it('names the groups of a two-sample table fit, mean1 the first to appear', () => {
    const data = [['b', 5.1], ['a', 1.1], ['b', 5.3], ['a', 1.3], ['b', 4.9], ['a', 0.9]]
      .map(([group, y]) => ({ group, y }));
    const { groupNames, mean1, mean2 } = new TwoSampleTTest().fit({ data, groups: 'group', value: 'y' }).summary();
    expect(groupNames).toEqual(['b', 'a']);
    expect(mean1).toBeCloseTo(5.1, 12);
    expect(mean2).toBeCloseTo(1.1, 12);
  });

  describe('tukeyHSD', () => {
    it.each([
      {
        name: 'balanced groups',
        groups: [[1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 5, 6, 7]],
        alpha: 0.05,
        expected: [
          [0.5907706083, -3.6678636521, 1.6678636521],
          [0.1545799684, -4.6678636521, 0.6678636521],
          [0.5907706083, -3.6678636521, 1.6678636521],
        ],
      },
      {
        name: 'unequal group sizes and 99% confidence',
        groups: [[2, 4], [3, 5, 9], [6, 7, 8, 10, 12], [2, 3, 4, 4]],
        alpha: 0.01,
        expected: [
          [0.5531447822, -10.7062727103, 5.3729393769],
          [0.0468672255, -12.9684206505, 1.7684206505],
          [0.9990869458, -7.8770399765, 7.3770399765],
          [0.3029950766, -9.3650181682, 3.4983515015],
          [0.4909351747, -4.3097503391, 9.1430836724],
          [0.0182542649, -0.5578797619, 11.2578797619],
        ],
      },
      {
        name: 'two groups',
        groups: [[1, 3, 9], [2, 4, 6, 10]],
        alpha: 0.10,
        expected: [[0.6993154670, -6.9114200119, 4.5780866785]],
      },
    ])('matches R TukeyHSD for $name', ({ groups, alpha, expected }) => {
      // R's TukeyHSD(aov(y ~ group), conf.level = 1 - alpha) reports j − i.
      // The intervals below use this API's i − j convention and pair order.
      const { comparisons } = new TukeyHSD({ alpha }).fit(groups).summary();
      expect(comparisons).toHaveLength(expected.length);
      comparisons.forEach(({ pValue, lowerCI, upperCI, significant }, i) => {
        const [p, lower, upper] = expected[i];
        expect(pValue).toBeCloseTo(p, 7);
        expect(lowerCI).toBeCloseTo(lower, 7);
        expect(upperCI).toBeCloseTo(upper, 7);
        expect(significant).toBe(p < alpha);
      });
    });

    it('labels a table fit by its groups\' levels, as R\'s TukeyHSD(aov(y ~ g))', () => {
      const g = ['ctrl', 'trtB', 'trtA', 'ctrl', 'trtB', 'trtA', 'ctrl', 'trtB', 'trtA', 'trtB'];
      const y = [4.2, 5.9, 5.1, 3.9, 6.3, 4.8, 4.5, 6.1, 5.3, 5.8];
      const data = g.map((group, i) => ({ group, y: y[i] }));
      // R: rows 'b-a' (levels in factor order) with diff = mean(b) - mean(a),
      // lwr, upr, p adj
      const R = {
        'trtA-ctrl': [0.866666666667, 0.254165547628, 1.47916778571, 0.010227584916],
        'trtB-ctrl': [1.825, 1.252057665885, 2.39794233411, 0.000082871819],
        'trtB-trtA': [0.958333333333, 0.385390999219, 1.53127566745, 0.004203850488],
      };
      // scipy.stats.tukey_hsd, same rows: R's qtukey iterates to eps = 1e-4
      // and its ptukey is about 2e-8 off here (2e-4 relative); ds agrees with
      // SciPy much more closely
      const scipy = {
        'trtA-ctrl': [0.8666666666666663, 0.2541655513750005, 1.479167781958332, 0.010227583070570923],
        'trtB-ctrl': [1.8249999999999993, 1.2520576693904146, 2.3979423306095837, 8.285231301019547e-05],
        'trtB-trtA': [0.958333333333333, 0.3853910027237484, 1.5312756639429177, 0.004203847778375125],
      };
      const result = new TukeyHSD().fit({ data, groups: 'group', value: 'y' }).summary();
      expect(result.groupNames).toEqual(['ctrl', 'trtB', 'trtA']);
      expect(result.comparisons.map((c) => c.groupLabels)).toEqual([['ctrl', 'trtB'], ['ctrl', 'trtA'], ['trtB', 'trtA']]);
      for (const { groupLabels: [a, b], diff, lowerCI, upperCI, pValue } of result.comparisons) {
        // ds reports a - b; R's row is either 'a-b' or 'b-a'
        const row = R[`${a}-${b}`] ? `${a}-${b}` : `${b}-${a}`;
        const sign = row === `${a}-${b}` ? 1 : -1;
        const ours = [sign * diff, sign > 0 ? lowerCI : -upperCI, sign > 0 ? upperCI : -lowerCI, pValue];
        ours.slice(0, 3).forEach((v, k) => expect(v).toBeCloseTo(R[row][k], 7));
        expect(Math.abs(pValue - R[row][3]) / R[row][3]).toBeLessThan(5e-4);
        ours.slice(0, 3).forEach((v, k) => expect(Math.abs(v - scipy[row][k]) / scipy[row][k]).toBeLessThan(1e-9));
        // Both integrate the studentized range numerically: 1e-7 apart at p = 8e-5
        expect(Math.abs(pValue - scipy[row][3]) / scipy[row][3]).toBeLessThan(2e-7);
      }
    });

    it('handles zero pooled variance and rejects undefined pooled variance', () => {
      const { comparisons } = TukeyHSD.compute([[1, 1], [1, 1], [3, 3]]);
      expect(comparisons[0]).toMatchObject({ pValue: 1, qStatistic: 0, lowerCI: 0, upperCI: 0 });
      expect(comparisons[1]).toMatchObject({ pValue: 0, qStatistic: Infinity, lowerCI: -2, upperCI: -2 });
      expect(() => TukeyHSD.compute([[1], [3]])).toThrow('positive residual degrees of freedom');
    });

    it('resolves the upper tail with one residual degree of freedom', () => {
      // scipy.stats.studentized_range.sf(30, 3, 1) and isf(0.05, 3, 1).
      const { comparisons, dfWithin } = TukeyHSD.compute([[-1, 1], [0], [30 * Math.SQRT2]]);
      const { pValue, qStatistic, diff, upperCI, significant } = comparisons[2];
      expect(dfWithin).toBe(1);
      expect(qStatistic).toBeCloseTo(30);
      expect(pValue).toBeCloseTo(0.0449700367, 8);
      expect((upperCI - diff) / Math.SQRT2).toBeCloseTo(26.9755298695, 6);
      expect(significant).toBe(true);
    });

    it('should perform Tukey HSD post-hoc test', () => {
      const group1 = [1, 2, 3];
      const group2 = [4, 5, 6];
      const group3 = [7, 8, 9];
      const test = new TukeyHSD();
      test.fit([group1, group2, group3]);
      const result = test.summary();

      expect(result.numGroups).toBe(3);
      expect(result.comparisons.length).toBe(3); // 3 choose 2 = 3 comparisons
      expect(result.groupMeans).toEqual([2, 5, 8]);
      expect(result.alpha).toBe(0.05);

      // Check structure of comparisons
      const comp = result.comparisons[0];
      expect(comp).toHaveProperty('groups');
      expect(comp).toHaveProperty('diff');
      expect(comp).toHaveProperty('lowerCI');
      expect(comp).toHaveProperty('upperCI');
      expect(comp).toHaveProperty('pValue');
      expect(comp).toHaveProperty('significant');
      expect(comp).toHaveProperty('qStatistic');
    });

    it('should detect significant differences between distinct groups', () => {
      const group1 = [1, 2, 3, 4, 5];
      const group2 = [10, 11, 12, 13, 14];
      const group3 = [20, 21, 22, 23, 24];
      const test = new TukeyHSD();
      test.fit([group1, group2, group3]);
      const result = test.summary();

      // All comparisons should be significant
      result.comparisons.forEach(comp => {
        expect(comp.pValue).toBeLessThan(0.05);
        expect(comp.significant).toBe(true);
      });
    });

    it('should not detect differences for similar groups', () => {
      const group1 = [5, 6, 7];
      const group2 = [5, 6, 7];
      const group3 = [5, 6, 7];
      const test = new TukeyHSD();
      test.fit([group1, group2, group3]);
      const result = test.summary();

      // All differences should be zero
      result.comparisons.forEach(comp => {
        expect(approxEqual(comp.diff, 0, 0.001)).toBe(true);
      });
    });

    it('should support custom alpha level', () => {
      const group1 = [1, 2, 3];
      const group2 = [4, 5, 6];
      const test = new TukeyHSD({ alpha: 0.01 });
      test.fit([group1, group2]);
      const result = test.summary();

      expect(result.alpha).toBe(0.01);
    });

    it('should work with precomputed ANOVA result', () => {
      const groups = [[1, 2, 3], [4, 5, 6], [7, 8, 9]];
      const anova = new OneWayAnova();
      anova.fit(groups);
      const anovaResult = anova.summary();

      const test = new TukeyHSD();
      test.fit(groups, { anovaResult });
      const result = test.summary();

      expect(result.MSwithin).toBe(anovaResult.MSwithin);
      expect(result.dfWithin).toBe(anovaResult.dfWithin);
    });

    it('should throw error with less than 2 groups', () => {
      const test = new TukeyHSD();
      expect(() => test.fit([[1, 2, 3]])).toThrow('Need at least 2 groups');
    });

    it('should produce confidence intervals that contain zero for non-significant differences', () => {
      const group1 = [5, 6, 7, 8, 9];
      const group2 = [5.5, 6.5, 7.5, 8.5, 9.5];
      const test = new TukeyHSD();
      test.fit([group1, group2]);
      const result = test.summary();

      const comp = result.comparisons[0];
      // For small differences, CI should likely contain zero
      if (!comp.significant) {
        expect(comp.lowerCI).toBeLessThanOrEqual(0);
        expect(comp.upperCI).toBeGreaterThanOrEqual(0);
      }
    });

    it('should label groups correctly', () => {
      const group1 = [1, 2, 3];
      const group2 = [4, 5, 6];
      const group3 = [7, 8, 9];
      const test = new TukeyHSD();
      test.fit([group1, group2, group3]);
      const result = test.summary();

      // Check that group labels exist
      result.comparisons.forEach(comp => {
        expect(comp.groupLabels).toHaveLength(2);
        expect(comp.groupLabels[0]).toContain('Group');
        expect(comp.groupLabels[1]).toContain('Group');
      });
    });
  });

  it('gives small p-values to full precision, as R (upper tails, not 1 - cdf)', () => {
    // R 4.5: t.test(var.equal = TRUE), t.test(mu = -3), chisq.test(p = ),
    // kruskal.test, summary(aov()), cor.test, wilcox.test(exact = FALSE, correct = FALSE)
    const x = [1.1, 1.3, 0.9, 1.2, 1.0, 1.15];
    const y = [5.1, 5.3, 4.9, 5.2, 5.0, 5.25];
    const seq = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
    const relErr = (p, ref) => Math.abs(p / ref - 1);
    expect(relErr(hypothesis.twoSampleTTest(x, y).pValue, 4.7653853002808679e-13)).toBeLessThan(1e-9);
    expect(relErr(hypothesis.twoSampleTTest(x, y, { alternative: 'less' }).pValue, 2.3826926501404339e-13))
      .toBeLessThan(1e-9);
    expect(relErr(hypothesis.twoSampleTTest(y, x, { alternative: 'greater' }).pValue, 2.3826926501404339e-13))
      .toBeLessThan(1e-9);
    expect(relErr(hypothesis.oneSampleTTest(x, { mu: -3 }).pValue, 1.0930041767686544e-08)).toBeLessThan(1e-9);
    expect(relErr(hypothesis.chiSquareTest([300, 10, 10], [320 / 3, 320 / 3, 320 / 3]).pValue,
      7.2774876113589556e-115)).toBeLessThan(1e-9);
    expect(relErr(hypothesis.kruskalWallis([seq(1, 20), seq(21, 40), seq(41, 60)]).pValue, 4.0613398001284146e-12))
      .toBeLessThan(1e-9);
    expect(relErr(hypothesis.oneWayAnova([x, y]).pValue, 4.7653853002808174e-13)).toBeLessThan(1e-9);
    const z = seq(1, 20);
    expect(relErr(pearsonCorrelation(z, z.map((v) => v + Math.sin(v) / 10)).pValue,
      8.5446283014532244e-36)).toBeLessThan(1e-9);
    expect(relErr(hypothesis.mannWhitneyU(seq(1, 30), seq(31, 60)).pValue, 2.8719490663203293e-11))
      .toBeLessThan(1e-9);
  });
});
