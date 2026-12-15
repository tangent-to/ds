import { describe, it, expect } from 'vitest';
import { approxEqual, guardFinite, guardPositive, guardProbability, sum, mean, variance, stddev } from '../src/core/math.js';
import * as math from '../src/core/math.js';

describe('math utilities', () => {
  describe('approxEqual', () => {
    it('should return true for approximately equal numbers', () => {
      expect(approxEqual(1.0, 1.00000001, 1e-7)).toBe(true);
      expect(approxEqual(0.1 + 0.2, 0.3, 1e-9)).toBe(true);
    });

    it('should return false for different numbers', () => {
      expect(approxEqual(1.0, 1.1)).toBe(false);
    });
  });

  describe('guard functions', () => {
    it('guardFinite should throw for non-finite values', () => {
      expect(() => guardFinite(Infinity)).toThrow();
      expect(() => guardFinite(NaN)).toThrow();
      expect(guardFinite(42)).toBe(42);
    });

    it('guardPositive should throw for non-positive values', () => {
      expect(() => guardPositive(0)).toThrow();
      expect(() => guardPositive(-1)).toThrow();
      expect(guardPositive(1)).toBe(1);
    });

    it('guardProbability should throw for values outside [0,1]', () => {
      expect(() => guardProbability(-0.1)).toThrow();
      expect(() => guardProbability(1.1)).toThrow();
      expect(guardProbability(0.5)).toBe(0.5);
    });
  });

  describe('basic statistics', () => {
    const data = [1, 2, 3, 4, 5];

    it('should compute sum', () => {
      expect(sum(data)).toBe(15);
    });

    it('should compute mean', () => {
      expect(mean(data)).toBe(3);
    });

    it('should compute variance', () => {
      const sampleVar = variance(data, true);
      expect(approxEqual(sampleVar, 2.5)).toBe(true);
    });

    it('should compute standard deviation', () => {
      const sd = stddev(data, true);
      expect(approxEqual(sd, Math.sqrt(2.5))).toBe(true);
    });
  });
});

describe('missing values in sum, mean, variance and sd', () => {
  // The reported failure: without options, a null was added as 0, and
  // mean([6, 1, 7, 4, 9, null, 1]) returned 4 instead of 4.67.
  const values = [6, 1, 7, 4, 9, null, 1];

  it('refuses a missing value unless told to leave it out', () => {
    expect(() => math.mean(values)).toThrow(/naOmit/);
    expect(() => math.sum(values)).toThrow(/naOmit/);
    expect(() => math.variance(values)).toThrow(/naOmit/);
    expect(() => math.sd([1, NaN, 3])).toThrow(/naOmit/);
    expect(() => math.mean([1, undefined])).toThrow(/naOmit/);
  });

  it('leaves it out with naOmit', () => {
    expect(math.mean(values, { naOmit: true })).toBeCloseTo(28 / 6, 12);
    expect(math.sum(values, { naOmit: true })).toBe(28);
    expect(math.variance(values, true, { naOmit: true })).toBeCloseTo(
      math.variance([6, 1, 7, 4, 9, 1]), 12
    );
  });

  it('reads numbers written as text instead of concatenating them', () => {
    expect(math.sum(['1', '2'])).toBe(3);
    expect(math.mean(['1', '2'])).toBe(1.5);
  });

  it('keeps the fast path for clean arrays', () => {
    expect(math.mean([1, 2, 3])).toBe(2);
    expect(math.sum([])).toBe(0);
    expect(math.mean([])).toBeNaN();
  });
});
