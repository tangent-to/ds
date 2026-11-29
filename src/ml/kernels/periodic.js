import { Kernel } from './base.js';

/**
 * Periodic kernel for repeating patterns:
 * `variance * exp(-2 sin²(π ||x1 - x2|| / period) / lengthScale²)`.
 */
export class Periodic extends Kernel {
  /**
   * @param {number} [lengthScale=1] - Smoothness within a period
   * @param {number} [period=1] - Distance between repetitions
   * @param {number} [variance=1] - Signal variance
   */
  constructor(lengthScale = 1.0, period = 1.0, variance = 1.0) {
    super();
    this.lengthScale = lengthScale;
    this.period = period;
    this.variance = variance;
  }

  compute(x1, x2) {
    // For 1D, compute distance; for multi-D, use Euclidean
    let distance = 0;
    for (let i = 0; i < x1.length; i++) {
      const diff = x1[i] - x2[i];
      distance += diff * diff;
    }
    distance = Math.sqrt(distance);

    const sinTerm = Math.sin(Math.PI * distance / this.period);
    return this.variance * Math.exp(-2 * sinTerm * sinTerm / (this.lengthScale * this.lengthScale));
  }

  /** @returns {Object} */
  getParams() {
    return {
      lengthScale: this.lengthScale,
      period: this.period,
      variance: this.variance
    };
  }

  /** @param {{lengthScale?: number, period?: number, variance?: number}} params */
  setParams({ lengthScale, period, variance }) {
    if (lengthScale !== undefined) this.lengthScale = lengthScale;
    if (period !== undefined) this.period = period;
    if (variance !== undefined) this.variance = variance;
  }
}
