import { Kernel } from './base.js';

/**
 * Rational quadratic kernel, a mixture of RBF length scales:
 * `variance * (1 + ||x1 - x2||² / (2 alpha lengthScale²))^(-alpha)`; the RBF as alpha → ∞.
 */
export class RationalQuadratic extends Kernel {
  /**
   * @param {number|{lengthScale?: number, alpha?: number, variance?: number, amplitude?: number}}
   *   [lengthScaleOrOpts=1] - Length scale, or options (`amplitude` is `variance`)
   * @param {number} [alpha=1] - Mixture parameter
   * @param {number} [variance=1] - Signal variance
   */
  constructor(lengthScaleOrOpts = 1.0, alpha = 1.0, variance = 1.0) {
    super();

    if (typeof lengthScaleOrOpts === 'object') {
      const {
        lengthScale = 1.0,
        alpha: alphaOpt = 1.0,
        variance: varianceOpt = 1.0,
        amplitude,
      } = lengthScaleOrOpts;
      this.lengthScale = lengthScale;
      this.alpha = alphaOpt;
      this.variance = amplitude ?? varianceOpt;
    } else {
      this.lengthScale = lengthScaleOrOpts;
      this.alpha = alpha;
      this.variance = variance;
    }
  }

  compute(x1, x2) {
    let squaredDistance = 0;
    for (let i = 0; i < x1.length; i++) {
      const diff = x1[i] - x2[i];
      squaredDistance += diff * diff;
    }
    const term = 1 + squaredDistance / (2 * this.alpha * this.lengthScale * this.lengthScale);
    return this.variance * Math.pow(term, -this.alpha);
  }

  /** @returns {Object} */
  getParams() {
    return {
      lengthScale: this.lengthScale,
      alpha: this.alpha,
      variance: this.variance
    };
  }

  /** @param {{lengthScale?: number, alpha?: number, variance?: number, amplitude?: number}} params */
  setParams({ lengthScale, alpha, variance, amplitude }) {
    if (lengthScale !== undefined) this.lengthScale = lengthScale;
    if (alpha !== undefined) this.alpha = alpha;
    if (variance !== undefined) this.variance = variance;
    if (amplitude !== undefined) this.variance = amplitude;
  }
}
