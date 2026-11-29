import { Kernel, checkBlocks } from './base.js';

/**
 * Radial basis function (squared exponential) kernel for
 * `GaussianProcessRegressor`: `variance * exp(-||x1 - x2||² / (2 lengthScale²))`.
 *
 * @example
 * new RBF(1.0, 1.0)                               // lengthScale, variance
 * new RBF({ lengthScale: [1, 2], variance: 0.5 }) // one length scale per input (ARD)
 */
export class RBF extends Kernel {
  /**
   * @param {number|number[]|{lengthScale?: number|number[], variance?: number, amplitude?: number, blocks?: number[],
   *   lengthScaleBounds?: number[], varianceBounds?: number[]}} [lengthScaleOrOpts=1] - Length scale (an array: one
   *   per input dimension), or options: `amplitude` is `variance`, `blocks` as in `Matern`, bounds `[low, high]`
   *   for `optimize`
   * @param {number} [variance=1] - Signal variance
   */
  constructor(lengthScaleOrOpts = 1.0, variance = 1.0) {
    super();
    
    // An ARD length scale is an ARRAY, and `typeof [] === 'object'`, so the
    // options branch would swallow it: `new RBF([1.3, 0.7], 0.8)` used to
    // find no .lengthScale on the array and silently fall back to the
    // defaults, discarding BOTH arguments. Arrays take the positional path.
    if (typeof lengthScaleOrOpts === 'object' && !Array.isArray(lengthScaleOrOpts)) {
      // Object-style constructor
      this.lengthScale = lengthScaleOrOpts.lengthScale ?? lengthScaleOrOpts.length_scale ?? 1.0;
      this.variance = lengthScaleOrOpts.variance ?? lengthScaleOrOpts.amplitude ?? 1.0;
      // ARD by block and optional bounds; see Matern for the reasoning.
      this.blocks = lengthScaleOrOpts.blocks;
      this.lengthScaleBounds = lengthScaleOrOpts.lengthScaleBounds;
      this.varianceBounds = lengthScaleOrOpts.varianceBounds;
    } else {
      // Positional arguments
      this.lengthScale = lengthScaleOrOpts;
      this.variance = variance;
    }
    checkBlocks(this, 'RBF');
  }

  compute(x1, x2) {
    // Length scale may be scalar (isotropic) or a per-dimension array (ARD).
    const l = this.lengthScale;
    const isArr = Array.isArray(l);
    const blocks = this.blocks;
    let scaledSq = 0;
    for (let i = 0; i < x1.length; i++) {
      const li = isArr ? l[blocks ? blocks[i] : i] : l;
      const s = (x1[i] - x2[i]) / li;
      scaledSq += s * s;
    }
    return this.variance * Math.exp(-scaledSq / 2);
  }

  /** @returns {Object} */
  getParams() {
    const p = { lengthScale: this.lengthScale, variance: this.variance };
    if (this.blocks) p.blocks = this.blocks;
    if (this.lengthScaleBounds) p.lengthScaleBounds = this.lengthScaleBounds;
    if (this.varianceBounds) p.varianceBounds = this.varianceBounds;
    return p;
  }

  /** @param {{lengthScale?: number|number[], variance?: number, amplitude?: number}} params */
  setParams({ lengthScale, variance, amplitude }) {
    if (lengthScale !== undefined) this.lengthScale = lengthScale;
    if (variance !== undefined) this.variance = variance;
    if (amplitude !== undefined) this.variance = amplitude;
  }
}
