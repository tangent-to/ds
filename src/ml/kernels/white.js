import { Kernel } from "./base.js";
import { toMatrix } from "../../core/linalg.js";

/**
 * White-noise kernel, `noiseLevel` on the diagonal of K(X, X) only: noise
 * estimated from the data (with `optimize: true`), where the regressor's
 * `alpha` is noise known and fixed, as scikit-learn's `WhiteKernel`.
 *
 * Being in the kernel, the noise enters `predict(X, { returnStd: true })`:
 * the std is that of a new observation, not of the latent function.
 *
 * @example
 * new GaussianProcessRegressor({
 *   kernel: new SumKernel({ kernels: [new RBF(1.0, 1.0), new WhiteKernel(0.1)] }),
 *   optimize: true,
 * });
 */
export class WhiteKernel extends Kernel {
  /**
   * @param {number|{noiseLevel?: number, noiseLevelBounds?: number[]}} [noiseLevelOrOpts=1] - Noise variance, or
   *   options (aliases `noise_level`, `variance`, `noise_level_bounds`); `noiseLevelBounds` is `[low, high]` for
   *   `optimize`, a floor keeping many ARD length scales from driving the noise to zero
   */
  constructor(noiseLevelOrOpts = 1.0) {
    super();
    if (typeof noiseLevelOrOpts === "object" && noiseLevelOrOpts !== null) {
      const o = noiseLevelOrOpts;
      this.noiseLevel = o.noiseLevel ?? o.noise_level ?? o.variance ?? 1.0;
      // [low, high], honoured by hyperparameter optimization. A floor is the
      // usual reason to set it: marginal likelihood with many ARD length
      // scales can drive the noise to zero and explain everything through
      // the kernel, and a floor at the noise you know is there stops that.
      this.noiseLevelBounds = o.noiseLevelBounds ?? o.noise_level_bounds;
    } else {
      this.noiseLevel = noiseLevelOrOpts;
    }
  }

  // `noiseLevel` only when x1 and x2 are the same observation, identified by
  // reference, not by value: two readings of the same input are still
  // independent. `compute(x, x)` is the variance at x.
  /**
   * `noiseLevel` when `x1` and `x2` are the same array (the same observation), else 0.
   * @param {number[]} x1 @param {number[]} x2 @returns {number}
   */
  compute(x1, x2) {
    return x1 === x2 ? this.noiseLevel : 0;
  }

  // Overridden rather than left to the base pointwise loop so the distinction
  // rests on which matrix is being built, not on row identity.
  /**
   * `noiseLevel · I` for K(X1, X1) (no `X2`), zeros for a cross-covariance.
   * @param {number[][]} X1
   * @param {number[][]|null} [X2]
   * @returns {import('../../core/matrix.js').Matrix}
   */
  call(X1, X2 = null) {
    const M1 = toMatrix(X1);
    const n1 = M1.rows;
    const n2 = X2 === null ? n1 : toMatrix(X2).rows;
    const K = new Array(n1);
    for (let i = 0; i < n1; i++) {
      K[i] = new Array(n2).fill(0);
    }
    if (X2 === null) {
      for (let i = 0; i < n1; i++) K[i][i] = this.noiseLevel;
    }
    return toMatrix(K);
  }

  /** @returns {Object} */
  getParams() {
    const p = { noiseLevel: this.noiseLevel };
    if (this.noiseLevelBounds) p.noiseLevelBounds = this.noiseLevelBounds;
    return p;
  }

  /** @param {{noiseLevel?: number, noise_level?: number, variance?: number}} params */
  setParams({ noiseLevel, noise_level, variance }) {
    const v = noiseLevel ?? noise_level ?? variance;
    if (v !== undefined) this.noiseLevel = v;
  }
}
