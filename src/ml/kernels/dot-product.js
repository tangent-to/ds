import { Kernel } from "./base.js";

/**
 * Dot-product (linear) kernel, `sigma0² + x1 · x2`: added to a `Matern` or
 * `RBF` with `SumKernel`, it gives a global linear trend, as scikit-learn's
 * `DotProduct`.
 */
export class DotProduct extends Kernel {
  /**
   * @param {number|{sigma0?: number, sigma_0?: number}} [sigma0OrOpts=1] - Inhomogeneity `sigma0`, or `{ sigma0 }`
   */
  constructor(sigma0OrOpts = 1.0) {
    super();
    if (typeof sigma0OrOpts === "object" && sigma0OrOpts !== null) {
      this.sigma0 = sigma0OrOpts.sigma0 ?? sigma0OrOpts.sigma_0 ?? 1.0;
    } else {
      this.sigma0 = sigma0OrOpts;
    }
  }

  compute(x1, x2) {
    let dot = 0;
    for (let i = 0; i < x1.length; i++) dot += x1[i] * x2[i];
    return this.sigma0 * this.sigma0 + dot;
  }

  /** @returns {Object} */
  getParams() {
    return { sigma0: this.sigma0 };
  }

  /** @param {{sigma0?: number, sigma_0?: number}} params */
  setParams({ sigma0, sigma_0 } = {}) {
    if (sigma0 !== undefined) this.sigma0 = sigma0;
    if (sigma_0 !== undefined) this.sigma0 = sigma_0;
  }
}
