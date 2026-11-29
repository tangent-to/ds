import { Kernel } from "./base.js";

/**
 * Constant kernel: the same covariance `value` for every pair of inputs, a
 * constant offset when added with `SumKernel` (there is no product kernel;
 * other kernels scale with their `variance`).
 */
export class ConstantKernel extends Kernel {
  /**
   * @param {number|{value?: number, amplitude?: number}} [valueOrOpts=1] - The constant (`amplitude` is an alias)
   */
  constructor(valueOrOpts = 1.0) {
    super();
    if (typeof valueOrOpts === "object") {
      const { value = 1.0, amplitude } = valueOrOpts;
      this.value = amplitude ?? value;
    } else {
      this.value = valueOrOpts;
    }
  }

  /** @returns {number} */
  compute() {
    return this.value;
  }

  /** @returns {Object} */
  getParams() {
    return { value: this.value };
  }

  /** @param {{value?: number, amplitude?: number}} params */
  setParams({ value, amplitude }) {
    if (value !== undefined) this.value = value;
    if (amplitude !== undefined) this.value = amplitude;
  }
}
