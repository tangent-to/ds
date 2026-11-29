import { Kernel } from "./base.js";

/**
 * Sum of kernels, such as `RBF` + `WhiteKernel` (learned noise) or `Matern` +
 * `DotProduct` (trend).
 *
 * @example
 * new SumKernel({ kernels: [new RBF(1, 1), new WhiteKernel(0.1)] })
 */
export class SumKernel extends Kernel {
  /**
   * @param {Object} opts
   * @param {Kernel[]} opts.kernels - Kernel instances, at least one
   */
  constructor(opts = {}) {
    super();
    const { kernels = [] } = opts;
    if (!Array.isArray(kernels) || kernels.length === 0) {
      throw new Error("SumKernel requires a non-empty array of kernels");
    }
    kernels.forEach((k, idx) => {
      if (!(k instanceof Kernel)) {
        throw new Error(`SumKernel expects Kernel instances (index ${idx})`);
      }
    });
    this.kernels = kernels;
  }

  compute(x1, x2) {
    return this.kernels.reduce((sum, kernel) => sum + kernel.compute(x1, x2), 0);
  }

  // Sum the children's covariance matrices rather than their pointwise
  // `compute()` values: a WhiteKernel must know whether the matrix being built
  // is K(X, X) or a cross-covariance K(X1, X2), which only `call()` can tell
  // it. Delegating per element would silently drop the noise term (or, worse,
  // leak it into the train/test block).
  /**
   * The summed covariance matrix, `K(X1, X1)` when `X2` is omitted.
   * @param {number[][]} X1
   * @param {number[][]|null} [X2]
   * @returns {import('../../core/matrix.js').Matrix}
   */
  call(X1, X2 = null) {
    const first = this.kernels[0].call(X1, X2);
    for (let k = 1; k < this.kernels.length; k++) {
      const Kk = this.kernels[k].call(X1, X2);
      for (let i = 0; i < first.rows; i++) {
        for (let j = 0; j < first.columns; j++) {
          first.set(i, j, first.get(i, j) + Kk.get(i, j));
        }
      }
    }
    return first;
  }

  /** @returns {{kernels: Array<{type: string, params: Object}>}} */
  getParams() {
    return {
      kernels: this.kernels.map((kernel) => ({
        type: kernel.constructor.name,
        params: kernel.getParams(),
      })),
    };
  }

  /** Throws if given `kernels`: the children cannot be replaced. @param {Object} params */
  setParams({ kernels }) {
    if (kernels) {
      throw new Error("SumKernel.setParams() does not support replacing child kernels");
    }
  }
}
