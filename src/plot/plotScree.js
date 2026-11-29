import { attachShow } from './show.js';

/**
 * Scree plot: percent of variance explained per component, as a plot
 * specification; `.show(Plot)` renders it with Observable Plot.
 *
 * @param {{varianceExplained: number[]}} result - A fitted model's `.model`, e.g. `pca.model`
 * @param {Object} [options]
 * @param {number} [options.width=640]
 * @param {number} [options.height=300]
 * @param {boolean} [options.cumulative=false] - Also draw the cumulative percentage
 * @returns {Object} Plot specification with a `show(Plot)` method
 */
export function plotScree(result, {
  width = 640,
  height = 300,
  cumulative = false,
} = {}) {
  const { varianceExplained } = result;

  if (!varianceExplained) {
    throw new Error('plotScree requires result.varianceExplained');
  }

  const data = varianceExplained.map((variance, i) => {
    const entry = {
      component: i + 1,
      variance: variance * 100,
      label: `PC${i + 1}`,
    };

    if (cumulative) {
      const cumSum = varianceExplained
        .slice(0, i + 1)
        .reduce((sum, v) => sum + v, 0);
      entry.cumulative = cumSum * 100;
    }

    return entry;
  });

  const config = {
    type: 'scree',
    width,
    height,
    data: { components: data },
    axes: {
      x: { label: 'Principal Component' },
      y: { label: 'Variance Explained (%)' },
    },
    marks: [
      {
        type: 'line',
        data: 'components',
        x: 'component',
        y: cumulative ? 'cumulative' : 'variance',
        stroke: 'steelblue',
        strokeWidth: 2,
      },
      {
        type: 'dot',
        data: 'components',
        x: 'component',
        y: cumulative ? 'cumulative' : 'variance',
        fill: 'steelblue',
        r: 5,
      },
    ],
  };

  return attachShow(config);
}
