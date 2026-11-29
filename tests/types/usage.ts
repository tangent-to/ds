// Type-checked by tests/docs.test.js against types/, through the package's
// own name, as a TypeScript user would import it.
import { help, ml, mva, stats, version } from '@tangent.to/ds';

const rows = [
  { mass: 3750, bill: 39.1, species: 'Adelie', male: true },
  { mass: 5700, bill: 50.0, species: 'Gentoo', male: true },
  { mass: 3250, bill: 40.3, species: 'Adelie', male: false },
];

const glm = new stats.GLM({ family: 'binomial', link: 'logit' }).fit('male ~ mass + species', rows);
const probabilities: any[] = glm.predict({ data: rows });
const report: string = glm.summary();
const intervals: { lower: number; upper: number }[] = glm.confint();
const lm = new stats.GLM().fit({ X: ['bill'], y: 'mass', data: rows });
const ridge = new stats.GLM({ regularization: { alpha: 1 } }).fit([[1], [2], [3]], [1, 2, 4]);

const pca = new mva.PCA({ scale: true }).fit({ data: rows, columns: ['mass', 'bill'] });
const explained: number[] = pca.cumulativeVariance();

const km = new ml.KMeans({ k: 2, seed: 1 }).fit({ data: rows, columns: ['mass', 'bill'] });
const clusters: number[] = km.predict([[4000, 42]]);

const text: Promise<string> = help('GLM');
const s: string = version;
// @ts-expect-error: there is no 'logistic' family; it is 'binomial'
new stats.GLM({ family: 'logistic' });
export { probabilities, report, intervals, lm, ridge, explained, clusters, text, s };
