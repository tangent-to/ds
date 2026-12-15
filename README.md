# @tangent.to/ds

Data science in JavaScript (ESM): statistics, machine learning, multivariate
analysis, and plot specifications for Observable Plot. Runs in the browser,
Node and Deno.

Documentation: <https://tangent-to.github.io/ds/>

## Install

No install needed in the browser or an Observable notebook:

```javascript
import { core, stats, ml, mva, plot } from 'https://esm.sh/@tangent.to/ds';
```

For a bundler, Node or Deno:

```bash
npm install @tangent.to/ds
deno add jsr:@tangent/ds
```

Types ship with the package. In a notebook, `await ds.help('GLM')` returns an
export's documentation; `llms-full.txt` in the package holds all of it.

## Quick start

```javascript
import { stats, ml, mva } from '@tangent.to/ds';

const data = [
  { x: 1, z: 0.2, y: 2.1, group: 'a' },
  { x: 2, z: 0.1, y: 3.9, group: 'a' },
  { x: 3, z: 0.4, y: 6.2, group: 'a' },
  { x: 4, z: 0.3, y: 7.8, group: 'b' },
  { x: 5, z: 0.9, y: 10.1, group: 'b' },
  { x: 6, z: 0.7, y: 12.2, group: 'b' },
];

// Linear model from a formula
const lm = new stats.GLM({ family: 'gaussian' });
lm.fit({ formula: 'y ~ x + z', data });
console.log(lm.summary());

// Two-sample t-test
const a = data.filter((d) => d.group === 'a').map((d) => d.y);
const b = data.filter((d) => d.group === 'b').map((d) => d.y);
console.log(stats.hypothesis.twoSampleTTest(a, b).pValue);

// k-means
const km = new ml.KMeans({ k: 2, seed: 1 });
km.fit({ data, columns: ['x', 'y'] });
console.log(km.labels);

// PCA
const pca = new mva.PCA({ center: true, scale: true });
pca.fit({ data, columns: ['x', 'z', 'y'] });
console.log(pca.model.varianceExplained);
```

Estimators follow scikit-learn's `fit` / `predict` / `transform` and accept
numeric arrays or `{ data, ... }` objects with column names.

## Modules

- `core`: linear algebra, tables, math, optimization, formulas, persistence, spatial indexes.
- `stats`: distributions, GLM and GLMM, hypothesis tests, effect sizes, multiple-comparison corrections, model comparison.
- `ml`: k-NN, decision trees, random forests, gradient boosting, GAM, Gaussian process, MLP (on `@tangent.to/nn`), polynomial regression; k-means, DBSCAN, HDBSCAN, hierarchical and consensus clustering; imputation, outlier detection, preprocessing, recipes and pipelines, cross-validation and tuning, metrics, SHAP explanations.
- `mva`: PCA, LDA, RDA, correspondence analysis (CA) and canonical correspondence analysis (CCA), principal coordinates (PCoA), non-metric MDS (NMDS), canonical correlation (CanCor), the Hellinger and other `decostand` transformations, compositional data.
- `plot`: Observable Plot specifications (ordination plots, ROC, confusion matrix, GLM diagnostics, dendrograms); render with `.show(Plot)`.

Worked examples: [`examples/user-guide/`](examples/user-guide/) (notebooks and scripts).
API reference: <https://tangent-to.github.io/ds/api>.

## Validation

`npm run test:run` runs the test suite. Some tests compare results with R
(`stats::glm`, `lme4`, `prcomp`, `MASS::lda`) and Python (scikit-learn,
SciPy); they are skipped when R or Python is not installed. Reference scripts
are in `tests_compare-to-R/` and `tests_compare-to-python/`.

## License

GPL-3.0. To cite, see [`CITATION.cff`](CITATION.cff).

<a href="https://doi.org/10.5281/zenodo.18614745"><img src="https://zenodo.org/badge/1086841692.svg" alt="DOI"></a>
