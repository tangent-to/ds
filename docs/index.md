---
layout: home
title: Home
nav_order: 1
description: "tangent/ds: statistics, machine learning and multivariate analysis in JavaScript, for the browser, Node and Deno."
permalink: /
---

# tangent/ds
{: .fs-9 }

Statistics, machine learning and multivariate analysis in JavaScript (ESM),
for the browser, Node and Deno.
{: .fs-6 .fw-300 }

[Get started](getting-started){: .btn .btn-primary .fs-5 .mb-4 .mb-md-0 .mr-2 }
[GitHub](https://github.com/tangent-to/ds){: .btn .fs-5 .mb-4 .mb-md-0 }

## Example

In the browser or an Observable cell, with no install:

```javascript
import * as ds from 'https://esm.sh/@tangent.to/ds';
import * as Plot from 'https://esm.sh/@observablehq/plot';

const pca = new ds.mva.PCA({ center: true, scale: true });
pca.fit({ data: myData, columns: ['var1', 'var2', 'var3'] });
ds.plot.ordiplot(pca.model).show(Plot);
```

## Modules

| Module | Contents |
|--------|----------|
| [`stats`](api/statistics) | Distributions, GLM and GLMM, hypothesis tests, effect sizes, multiple-comparison corrections, model comparison |
| [`ml`](api/machine-learning) | k-NN, trees, forests, gradient boosting, GAM, Gaussian process, MLP; clustering; imputation, outliers, preprocessing, pipelines, validation, tuning, metrics, SHAP |
| [`mva`](api/multivariate) | PCA, LDA, RDA, CA, CCA, PCoA, NMDS, canonical correlation, compositional data |
| [`plot`](api/visualization) | Observable Plot specifications: ordination plots, ROC, confusion matrix, diagnostics, dendrograms |
| [`core`](api/core) | Linear algebra, tables, math, optimization, formulas, persistence, spatial indexes |

See [Tutorials](tutorials) for worked examples.

## License

[GPL-3.0](https://github.com/tangent-to/ds/blob/main/LICENSE).
