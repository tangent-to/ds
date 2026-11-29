// GLM log-likelihood, AIC and BIC against R's logLik(), AIC() and BIC() of
// glm(), for each family with and without prior weights. The fixture comes
// from tests_compare-to-R/glm_loglik.R.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { GLM } from '../src/stats/index.js';

const r = JSON.parse(readFileSync(new URL('./fixtures/glm-loglik-r.json', import.meta.url), 'utf8'));
const rows = r.data.x.map((_, i) => Object.fromEntries(Object.keys(r.data).map((k) => [k, r.data[k][i]])));
const rel = (actual, expected) => Math.abs(actual - expected) / (1 + Math.abs(expected));

describe('GLM log-likelihood, AIC and BIC match R', () => {
  for (const [name, ref] of Object.entries(r.fits)) {
    it(name, () => {
      const model = new GLM({
        family: ref.family,
        link: ref.link,
        ...(ref.theta ? { theta: ref.theta } : {}),
        tol: 1e-12,
        warnOnNoConvergence: false,
      }).fit({ formula: ref.formula, data: rows, ...(ref.weights ? { weights: 'w' } : {}) });
      const m = model._model;
      // Coefficients to 1e-7: the non-canonical links converge linearly, so the
      // last digits depend on where each fitter stops. The log-likelihood is
      // stationary at the optimum and agrees much more closely.
      m.coefficients.forEach((c, i) => expect(rel(c, ref.coefficients[i]), `coef ${i}`).toBeLessThan(1e-7));
      expect(rel(m.deviance, ref.deviance), 'deviance').toBeLessThan(1e-10);
      expect(rel(m.logLikelihood, ref.logLik), 'logLik').toBeLessThan(1e-10);
      expect(m.df, 'df').toBe(ref.df);
      expect(rel(m.aic, ref.aic), 'AIC').toBeLessThan(1e-10);
      expect(rel(m.bic, ref.bic), 'BIC').toBeLessThan(1e-10);
    });
  }

  it('leaves zero-weight rows out, as R does when they are dropped', () => {
    const weights = rows.map((row, i) => (i < 3 ? 0 : row.w));
    const zero = new GLM().fit({ formula: 'gauss ~ x + z', data: rows, weights })._model;
    const dropped = new GLM().fit({ formula: 'gauss ~ x + z', data: rows.slice(3), weights: weights.slice(3) })._model;
    expect(rel(zero.logLikelihood, dropped.logLikelihood)).toBeLessThan(1e-12);
    expect(rel(zero.bic, dropped.bic)).toBeLessThan(1e-12);
  });
});
