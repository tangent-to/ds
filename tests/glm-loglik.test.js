// GLM log-likelihood, AIC and BIC against R's logLik(), AIC() and BIC() of
// glm(), for each family with and without prior weights, and the coefficient
// inference against R's summary.glm() and statsmodels. The fixtures come from
// tests_compare-to-R/glm_loglik.R and tests_compare-to-python/glm_summary.py.
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { GLM } from '../src/stats/index.js';

const r = JSON.parse(readFileSync(new URL('./fixtures/glm-loglik-r.json', import.meta.url), 'utf8'));
const sm = JSON.parse(readFileSync(new URL('./fixtures/glm-summary-statsmodels.json', import.meta.url), 'utf8'));
const rows = r.data.x.map((_, i) => Object.fromEntries(Object.keys(r.data).map((k) => [k, r.data[k][i]])));
const rel = (actual, expected) => Math.abs(actual - expected) / (1 + Math.abs(expected));
const fit = (ref) =>
  new GLM({
    family: ref.family,
    link: ref.link,
    ...(ref.theta ? { theta: ref.theta } : {}),
    tol: 1e-12,
    warnOnNoConvergence: false,
  }).fit({ formula: ref.formula, data: rows, ...(ref.weights ? { weights: 'w' } : {}) });

describe('GLM log-likelihood, AIC and BIC match R', () => {
  for (const [name, ref] of Object.entries(r.fits)) {
    it(name, () => {
      const m = fit(ref)._model;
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

  it('exposes logLik, aic and bic on the estimator, as R\'s logLik(), AIC() and BIC()', () => {
    expect(new GLM().logLik).toBeNull();
    for (const [name, ref] of Object.entries(r.fits)) {
      const glm = fit(ref);
      expect(rel(glm.logLik, ref.logLik), `${name} logLik`).toBeLessThan(1e-10);
      expect(rel(glm.aic, ref.aic), `${name} AIC`).toBeLessThan(1e-10);
      expect(rel(glm.bic, ref.bic), `${name} BIC`).toBeLessThan(1e-10);
    }
  });

  it('leaves zero-weight rows out, as R does when they are dropped', () => {
    const weights = rows.map((row, i) => (i < 3 ? 0 : row.w));
    const zero = new GLM().fit({ formula: 'gauss ~ x + z', data: rows, weights })._model;
    const dropped = new GLM().fit({ formula: 'gauss ~ x + z', data: rows.slice(3), weights: weights.slice(3) })._model;
    expect(rel(zero.logLikelihood, dropped.logLikelihood)).toBeLessThan(1e-12);
    expect(rel(zero.bic, dropped.bic)).toBeLessThan(1e-12);
  });

  it('leaves zero-weight rows out of the residual df and dispersion, as R\'s summary.glm', () => {
    const weights = rows.map((row, i) => (i < 3 ? 0 : row.w));
    const zero = new GLM().fit({ formula: 'gauss ~ x + z', data: rows, weights });
    const dropped = new GLM().fit({ formula: 'gauss ~ x + z', data: rows.slice(3), weights: weights.slice(3) });
    expect(zero._model.dfResidual).toBe(dropped._model.dfResidual);
    expect(rel(zero._model.dispersion, dropped._model.dispersion)).toBeLessThan(1e-12);
    zero.pvalues().forEach((p, i) => expect(rel(p, dropped.pvalues()[i])).toBeLessThan(1e-10));
  });
});

// summary.glm uses t values with the residual df where the dispersion is
// estimated (gaussian, Gamma, inverse Gaussian, negative binomial at a fixed
// theta) and z values where it is 1 (binomial, poisson)
const coefficientRows = (text) => {
  const lines = text.split('\n');
  const start = lines.findIndex((line) => line.includes('Estimate'));
  return { header: lines[start], rows: lines.slice(start + 1, lines.findIndex((l, i) => i > start && !l.trim())) };
};

describe('GLM coefficient inference matches R\'s summary.glm', () => {
  for (const [name, ref] of Object.entries(r.fits)) {
    it(name, () => {
      const glm = fit(ref);
      const s = ref.summary;
      const t = s.statistic === 't value';
      // Standard errors, statistics and p-values to 1e-6: they inherit the
      // coefficients' agreement (1e-7) for the non-canonical links
      glm._model.standardErrors.forEach((se, i) => expect(rel(se, s.se[i]), `se ${i}`).toBeLessThan(1e-6));
      expect(rel(glm._model.dispersion, s.dispersion), 'dispersion').toBeLessThan(1e-8);
      glm.pvalues().forEach((p, i) => expect(Math.abs(p - s.p[i]) / s.p[i], `p ${i}`).toBeLessThan(1e-5));
      // confint() is R's confint.default(): Wald, normal quantiles
      glm.confint().forEach(({ lower, upper }, i) => {
        expect(rel(lower, s.confintDefault.lower[i]), `lower ${i}`).toBeLessThan(1e-6);
        expect(rel(upper, s.confintDefault.upper[i]), `upper ${i}`).toBeLessThan(1e-6);
      });

      const { header, rows } = coefficientRows(glm.summary());
      expect(header).toContain(t ? 't value' : 'z value');
      expect(header).toContain(t ? 'Pr(>|t|)' : 'Pr(>|z|)');
      expect(header).not.toContain(t ? 'z value' : 't value');
      rows.forEach((row, i) => {
        const [value, p] = row.trim().split(/\s+/).slice(-4, -2);
        expect(Math.abs(Number(value) - s.value[i]), `${s.statistic} ${i}`).toBeLessThan(6e-4);
        if (s.p[i] < 2e-16) expect(p, `p ${i}`).toBe('<2e-16');
        else expect(Number(p), `p ${i}`).toBeCloseTo(Number(s.p[i].toPrecision(4)), 12);
      });
      // The summary's intervals use the same distribution as its tests: for a
      // gaussian identity GLM, those of lm()'s confint()
      if (s.confintLm) {
        rows.forEach((row, i) => {
          const [lower, upper] = row.match(/\[(.*), (.*)\]/).slice(1).map(Number);
          expect(Math.abs(lower - s.confintLm.lower[i]), `summary lower ${i}`).toBeLessThan(6e-4);
          expect(Math.abs(upper - s.confintLm.upper[i]), `summary upper ${i}`).toBeLessThan(6e-4);
        });
      }
    });
  }

  it('agrees with statsmodels (Pearson scale, use_t where R estimates the dispersion)', () => {
    for (const [name, ref] of Object.entries(sm.fits)) {
      const glm = fit(r.fits[name]);
      glm.pvalues().forEach((p, i) => expect(Math.abs(p - ref.p[i]) / ref.p[i], `${name} p ${i}`).toBeLessThan(1e-5));
      expect(rel(glm._model.dispersion, ref.dispersion), `${name} dispersion`).toBeLessThan(1e-8);
    }
  });

  it('uses z with a fixed or given dispersion, as summary.glm(dispersion = )', () => {
    const ref = r.fits.gaussian;
    const glm = new GLM({ dispersion: 2 }).fit({ formula: ref.formula, data: rows });
    expect(coefficientRows(glm.summary()).header).toContain('z value');
  });
});

describe.skipIf(process.env.TANGENT_REGRESSION_REFERENCES !== '1')('GLM log-likelihood against SciPy', () => {
  it('sums of SciPy log-densities at ds\'s fitted means agree to 1e-12', () => {
    const cases = Object.fromEntries(Object.entries(r.fits).map(([name, ref]) => {
      const m = fit(ref)._model;
      const response = ref.formula.split('~')[0].trim();
      return [name, {
        family: ref.family,
        theta: ref.theta,
        y: rows.map((row) => row[response]),
        w: rows.map((row) => (ref.weights ? row.w : 1)),
        mu: m.fitted,
        deviance: m.deviance,
      }];
    }));
    const py = JSON.parse(execFileSync('python3', [
      fileURLToPath(new URL('../tests_compare-to-python/glm_loglik.py', import.meta.url)),
    ], { input: JSON.stringify(cases), encoding: 'utf8', timeout: 60_000 }));
    for (const [name, ref] of Object.entries(r.fits)) {
      expect(rel(fit(ref)._model.logLikelihood, py[name]), name).toBeLessThan(1e-12);
    }
  });
});
