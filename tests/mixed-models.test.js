// Mixed models against lme4: lmer (REML and ML) and glmer (binomial and
// Poisson, Laplace). The fixture comes from tests_compare-to-R/mixed_models.R;
// each case has lme4 with its default controls ("default") and at the optimum
// of lme4's own objective ("tight"; see the script for why the two differ).
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { GLM } from '../src/stats/index.js';

const r = JSON.parse(readFileSync(new URL('./fixtures/mixed-models-lme4.json', import.meta.url), 'utf8'));
const rowsOf = (d) => {
  const keys = Object.keys(d);
  return d[keys[0]].map((_, i) => Object.fromEntries(keys.map((k) => [k, d[k][i]])));
};
const data = Object.fromEntries(Object.entries(r.data).map(([k, d]) => [k, rowsOf(d)]));
const list = (v) => (Array.isArray(v) ? v : [v]);
const fit = (spec) =>
  new GLM({ family: spec.family, REML: spec.family === 'gaussian' ? spec.REML : null })
    .fit({ formula: spec.formula, data: data[spec.data], ...(spec.weights ? { weights: spec.weights } : {}) });

// |a - b| <= tol * max(|b|, floor) elementwise
const near = (actual, expected, tol, floor, label) => {
  const a = list(actual);
  const e = list(expected);
  expect(a.length, label).toBe(e.length);
  a.forEach((v, i) => {
    const bound = tol * Math.max(Math.abs(e[i]), floor);
    expect(Math.abs(v - e[i]), `${label}[${i}]: ${v} vs ${e[i]}`).toBeLessThanOrEqual(bound);
  });
};

// Tolerances, relative. Gaussian: lme4's optimum agrees with ds to ~1e-7 in
// theta and ~1e-8 in beta. Binomial and Poisson: ds's Laplace deviance is
// exact; lme4's, with PIRLS converged, still takes log|L| from the weights one
// iteration before the mode, up to 6e-6 off on grouseticks (181 random
// effects), which moves the estimates by up to ~3e-6.
const TOL = {
  gaussian: { beta: 1e-6, se: 1e-6, theta: 1e-5, ll: 1e-8, ranef: 1e-5 },
  glmm: { beta: 1e-5, se: 1e-4, theta: 1e-5, ll: 1e-5, ranef: 1e-4 },
};

describe('mixed models match lme4 at its optimum', () => {
  for (const [name, spec] of Object.entries(r.fits)) {
    it(name, () => {
      const model = fit(spec);
      const m = model._model;
      const R = spec.tight;
      const tol = spec.family === 'gaussian' ? TOL.gaussian : TOL.glmm;
      const se = list(R.se);

      expect(m.converged).toBe(true);
      expect(model._getCoefLabels()).toEqual(list(R.fixefNames));
      expect(m.n).toBe(R.nobs);
      expect(m.df).toBe(R.df);
      if (spec.family === 'gaussian') expect(m.REML).toBe(spec.REML);
      list(R.fixef).forEach((b, i) =>
        expect(Math.abs(m.fixedEffects[i] - b), `beta ${i}`).toBeLessThanOrEqual(tol.beta * Math.max(Math.abs(b), se[i]))
      );
      near(m.standardErrors, R.se, tol.se, 0, 'se');
      near(m.theta, R.theta, tol.theta, 1, 'theta');
      near([m.sigma], [R.sigma], 1e-6, 0, 'sigma');
      const ll = R.logLikExact ?? R.logLik;
      expect(Math.abs(m.logLikelihood - ll), 'logLik').toBeLessThanOrEqual(spec.family === 'gaussian' ? tol.ll : 1e-7);
      expect(Math.abs(m.logLikelihood - R.logLik), 'logLik vs lme4').toBeLessThanOrEqual(tol.ll);
      expect(Math.abs(m.aic - R.aic), 'AIC').toBeLessThanOrEqual(2 * tol.ll);
      expect(Math.abs(m.bic - R.bic), 'BIC').toBeLessThanOrEqual(2 * tol.ll);
      if (spec.family === 'gaussian') {
        if (spec.REML) expect(Math.abs(m.REMLcriterion - R.REMLcrit)).toBeLessThanOrEqual(2 * tol.ll);
        else expect(Math.abs(m.deviance - R.deviance)).toBeLessThanOrEqual(2 * tol.ll);
      }

      // Variance components, term by term in lme4's order
      let k = 0;
      const scale = Math.max(R.sigma ** 2, ...R.varcorr.flatMap((vc) => vc.cov.map((row, i) => list(row)[i])));
      R.varcorr.forEach((vc, t) => {
        const names = list(vc.names);
        expect(m.groupInfo[t].group).toBe(vc.group);
        expect(m.groupInfo[t].names).toEqual(names);
        names.forEach((name, i) => {
          const c = m.varianceComponents[k++];
          expect(Math.abs(c.variance - list(vc.cov[i])[i]), `${vc.group} ${name} variance`)
            .toBeLessThanOrEqual(2 * tol.theta * scale);
        });
      });

      // Conditional modes, matched by level (lme4 merges the terms of one
      // grouping factor, as from (x || g))
      for (const re of R.ranef) {
        const ours = m.ranef.filter((t) => t.group === re.group);
        expect(ours.flatMap((t) => t.names)).toEqual(list(re.names));
        const bscale = Math.max(1e-8, ...re.values.flat().map(Math.abs));
        list(re.levels).forEach((level, l) => {
          const values = ours.flatMap((t) => t.values[t.levels.indexOf(String(level))]);
          list(re.values[l]).forEach((v, c) => {
            expect(Math.abs(values[c] - v), `${re.group} ${level} ${c}`).toBeLessThanOrEqual(tol.ranef * bscale);
          });
        });
      }

      near(m.fitted, R.fitted, spec.family === 'gaussian' ? 1e-7 : 1e-5, 1e-3, 'fitted');
      // predict() codes the data's factors with the fit's levels
      near(model.predict({ data: data[spec.data] }), R.fitted, spec.family === 'gaussian' ? 1e-7 : 1e-5, 1e-3, 'predict');
      expect(m.singular).toBe(R.messages.some((msg) => /singular/.test(msg)));
    });
  }
});

// lme4's summary(): lmer prints "t value" and no p-values, glmer "z value"
// and Pr(>|z|), Wald p-values (here at the converged standard errors)
const fixedEffectRows = (text) => {
  const lines = text.split('\n');
  const start = lines.findIndex((line) => line.includes('Estimate'));
  return { header: lines[start], rows: lines.slice(start + 1, lines.findIndex((l, i) => i > start && !l.trim())) };
};

describe('mixed-model summaries label their statistics as lme4', () => {
  for (const [name, spec] of Object.entries(r.fits)) {
    it(name, () => {
      const model = fit(spec);
      const R = spec.tight;
      const statistic = R.statistic.split(' ')[0];
      const { header, rows } = fixedEffectRows(model.summary());
      expect(header).toContain(R.statistic);
      expect(header).not.toContain(statistic === 't' ? 'z value' : 't value');
      expect(header).toContain('95% CI (z)');
      const html = model._repr_html_();
      expect(html).toContain(`${statistic} value`);
      if (R.p === null) {
        expect(header).not.toMatch(/Pr\(>/);
        expect(html).not.toContain('Pr(&gt;');
        return;
      }
      expect(header).toContain('Pr(>|z|)');
      expect(html).toContain('Pr(&gt;|z|)');
      // Relative to 2 z |dz|, z times the 1e-4 agreement of the standard errors
      const p = model.pvalues();
      list(R.p).forEach((ref, i) => {
        const z = Math.abs(R.fixef[i] / list(R.se)[i]);
        expect(Math.abs(p[i] - ref) / ref, `p ${i}`).toBeLessThanOrEqual(Math.max(1e-6, 2 * z * z * TOL.glmm.se));
        const printed = rows[i].trim().split(/\s+/).at(-3);
        expect(printed === '<2e-16' ? 0 : Number(printed), `printed p ${i}`)
          .toBeCloseTo(p[i] < 2e-16 ? 0 : Number(p[i].toPrecision(4)), 12);
      });
    });
  }
});

describe('mixed models against lme4 with its default controls', () => {
  // The default gaussian fits stop within ~4e-5 of the optimum (sleepstudy,
  // ML); the default glmer fits within ~1e-3, from PIRLS's tolerance of 1e-7.
  for (const [name, spec] of Object.entries(r.fits)) {
    it(name, () => {
      const m = fit(spec)._model;
      const R = spec.default;
      const tol = spec.family === 'gaussian' ? 1e-4 : 2e-3;
      list(R.fixef).forEach((b, i) =>
        expect(Math.abs(m.fixedEffects[i] - b)).toBeLessThanOrEqual(tol * Math.max(Math.abs(b), list(R.se)[i]))
      );
      near(m.theta, R.theta, tol, 1, 'theta');
      expect(Math.abs(m.logLikelihood - R.logLik)).toBeLessThanOrEqual(tol);
    });
  }
});

describe('mixed models: what ds refuses', () => {
  const rows = data.penguins;
  const glm = (params, formula, extra = {}) => () => new GLM(params).fit({ formula, data: rows, ...extra });

  it('refuses families lme4 does not fit with lmer or glmer', () => {
    expect(glm({ family: 'gamma' }, 'body_mass_g ~ flipper_length_mm + (1 | island)'))
      .toThrow(/gaussian, binomial and poisson/);
    expect(glm({ family: 'negative_binomial' }, 'body_mass_g ~ flipper_length_mm + (1 | island)'))
      .toThrow(/not supported/);
  });

  it('refuses a gaussian mixed model with a non-identity link', () => {
    expect(glm({ family: 'gaussian', link: 'log' }, 'body_mass_g ~ flipper_length_mm + (1 | island)'))
      .toThrow(/identity link/);
  });

  it('refuses REML for binomial and Poisson, and regularization', () => {
    expect(glm({ family: 'binomial', REML: true }, 'sex ~ body_mass_kg + (1 | species)')).toThrow(/REML/);
    expect(glm({ regularization: { alpha: 1 } }, 'body_mass_g ~ flipper_length_mm + (1 | island)'))
      .toThrow(/Regularization/);
  });

  it('refuses grouping factors with one level, or as many levels as rows', () => {
    const one = rows.map((row) => ({ ...row, g: 'a' }));
    expect(() => new GLM().fit({ formula: 'body_mass_g ~ flipper_length_mm + (1 | g)', data: one }))
      .toThrow(/more than one sampled level/);
    const each = rows.map((row, i) => ({ ...row, g: `r${i}` }));
    expect(() => new GLM().fit({ formula: 'body_mass_g ~ flipper_length_mm + (1 | g)', data: each }))
      .toThrow(/fewer levels than observations/);
  });

  it('refuses random-effect terms that are not numeric columns', () => {
    expect(glm({}, 'body_mass_g ~ flipper_length_mm + (species | island)')).toThrow(/finite numeric/);
    expect(glm({}, 'body_mass_g ~ flipper_length_mm + (log(bill_depth_mm) | island)')).toThrow(/not supported/);
  });
});

describe('mixed models: formula terms and prediction', () => {
  it('reads (x | g) with an implicit intercept, (0 + x | g), (x || g) and a/b', () => {
    const rows = data.sleepstudy;
    const terms = (formula) => new GLM().fit({ formula, data: rows })._model.ranef.map((t) => `${t.group}:${t.names}`);
    expect(terms('Reaction ~ Days + (Days | Subject)')).toEqual(['Subject:(Intercept),Days']);
    expect(terms('Reaction ~ Days + (1 | Subject) + (0 + Days | Subject)'))
      .toEqual(['Subject:(Intercept)', 'Subject:Days']);
    expect(terms('Reaction ~ Days + (Days || Subject)')).toEqual(['Subject:(Intercept)', 'Subject:Days']);
    const nested = data.penguins;
    expect(new GLM().fit({ formula: 'body_mass_g ~ flipper_length_mm + (1 | species/island)', data: nested })
      ._model.ranef.map((t) => t.group)).toEqual(['species:island', 'species']);
  });

  it('predicts with the conditional modes of known levels, and the population level otherwise', () => {
    const spec = r.fits.sleepstudy_slopes_reml;
    const model = fit(spec);
    const rows = data.sleepstudy;
    near(model.predict({ data: rows }), spec.tight.fitted, 1e-7, 1, 'predict');
    const m = model._model;
    const newRow = { Days: 3, Subject: 'unseen' };
    expect(model.predict({ data: [newRow] })[0]).toBeCloseTo(m.fixedEffects[0] + 3 * m.fixedEffects[1], 10);
    expect(() => model.predict({ data: [newRow] }, { allowNewGroups: false })).toThrow(/Unknown group/);
  });
});
