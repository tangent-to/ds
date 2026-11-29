#!/usr/bin/env Rscript
# lme4 references for ds's mixed models: lmer() (REML and ML) and glmer()
# (binomial and Poisson, Laplace approximation, nAGQ = 1).
#
# Each case is fitted twice: with lme4's default controls (what a user gets),
# and "tight", at the optimum of lme4's own objective:
# - lmer: nloptwrap's tolerances at their limits.
# - glmer: PIRLS converged (tolPwrss = 1e-13; by default lme4 stops PIRLS at
#   a relative change of 1e-7 and takes log|L| from the weights one iteration
#   before the mode, which moves its estimates by up to ~1e-3), bobyqa at
#   rhoend = 1e-12 and restarted from its own result, and the standard errors
#   from numDeriv's Richardson Hessian of the deviance function in
#   (theta, beta) (lme4's own uses steps of 1e-4 and loses up to ~1e-3);
#   logLikExact is the Laplace log-likelihood at those estimates with log|L|
#   from the weights at the conditional mode.
# Factors are character columns, as ds reads them; levels sort in the C
# locale (code-point order), as in ds, and a character response is made a
# factor for glmer.
#
# Writes tests/fixtures/mixed-models-lme4.json, or the path given as the
# first argument.
suppressPackageStartupMessages({
  library(jsonlite)
  library(lme4)
  library(palmerpenguins)
  library(numDeriv)
})
invisible(Sys.setlocale("LC_COLLATE", "C"))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else {
  here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
  file.path(here, "..", "tests", "fixtures", "mixed-models-lme4.json")
}

# Data ----------------------------------------------------------------------
penguins_df <- as.data.frame(penguins)
penguins_df <- penguins_df[complete.cases(penguins_df[, c("body_mass_g", "flipper_length_mm",
                                                          "bill_length_mm", "bill_depth_mm", "sex")]), ]
penguins_df$species <- as.character(penguins_df$species)
penguins_df$island <- as.character(penguins_df$island)
penguins_df$sex <- as.character(penguins_df$sex)
penguins_df$body_mass_kg <- penguins_df$body_mass_g / 1000
penguins_df$w <- 1 + (seq_len(nrow(penguins_df)) %% 3)
penguins_df <- penguins_df[, c("species", "island", "body_mass_g", "body_mass_kg", "flipper_length_mm",
                               "bill_length_mm", "bill_depth_mm", "sex", "w")]
rownames(penguins_df) <- NULL

sleep_df <- as.data.frame(sleepstudy)
sleep_df$Subject <- as.character(sleep_df$Subject)

cbpp_df <- as.data.frame(cbpp)
cbpp_df$herd <- as.character(cbpp_df$herd)
cbpp_df$prop <- cbpp_df$incidence / cbpp_df$size
cbpp_df$period <- as.character(cbpp_df$period)

grouse_df <- as.data.frame(grouseticks)
grouse_df$LOCATION <- as.character(grouse_df$LOCATION)
grouse_df$BROOD <- as.character(grouse_df$BROOD)
grouse_df$HEIGHT_s <- as.numeric(scale(grouse_df$HEIGHT))
grouse_df$YEAR <- as.character(grouse_df$YEAR)
grouse_df <- grouse_df[, c("TICKS", "BROOD", "LOCATION", "HEIGHT_s", "YEAR")]

# A Poisson model with correlated random intercepts and slopes, simulated
set.seed(20261128)
ng <- 12
sim_df <- data.frame(g = rep(sprintf("g%02d", seq_len(ng)), each = 15), x = round(runif(ng * 15, -1, 1), 3))
b0 <- rnorm(ng, 0, 0.5)
b1 <- 0.6 * b0 + rnorm(ng, 0, 0.3)
gi <- as.integer(factor(sim_df$g))
sim_df$count <- rpois(nrow(sim_df), exp(0.8 + 0.5 * sim_df$x + b0[gi] + b1[gi] * sim_df$x))
sim_df$binary <- rbinom(nrow(sim_df), 1, plogis(-0.2 + 1.0 * sim_df$x + 2 * b0[gi] + 2 * b1[gi] * sim_df$x))

data_sets <- list(penguins = penguins_df, sleepstudy = sleep_df, cbpp = cbpp_df,
                  grouseticks = grouse_df, simulated = sim_df)

# Cases ---------------------------------------------------------------------
# ds formula, R formula (when it differs), data, family, REML, weights
cases <- list(
  penguins_island_reml = list(data = "penguins", formula = "body_mass_g ~ flipper_length_mm + (1 | island)"),
  penguins_island_ml = list(data = "penguins", formula = "body_mass_g ~ flipper_length_mm + (1 | island)", REML = FALSE),
  penguins_species_reml = list(data = "penguins", formula = "body_mass_g ~ flipper_length_mm + (1 | species)"),
  penguins_crossed_reml = list(data = "penguins", formula = "bill_length_mm ~ bill_depth_mm + (1 | species) + (1 | island)"),
  penguins_weighted_reml = list(data = "penguins", formula = "body_mass_g ~ flipper_length_mm + (1 | species)", weights = "w"),
  penguins_sex_reml = list(data = "penguins", formula = "body_mass_g ~ flipper_length_mm + sex + (1 | island)"),
  penguins_sex_interaction_ml = list(data = "penguins", formula = "body_mass_g ~ flipper_length_mm * sex + (1 | species)",
                                     REML = FALSE),
  sleepstudy_slopes_reml = list(data = "sleepstudy", formula = "Reaction ~ Days + (Days | Subject)"),
  sleepstudy_slopes_ml = list(data = "sleepstudy", formula = "Reaction ~ Days + (Days | Subject)", REML = FALSE),
  sleepstudy_uncorrelated_reml = list(data = "sleepstudy", formula = "Reaction ~ Days + (Days || Subject)"),
  sleepstudy_intercept_ml = list(data = "sleepstudy", formula = "Reaction ~ Days + (1 | Subject)", REML = FALSE),
  cbpp_binomial = list(data = "cbpp", family = "binomial", weights = "size",
                       formula = "prop ~ period + (1 | herd)"),
  penguins_binomial = list(data = "penguins", family = "binomial",
                           formula = "sex ~ body_mass_kg + (1 | species)"),
  simulated_binomial_slopes = list(data = "simulated", family = "binomial", formula = "binary ~ x + (x | g)"),
  grouseticks_poisson = list(data = "grouseticks", family = "poisson",
                             formula = "TICKS ~ YEAR + HEIGHT_s + (1 | BROOD) + (1 | LOCATION)"),
  simulated_poisson_slopes = list(data = "simulated", family = "poisson", formula = "count ~ x + (x | g)")
)

tight_lmer <- lmerControl(optimizer = "nloptwrap",
                          optCtrl = list(xtol_abs = 1e-14, ftol_abs = 1e-15, xtol_rel = 0, ftol_rel = 0, maxeval = 1e5))
tight_glmer <- glmerControl(optimizer = "bobyqa", tolPwrss = 1e-13, optCtrl = list(rhoend = 1e-12, maxfun = 1e5))

summarise <- function(model) {
  vc <- VarCorr(model)
  re <- ranef(model, condVar = FALSE)
  family <- family(model)$family
  list(
    fixef = unname(fixef(model)),
    fixefNames = names(fixef(model)),
    se = unname(sqrt(diag(as.matrix(vcov(model))))),
    vcov = unname(lapply(seq_len(nrow(vcov(model))), function(i) as.numeric(as.matrix(vcov(model))[i, ]))),
    theta = unname(getME(model, "theta")),
    sigma = sigma(model),
    varcorr = lapply(names(vc), function(g) {
      m <- as.matrix(vc[[g]])
      list(group = sub("\\.[0-9]+$", "", g), names = colnames(m),
           cov = lapply(seq_len(nrow(m)), function(i) as.numeric(m[i, ])))
    }),
    ranef = lapply(names(re), function(g) {
      frame <- re[[g]]
      list(group = g, names = colnames(frame), levels = rownames(frame),
           values = lapply(seq_len(nrow(frame)), function(i) as.numeric(frame[i, ])))
    }),
    logLik = as.numeric(logLik(model)),
    df = attr(logLik(model), "df"),
    aic = AIC(model), bic = BIC(model),
    REML = isREML(model),
    REMLcrit = if (isREML(model)) REMLcrit(model) else NULL,
    deviance = if (isREML(model)) NULL else deviance(model),
    nobs = nobs(model), ngrps = as.list(ngrps(model)),
    fitted = unname(fitted(model)),
    messages = c(model@optinfo$conv$lme4$messages, model@optinfo$warnings),
    # summary()'s coefficient table: "t value" without p-values for lmer,
    # "z value" with Pr(>|z|) for glmer
    statistic = colnames(coef(summary(model)))[[3]],
    p = if (ncol(coef(summary(model))) == 4) unname(coef(summary(model))[, 4]) else NULL
  )
}

fit_case <- function(spec, control) {
  d <- data_sets[[spec$data]]
  f <- as.formula(spec$formula)
  family <- if (is.null(spec$family)) "gaussian" else spec$family
  w <- if (is.null(spec$weights)) NULL else d[[spec$weights]]
  d$.w <- if (is.null(w)) rep(1, nrow(d)) else w
  response <- all.vars(f)[1]
  if (is.character(d[[response]])) d[[response]] <- factor(d[[response]])
  model <- if (family == "gaussian") {
    REML <- if (is.null(spec$REML)) TRUE else spec$REML
    if (is.null(control)) lmer(f, data = d, REML = REML, weights = .w)
    else lmer(f, data = d, REML = REML, weights = .w, control = control$lmer)
  } else {
    fam <- get(family)()
    if (is.null(control)) glmer(f, data = d, family = fam, weights = .w)
    else {
      first <- glmer(f, data = d, family = fam, weights = .w, control = control$glmer)
      glmer(f, data = d, family = fam, weights = .w, control = control$glmer,
            start = list(theta = getME(first, "theta"), fixef = fixef(first)))
    }
  }
  out <- summarise(model)
  if (family != "gaussian" && !is.null(control)) {
    devfun <- glmer(f, data = d, family = get(family)(), weights = .w, control = control$glmer,
                    devFunOnly = TRUE)
    par <- c(getME(model, "theta"), fixef(model))
    devfun(par)
    # The exact Laplace log-likelihood at these estimates: log|L|^2 with the
    # weights at the conditional mode (lme4 keeps the factor from the
    # iteration before)
    env <- environment(devfun)
    Lt <- as.matrix(env$pp$Lambdat)
    Zt <- as.matrix(env$pp$Zt)
    A <- Lt %*% Zt %*% diag(as.numeric(env$resp$sqrtXwt^2)) %*% t(Zt) %*% t(Lt) + diag(nrow(Zt))
    out$logLikExact <- -0.5 * (env$resp$aic() + env$pp$sqrL(1) + as.numeric(determinant(A)$modulus))
    H <- numDeriv::hessian(devfun, par, method.args = list(d = 0.01, eps = 1e-4, r = 4))
    beta <- -seq_along(getME(model, "theta"))
    V <- 2 * solve(H)[beta, beta]
    out$se <- sqrt(diag(V))
    out$vcov <- lapply(seq_len(nrow(V)), function(i) as.numeric(V[i, ]))
    out$seLme4 <- unname(sqrt(diag(as.matrix(vcov(model)))))
    # summary()'s Wald p-values at these standard errors (lme4's own use seLme4)
    out$pLme4 <- out$p
    out$p <- unname(2 * pnorm(-abs(fixef(model) / out$se)))
  }
  out
}

fits <- list()
for (name in names(cases)) {
  spec <- cases[[name]]
  fits[[name]] <- list(
    data = spec$data, formula = spec$formula,
    family = if (is.null(spec$family)) "gaussian" else spec$family,
    REML = if (is.null(spec$family)) (if (is.null(spec$REML)) TRUE else spec$REML) else NULL,
    weights = spec$weights,
    default = suppressWarnings(suppressMessages(fit_case(spec, NULL))),
    tight = suppressWarnings(suppressMessages(fit_case(spec, list(lmer = tight_lmer, glmer = tight_glmer))))
  )
}

out <- list(
  generator = sprintf("tests_compare-to-R/mixed_models.R, lme4 %s, %s", packageVersion("lme4"), R.version.string),
  data = lapply(data_sets, function(d) as.list(d)),
  fits = fits
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, null = "null", na = "null"), out_path)
