#!/usr/bin/env Rscript
# R references for GLM log-likelihood, AIC and BIC: logLik(), AIC() and BIC()
# of glm() for each family, with and without prior weights; and for the
# inference of summary.glm(): its coefficient table (t values with the
# residual df where the dispersion is estimated, z values otherwise), the
# dispersion, confint.default() (Wald, normal quantiles) and, for gaussian
# identity fits, confint() of the same model fitted by lm().
#
# Writes tests/fixtures/glm-loglik-r.json, or the path given as the first
# argument. Fits use a tight convergence tolerance so the reference is the
# converged optimum rather than R's default stopping point.
suppressPackageStartupMessages({
  library(jsonlite)
  library(MASS)
})

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else {
  here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
  file.path(here, "..", "tests", "fixtures", "glm-loglik-r.json")
}

set.seed(20261128)
n <- 60
x <- runif(n)
z <- rnorm(n)
w <- sample(1:6, n, replace = TRUE)
d <- data.frame(
  x = x, z = z, w = w,
  gauss = 1 + 2 * x - 0.5 * z + rnorm(n),
  gauss_pos = exp(0.5 + 0.8 * x + 0.1 * rnorm(n)),
  binary = rbinom(n, 1, plogis(-0.3 + 1.5 * x)),
  prop = rbinom(n, w, plogis(-0.3 + 1.5 * x)) / w,
  count = rpois(n, exp(0.8 + 0.9 * x)),
  nbcount = rnbinom(n, size = 2, mu = exp(0.8 + 0.9 * x)),
  gamma = rgamma(n, shape = 3, rate = 3 / exp(0.5 + x)),
  invgauss = exp(0.2 + x) * (1 + 0.2 * rnorm(n))^2
)

control <- glm.control(epsilon = 1e-14, maxit = 200)
cases <- list(
  gaussian = list(formula = gauss ~ x + z, family = gaussian(), ds = c("gaussian", "identity")),
  gaussian_log = list(formula = gauss_pos ~ x, family = gaussian(link = "log"), ds = c("gaussian", "log")),
  binomial = list(formula = binary ~ x, family = binomial(), ds = c("binomial", "logit")),
  binomial_probit = list(formula = binary ~ x, family = binomial(link = "probit"), ds = c("binomial", "probit")),
  binomial_trials = list(formula = prop ~ x, family = binomial(), ds = c("binomial", "logit"), weights = TRUE),
  poisson = list(formula = count ~ x, family = poisson(), ds = c("poisson", "log")),
  gamma_log = list(formula = gamma ~ x, family = Gamma(link = "log"), ds = c("gamma", "log")),
  gamma_inverse = list(formula = gamma ~ x, family = Gamma(), ds = c("gamma", "inverse")),
  inverse_gaussian = list(formula = invgauss ~ x, family = inverse.gaussian(link = "log"), ds = c("inverse_gaussian", "log")),
  negative_binomial = list(formula = nbcount ~ x, family = negative.binomial(theta = 2), ds = c("negative_binomial", "log"), theta = 2)
)

result <- function(spec, weighted) {
  model <- if (weighted) {
    glm(spec$formula, data = d, family = spec$family, weights = w, control = control)
  } else {
    glm(spec$formula, data = d, family = spec$family, control = control)
  }
  ll <- logLik(model)
  s <- summary(model)
  co <- s$coefficients
  wald <- confint.default(model)
  inference <- list(
    statistic = colnames(co)[[3]], estimate = unname(co[, 1]), se = unname(co[, 2]),
    value = unname(co[, 3]), p = unname(co[, 4]),
    dispersion = s$dispersion, dfResidual = s$df.residual,
    confintDefault = list(lower = unname(wald[, 1]), upper = unname(wald[, 2]))
  )
  if (spec$ds[[1]] == "gaussian" && spec$ds[[2]] == "identity") {
    lmFit <- if (weighted) lm(spec$formula, data = d, weights = w) else lm(spec$formula, data = d)
    ci <- confint(lmFit)
    inference$confintLm <- list(lower = unname(ci[, 1]), upper = unname(ci[, 2]))
  }
  list(
    formula = deparse(spec$formula), family = spec$ds[[1]], link = spec$ds[[2]],
    theta = if (is.null(spec$theta)) NULL else spec$theta,
    weights = weighted,
    coefficients = unname(coef(model)), deviance = deviance(model),
    logLik = as.numeric(ll), df = attr(ll, "df"), nobs = nobs(model),
    aic = AIC(model), bic = BIC(model),
    summary = inference
  )
}

fits <- list()
for (name in names(cases)) {
  spec <- cases[[name]]
  if (!isTRUE(spec$weights)) fits[[name]] <- result(spec, FALSE)
  fits[[paste0(name, "_weighted")]] <- result(spec, TRUE)
}

# Null deviance and df.null as glm(): with an offset and an intercept, R
# refits the intercept-only model with the offset; without an intercept the
# null model is mu = linkinv(offset), on n df
off <- log(d$w)
null_cases <- list(
  gaussian_offset = list(formula = gauss ~ x + z, family = gaussian(), ds = c("gaussian", "identity"), offset = TRUE),
  binomial_offset = list(formula = binary ~ x, family = binomial(), ds = c("binomial", "logit"), offset = TRUE),
  binomial_trials_offset = list(formula = prop ~ x, family = binomial(), ds = c("binomial", "logit"), offset = TRUE,
                                weights = TRUE),
  poisson_offset = list(formula = count ~ x, family = poisson(), ds = c("poisson", "log"), offset = TRUE),
  gamma_log_offset = list(formula = gamma ~ x, family = Gamma(link = "log"), ds = c("gamma", "log"), offset = TRUE),
  gaussian_no_intercept = list(formula = gauss ~ 0 + x + z, family = gaussian(), ds = c("gaussian", "identity")),
  gaussian_no_intercept_weighted = list(formula = gauss ~ 0 + x + z, family = gaussian(), ds = c("gaussian", "identity"),
                                        weights = TRUE),
  binomial_no_intercept = list(formula = binary ~ 0 + x, family = binomial(), ds = c("binomial", "logit")),
  poisson_no_intercept = list(formula = count ~ 0 + x, family = poisson(), ds = c("poisson", "log")),
  poisson_no_intercept_offset = list(formula = count ~ 0 + x, family = poisson(), ds = c("poisson", "log"),
                                     offset = TRUE)
)
null_fits <- lapply(null_cases, function(spec) {
  args <- list(formula = spec$formula, data = d, family = spec$family, control = control)
  if (isTRUE(spec$weights)) args$weights <- d$w
  if (isTRUE(spec$offset)) args$offset <- off
  model <- do.call(glm, args)
  list(
    formula = deparse(spec$formula), family = spec$ds[[1]], link = spec$ds[[2]],
    weights = isTRUE(spec$weights), offset = isTRUE(spec$offset),
    coefficients = unname(coef(model)), deviance = deviance(model), dfResidual = df.residual(model),
    nullDeviance = model$null.deviance, dfNull = model$df.null
  )
})

# Intervals for the mean at new rows. Gaussian identity: predict.lm()
# (t on the residual df; "prediction" adds the residual variance, new rows at
# weight 1). Other fits: predict.glm(se.fit = TRUE) on the link scale with
# normal quantiles, mapped through the inverse link.
newdata <- data.frame(x = c(0, 0.25, 0.5, 1, 1.5), z = c(-1, 0, 0.5, 2, -2))
interval_lm <- function(weighted, level) {
  model <- if (weighted) lm(gauss ~ x + z, data = d, weights = w) else lm(gauss ~ x + z, data = d)
  ci <- predict(model, newdata, interval = "confidence", level = level)
  pi <- predict(model, newdata, interval = "prediction", level = level, weights = 1)
  list(formula = "gauss ~ x + z", family = "gaussian", link = "identity", weights = weighted, level = level,
       fit = unname(ci[, "fit"]), lower = unname(ci[, "lwr"]), upper = unname(ci[, "upr"]),
       predictionLower = unname(pi[, "lwr"]), predictionUpper = unname(pi[, "upr"]))
}
interval_glm <- function(name, level) {
  spec <- cases[[name]]
  model <- glm(spec$formula, data = d, family = spec$family, control = control)
  p <- predict(model, newdata, type = "link", se.fit = TRUE)
  q <- qnorm(1 - (1 - level) / 2)
  linkinv <- family(model)$linkinv
  list(formula = deparse(spec$formula), family = spec$ds[[1]], link = spec$ds[[2]], weights = FALSE,
       level = level, fitLink = unname(p$fit), seFit = unname(p$se.fit),
       fit = unname(linkinv(p$fit)), lower = unname(linkinv(p$fit - q * p$se.fit)),
       upper = unname(linkinv(p$fit + q * p$se.fit)))
}
intervals <- list(
  gaussian = interval_lm(FALSE, 0.95),
  gaussian_90 = interval_lm(FALSE, 0.9),
  gaussian_weighted = interval_lm(TRUE, 0.95),
  gaussian_log = interval_glm("gaussian_log", 0.95),
  binomial = interval_glm("binomial", 0.95),
  poisson = interval_glm("poisson", 0.95),
  gamma_log = interval_glm("gamma_log", 0.9)
)

# Influence of each row, as R's plot.lm(which = 5) reads it: hatvalues()
# (from the IRLS working weights), rstandard() of the Pearson and deviance
# residuals, and cooks.distance()
influence_fit <- function(name, weighted) {
  spec <- cases[[name]]
  model <- if (weighted) {
    glm(spec$formula, data = d, family = spec$family, weights = w, control = control)
  } else {
    glm(spec$formula, data = d, family = spec$family, control = control)
  }
  list(formula = deparse(spec$formula), family = spec$ds[[1]], link = spec$ds[[2]],
       theta = if (is.null(spec$theta)) NULL else spec$theta, weights = weighted,
       hat = unname(hatvalues(model)), rstandardPearson = unname(rstandard(model, type = "pearson")),
       rstandardDeviance = unname(rstandard(model)), cooks = unname(cooks.distance(model)))
}
influence <- list(
  gaussian = influence_fit("gaussian", FALSE),
  gaussian_weighted = influence_fit("gaussian", TRUE),
  binomial = influence_fit("binomial", FALSE),
  binomial_trials_weighted = influence_fit("binomial_trials", TRUE),
  poisson = influence_fit("poisson", FALSE),
  gamma_log_weighted = influence_fit("gamma_log", TRUE)
)

out <- list(
  generator = sprintf("tests_compare-to-R/glm_loglik.R, %s", R.version.string),
  data = as.list(d),
  fits = fits,
  nullModel = list(offset = off, fits = null_fits),
  intervals = list(newdata = as.list(newdata), fits = intervals),
  influence = influence
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, null = "null"), out_path)
