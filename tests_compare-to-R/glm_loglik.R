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

out <- list(
  generator = sprintf("tests_compare-to-R/glm_loglik.R, %s", R.version.string),
  data = as.list(d),
  fits = fits
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, null = "null"), out_path)
