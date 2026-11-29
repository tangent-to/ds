#!/usr/bin/env Rscript
# R references for factor coding in formulas: model.matrix() design matrices
# for a battery of formulas on Palmer penguins (factor main effects, no
# intercept, factor x numeric, factor x factor, logical and factor() terms,
# missing values), and glm() and nnet::multinom() fits with factors.
#
# Character columns become factors with levels sorted in the C locale
# (LC_COLLATE=C, code-point order), the order ds uses; `colony` has mixed-case
# and accented labels to check it.
#
# Writes tests/fixtures/factor-coding-r.json, or the path given as the first
# argument. tests_compare-to-python/factor_coding.py reads its data.
suppressPackageStartupMessages({
  library(jsonlite)
  library(nnet)
  library(palmerpenguins)
})
invisible(Sys.setlocale("LC_COLLATE", "C"))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else {
  here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
  file.path(here, "..", "tests", "fixtures", "factor-coding-r.json")
}

d <- as.data.frame(penguins)
d$species <- as.character(d$species)
d$island <- as.character(d$island)
d$sex <- as.character(d$sex)
d$long_bill <- d$bill_length_mm > 45
d$colony <- c("beta", "Alpha", "alpha", "Beta", "éta")[(seq_len(nrow(d)) %% 5) + 1]
d <- d[, c("species", "island", "sex", "colony", "long_bill", "year", "body_mass_g",
           "flipper_length_mm", "bill_length_mm", "bill_depth_mm")]
rownames(d) <- NULL

formulas <- c(
  "body_mass_g ~ flipper_length_mm + species",
  "body_mass_g ~ 0 + species",
  "body_mass_g ~ species - 1 + flipper_length_mm",
  "body_mass_g ~ 0 + flipper_length_mm + species + island",
  "body_mass_g ~ species * flipper_length_mm",
  "body_mass_g ~ flipper_length_mm:species",
  "body_mass_g ~ species + species:flipper_length_mm",
  "body_mass_g ~ species * island",
  "body_mass_g ~ 0 + species * island",
  "body_mass_g ~ species:island",
  "body_mass_g ~ island + species:sex",
  "body_mass_g ~ sex + species",
  "body_mass_g ~ bill_length_mm * species * sex",
  "body_mass_g ~ long_bill + factor(year)",
  "body_mass_g ~ C(island) + log(bill_depth_mm):species",
  "body_mass_g ~ colony + flipper_length_mm",
  "body_mass_g ~ flipper_length_mm:sex + species:island:flipper_length_mm"
)

design <- function(f) {
  mf <- model.frame(as.formula(f), data = d, na.action = na.omit)
  X <- model.matrix(as.formula(f), mf)
  list(
    formula = f,
    columns = colnames(X),
    X = lapply(seq_len(nrow(X)), function(i) unname(X[i, ])),
    omitted = if (is.null(attr(mf, "na.action"))) integer(0) else unname(as.integer(attr(mf, "na.action"))) - 1L
  )
}

control <- glm.control(epsilon = 1e-14, maxit = 200)
glm_fit <- function(f, family, response_factor = FALSE) {
  dd <- d
  if (response_factor) dd$sex <- factor(dd$sex)
  model <- glm(as.formula(f), data = dd, family = family, control = control)
  ll <- logLik(model)
  newdata <- d[c(1, 2, 160, 300), ]
  list(
    formula = f, family = family$family,
    coefficients = unname(coef(model)), names = names(coef(model)),
    se = unname(sqrt(diag(vcov(model)))),
    logLik = as.numeric(ll), df = attr(ll, "df"), nobs = nobs(model),
    deviance = deviance(model), aic = AIC(model),
    omitted = unname(as.integer(model$na.action)) - 1L,
    newdata = lapply(newdata, function(col) col),
    predicted = unname(predict(model, newdata = newdata, type = "response"))
  )
}

multinom_fit <- function(f) {
  model <- multinom(as.formula(f), data = d, trace = FALSE, maxit = 1000, reltol = 1e-14, abstol = 1e-300)
  co <- coef(model)
  list(
    formula = f, classes = model$lev, names = colnames(co),
    coefficients = lapply(seq_len(nrow(co)), function(k) unname(co[k, ])),
    logLik = as.numeric(logLik(model)), nobs = nrow(fitted(model))
  )
}

out <- list(
  generator = sprintf("tests_compare-to-R/factor_coding.R, nnet %s, %s", packageVersion("nnet"), R.version.string),
  data = lapply(d, function(col) col),
  designs = lapply(formulas, design),
  glm = list(
    gaussian = glm_fit("body_mass_g ~ flipper_length_mm + species", gaussian()),
    gaussian_interaction = glm_fit("body_mass_g ~ species * flipper_length_mm + sex", gaussian()),
    gaussian_no_intercept = glm_fit("body_mass_g ~ 0 + island + species", gaussian()),
    binomial = glm_fit("sex ~ bill_length_mm + bill_depth_mm + species", binomial(), response_factor = TRUE),
    poisson = glm_fit("flipper_length_mm ~ species + island", poisson())
  ),
  multinom = list(
    island = multinom_fit("island ~ bill_length_mm + sex")
  )
)
# 17 significant digits: the doubles round-trip exactly
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, na = "null"), out_path)
