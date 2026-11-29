#!/usr/bin/env Rscript
# R references for one-vs-rest logistic regression: glm(binomial) on the
# indicator of each class, on the penguins rows of
# tests/fixtures/multinomial-missing-r.json (written by multinomial_missing.R),
# rows missing the response or a predictor omitted (na.omit).
#
# Writes tests/fixtures/glm-ovr-r.json, or the path given as the first
# argument.
suppressPackageStartupMessages(library(jsonlite))

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else file.path(here, "..", "tests", "fixtures", "glm-ovr-r.json")
d <- as.data.frame(fromJSON(file.path(here, "..", "tests", "fixtures", "multinomial-missing-r.json"))$data)

control <- glm.control(epsilon = 1e-14, maxit = 200)
ovr <- function(formula) {
  response <- all.vars(formula)[[1]]
  rows <- na.omit(d[, all.vars(formula)])
  classes <- sort(unique(rows[[response]]))
  models <- lapply(classes, function(cls) {
    rows$indicator <- as.integer(rows[[response]] == cls)
    model <- glm(update(formula, indicator ~ .), data = rows, family = binomial(), control = control)
    co <- summary(model)$coefficients
    list(
      coefficients = unname(co[, 1]), se = unname(co[, 2]), z = unname(co[, 3]), p = unname(co[, 4]),
      logLik = as.numeric(logLik(model)), aic = AIC(model), bic = BIC(model),
      fitted = unname(fitted(model))
    )
  })
  names(models) <- classes
  list(formula = deparse(formula), classes = classes, nobs = nrow(rows),
       rows = as.integer(rownames(rows)) - 1L, names = colnames(model.matrix(formula, rows)),
       models = models)
}

out <- list(
  generator = sprintf("tests_compare-to-R/glm_ovr.R, %s", R.version.string),
  fits = list(island = ovr(island ~ bill_length_mm + body_mass_g))
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE), out_path)
