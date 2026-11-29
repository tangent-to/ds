#!/usr/bin/env Rscript
# R references for multinomial logistic regression on data with missing
# values: nnet::multinom() with na.action = na.omit on Palmer penguins.
#
# Writes tests/fixtures/multinomial-missing-r.json, or the path given as the
# first argument. The data written are the rows and columns used, with null
# for missing values; tests_compare-to-python/multinomial_missing.py reads them.
suppressPackageStartupMessages({
  library(jsonlite)
  library(nnet)
  library(palmerpenguins)
})

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else {
  here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
  file.path(here, "..", "tests", "fixtures", "multinomial-missing-r.json")
}

d <- as.data.frame(penguins[, c("island", "species", "bill_length_mm", "bill_depth_mm", "body_mass_g")])
d$island <- as.character(d$island)
d$species <- as.character(d$species)
# penguins already lacks the measurements on rows 4 and 272; also remove a
# response and a predictor elsewhere, so both kinds of missing value occur
d$island[c(10, 50, 200)] <- NA
d$bill_depth_mm[100] <- NA

fit <- function(formula) {
  model <- multinom(formula, data = d, trace = FALSE, maxit = 1000, reltol = 1e-14, abstol = 1e-300)
  co <- coef(model)
  list(
    formula = deparse(formula),
    classes = model$lev,
    coefficients = lapply(seq_len(nrow(co)), function(k) unname(co[k, ])),
    logLik = as.numeric(logLik(model)),
    nobs = nrow(fitted(model)),
    omitted = unname(as.integer(model$na.action)) - 1L,
    fitted = lapply(seq_len(nrow(fitted(model))), function(i) unname(fitted(model)[i, ]))
  )
}

out <- list(
  generator = sprintf("tests_compare-to-R/multinomial_missing.R, nnet %s, %s",
                      packageVersion("nnet"), R.version.string),
  data = lapply(d, function(col) col),
  fits = list(
    island = fit(island ~ bill_length_mm + body_mass_g),
    island_depth = fit(island ~ bill_length_mm + bill_depth_mm)
  )
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, na = "null"), out_path)
