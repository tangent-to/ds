#!/usr/bin/env Rscript
# R references for GLM fits whose response is labels (text or logical): R's
# glm(binomial) codes a text response as a factor (levels sorted, the first is
# failure) and a logical one FALSE 0, TRUE 1. On the Palmer penguins rows of
# two species, Gentoo and Chinstrap, complete on the bill measurements; the
# rows list Gentoo first, so first-appearance coding would flip the response.
#
# Writes tests/fixtures/glm-labels-r.json, or the path given as the first
# argument. The multinomial and one-vs-rest references for label responses are
# tests/fixtures/multinomial-missing-r.json and glm-ovr-r.json.
suppressPackageStartupMessages({
  library(jsonlite)
  library(palmerpenguins)
})

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else {
  here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
  file.path(here, "..", "tests", "fixtures", "glm-labels-r.json")
}

invisible(Sys.setlocale("LC_COLLATE", "C"))
d <- as.data.frame(penguins[, c("species", "bill_length_mm", "bill_depth_mm")])
d$species <- as.character(d$species)
d <- d[d$species %in% c("Gentoo", "Chinstrap") & complete.cases(d), ]
rownames(d) <- NULL
d$gentoo <- d$species == "Gentoo"

`%||%` <- function(a, b) if (is.null(a)) b else a
control <- glm.control(epsilon = 1e-14, maxit = 200)
fit <- function(formula) {
  model <- glm(formula, data = d, family = binomial(), control = control)
  list(
    formula = deparse(formula),
    levels = levels(model$model[[1]]) %||% c("FALSE", "TRUE"),
    coefficients = unname(coef(model)),
    fitted = unname(fitted(model)),
    deviance = deviance(model)
  )
}

out <- list(
  generator = sprintf("tests_compare-to-R/glm_labels.R, palmerpenguins %s, %s",
                      packageVersion("palmerpenguins"), R.version.string),
  data = lapply(d, function(col) col),
  fits = list(
    text = fit(factor(species) ~ bill_length_mm + bill_depth_mm),
    logical = fit(gentoo ~ bill_length_mm + bill_depth_mm)
  )
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE), out_path)
