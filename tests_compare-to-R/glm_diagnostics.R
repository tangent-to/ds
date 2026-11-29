#!/usr/bin/env Rscript
# R references for ds's GLM diagnostic plots: the data of plot.lm's panels 1
# to 3 for glm() fits. Panel 1: residuals(fit) (deviance) against predict(fit)
# (the linear predictor); panel 2: qqnorm of rstandard(fit), the theoretical
# quantiles qnorm(ppoints(n)) in the residuals' rank order; panel 3:
# sqrt(abs(rstandard(fit))) against predict(fit).
#
# Writes tests/fixtures/glm-diagnostics-r.json, or the path given as the first argument.
suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else {
  here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
  file.path(here, "..", "tests", "fixtures", "glm-diagnostics-r.json")
}

# Fits run until the deviance stops changing in double precision.
ctl <- glm.control(epsilon = 1e-30, maxit = 100)

set.seed(20261129)
cases <- list()
suppressWarnings(for (n in c(8, 40)) {
  x <- runif(n)
  z <- rnorm(n)
  d <- data.frame(x = x, z = z,
    gauss = 1 + 2 * x - 0.5 * z + rnorm(n),
    count = rpois(n, exp(0.3 + x)),
    pos = rgamma(n, shape = 3, rate = 3 / exp(0.5 + x)))
  fits <- list(
    gaussian = glm(gauss ~ x + z, family = gaussian(), data = d, control = ctl),
    poisson = glm(count ~ x + z, family = poisson(), data = d, control = ctl),
    gamma = glm(pos ~ x + z, family = Gamma(link = "log"), data = d, control = ctl)
  )
  for (fam in names(fits)) {
    fit <- fits[[fam]]
    rs <- rstandard(fit)
    cases[[length(cases) + 1]] <- list(
      family = fam, n = n,
      y = d[[c(gaussian = "gauss", poisson = "count", gamma = "pos")[[fam]]]],
      x = d$x, z = d$z,
      predicted = unname(predict(fit)),
      residuals = unname(residuals(fit)),
      rstandard = unname(rs),
      theoretical = unname(qqnorm(rs, plot.it = FALSE)$x)
    )
  }
})
writeLines(toJSON(list(R = R.version.string, cases = cases), digits = NA, auto_unbox = TRUE), out_path)
