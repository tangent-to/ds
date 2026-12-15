# Reference values for tests/nmds.test.js: vegan's metaMDS on two community
# tables, with Bray-Curtis dissimilarities and two dimensions.
#
#   Rscript tests_compare-to-R/nmds_reference.R   (from the ds folder)
#
# Writes tests/fixtures/nmds-vegan.json.
suppressMessages(library(vegan))
library(jsonlite)

data(dune)
data(varespec)

reference <- function(x) {
  set.seed(20261215)
  fit <- metaMDS(x, distance = "bray", k = 2, trymax = 50,
                 autotransform = FALSE, trace = 0)
  d <- as.matrix(vegdist(x, "bray"))
  list(
    data = unname(as.matrix(x)),
    sites = rownames(x),
    species = colnames(x),
    bray = unname(d),
    stress = fit$stress,
    converged = fit$converged,
    points = unname(fit$points),
    # species scores from vegan's own site points, to check wascores alone
    wascores = unname(wascores(fit$points, x, expand = TRUE))
  )
}

out <- list(
  vegan = as.character(packageVersion("vegan")),
  dune = reference(dune),
  varespec = reference(varespec)
)
write_json(out, "tests/fixtures/nmds-vegan.json", digits = NA, auto_unbox = TRUE)
cat("dune stress", out$dune$stress, "varespec stress", out$varespec$stress, "\n")
