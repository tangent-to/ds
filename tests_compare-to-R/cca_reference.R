# Reference values for canonical correspondence analysis (ter Braak, 1986),
# from vegan's cca(Y ~ X). Writes tests/fixtures/cca-vegan.json.
#   Rscript tests_compare-to-R/cca_reference.R
#
# The scaled scores are computed here from vegan's raw u, v, wa and biplot
# with the Legendre and Legendre (2012) formulas, so that the test checks the
# formulas rather than the constants of vegan's scores():
#   scaling 1: sites (wa, lc) x sqrt(eig), species v, biplot x sqrt(eig)
#   scaling 2: sites (wa, lc), species v x sqrt(eig), biplot
suppressPackageStartupMessages({ library(vegan); library(jsonlite) })
data(varespec); data(varechem); data(dune); data(dune.env)

one <- function(Y, X, formula, data) {
  set.seed(1)
  m <- cca(formula, data = data)
  a <- anova(m, permutations = 999)
  eig <- unname(m$CCA$eig)
  s <- sqrt(eig)
  sc <- function(M, f) unname(sweep(as.matrix(M), 2, f, "*"))
  list(
    Y = unname(as.matrix(Y)), species = colnames(Y),
    X = unname(as.matrix(X)), predictors = colnames(X),
    tot_chi = m$tot.chi, constrained_chi = m$CCA$tot.chi, residual_chi = m$CA$tot.chi,
    eig = eig, ca_eig = unname(m$CA$eig), rank = m$CCA$rank,
    u = unname(m$CCA$u), v = unname(m$CCA$v), wa = unname(m$CCA$wa),
    biplot = unname(as.matrix(m$CCA$biplot)),
    ca_u = unname(m$CA$u), ca_v = unname(m$CA$v),
    scaling1 = list(wa = sc(m$CCA$wa, s), lc = sc(m$CCA$u, s), species = unname(m$CCA$v),
                    biplot = sc(m$CCA$biplot, s)),
    scaling2 = list(wa = unname(m$CCA$wa), lc = unname(m$CCA$u), species = sc(m$CCA$v, s),
                    biplot = unname(as.matrix(m$CCA$biplot))),
    F = a$F[1], df = a$Df, p = a[["Pr(>F)"]][1]
  )
}

chem <- varechem[, c("N", "P", "K", "pH", "Al")]
env <- data.frame(A1 = dune.env$A1, Moisture = as.numeric(as.character(dune.env$Moisture)))
out <- list(
  varespec = one(varespec, chem, varespec ~ N + P + K + pH + Al, varechem),
  varespec_single = one(varespec, varechem[, "Al", drop = FALSE], varespec ~ Al, varechem),
  dune = one(dune, env, dune ~ A1 + Moisture, cbind(dune, env))
)
write_json(out, "tests/fixtures/cca-vegan.json", digits = NA, auto_unbox = TRUE)
cat("wrote tests/fixtures/cca-vegan.json\n")
for (n in names(out)) cat(n, "F", out[[n]]$F, "p", out[[n]]$p, "rank", out[[n]]$rank, "\n")
