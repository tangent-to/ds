#!/usr/bin/env Rscript
# vegan references for ds's correspondence analysis (mva.CA): unconstrained
# cca() on vegan's dune (20 sites x 30 species) and varespec (24 x 44).
#
# Stored for each data set: the table, the eigenvalues (ca$CA$eig), the total
# inertia (ca$tot.chi), the raw site and species scores (ca$CA$u, ca$CA$v),
# and the site and species scores in scaling 1 and 2 computed here by hand
# from u, v and the eigenvalues, with the formulas of Legendre and Legendre
# (2012, section 9.2):
#   scaling 1: sites F = V_hat Lambda^(1/2), species V
#   scaling 2: sites V_hat, species F_hat = V Lambda^(1/2)
# where V_hat = u and V = v. The test thus checks the formulas, not the
# constants vegan's scores() applies. The weighted orthonormality of u and v
# (sum r_i u_ik^2 = 1, sum c_j v_jk^2 = 1) is checked here before writing.
#
# Writes tests/fixtures/ca-vegan.json, or the path given as the first argument.
suppressPackageStartupMessages({
  library(jsonlite)
  library(vegan)
})

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else {
  here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
  file.path(here, "..", "tests", "fixtures", "ca-vegan.json")
}

reference <- function(X) {
  X <- as.matrix(X)
  fit <- cca(X)
  eig <- unname(fit$CA$eig)
  u <- unname(fit$CA$u)
  v <- unname(fit$CA$v)
  P <- X / sum(X)
  r <- rowSums(P)
  cw <- colSums(P)
  stopifnot(max(abs(colSums(r * u^2) - 1)) < 1e-10)
  stopifnot(max(abs(colSums(cw * v^2) - 1)) < 1e-10)
  half <- diag(sqrt(eig), nrow = length(eig))
  list(
    data = unname(X),
    sites = rownames(X),
    species = colnames(X),
    eigenvalues = eig,
    totalInertia = fit$tot.chi,
    u = u,
    v = v,
    scaling1 = list(sites = u %*% half, species = v),
    scaling2 = list(sites = u, species = v %*% half)
  )
}

data(dune)
data(varespec)
out <- list(
  vegan = as.character(packageVersion("vegan")),
  dune = reference(dune),
  varespec = reference(varespec)
)
writeLines(toJSON(out, digits = NA, matrix = "rowmajor", auto_unbox = TRUE), out_path)
cat("wrote", out_path, "\n")
