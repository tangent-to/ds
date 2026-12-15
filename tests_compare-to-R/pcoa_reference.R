# Reference values for PCoA, Bray-Curtis, Jaccard and the decostand
# transformations, from vegan. Writes tests/fixtures/pcoa-vegan.json.
#   Rscript tests_compare-to-R/pcoa_reference.R
suppressPackageStartupMessages({ library(vegan); library(jsonlite) })
data(dune); data(varespec)
one <- function(X) {
  X <- as.matrix(X)
  bray <- as.matrix(vegdist(X, "bray"))
  jac_bin <- as.matrix(vegdist(X, "jaccard", binary = TRUE))
  jac_q <- as.matrix(vegdist(X, "jaccard"))
  euc <- as.matrix(dist(X))
  pc_bray <- cmdscale(as.dist(bray), k = nrow(X) - 1, eig = TRUE)
  pc_euc <- cmdscale(as.dist(euc), k = 3, eig = TRUE)
  list(
    data = unname(X), columns = colnames(X),
    bray = unname(bray), jaccard_binary = unname(jac_bin), jaccard_quantitative = unname(jac_q),
    hellinger = unname(as.matrix(decostand(X, "hellinger"))),
    total = unname(as.matrix(decostand(X, "total"))),
    pa = unname(as.matrix(decostand(X, "pa"))),
    chi_square = unname(as.matrix(decostand(X, "chi.square"))),
    pcoa_bray = list(eig = pc_bray$eig, points = unname(pc_bray$points)),
    pcoa_euclidean = list(eig = pc_euc$eig, points = unname(pc_euc$points))
  )
}
out <- list(dune = one(dune), varespec = one(varespec))
write_json(out, "tests/fixtures/pcoa-vegan.json", digits = NA, auto_unbox = TRUE)
cat("wrote tests/fixtures/pcoa-vegan.json\n")
