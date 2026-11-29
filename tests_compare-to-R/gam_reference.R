#!/usr/bin/env Rscript
# mgcv references for ds's GAMRegressor and GAMClassifier: gaussian and
# binomial gam() fits with cubic regression ("cr"), P-spline ("ps") and
# B-spline ("bs") smooths, at fixed sp, with GCV.Cp (GCV, or UBRE for the
# binomial) and with REML, plus multinom() fits for more than two classes.
#
# Each case is fitted twice: with mgcv's default controls (what a user gets),
# and "tight", converged to the optimum of mgcv's own criterion (outer Newton
# conv.tol, magic's mgcv.tol and the P-IRLS epsilon at 1e-13), which is what
# ds is compared with. The basis matrices of a few smooths (smoothCon with
# the constraint absorbed) are stored too.
#
# Writes tests/fixtures/gam-mgcv.json, or the path given as the first argument.
suppressPackageStartupMessages({
  library(jsonlite)
  library(mgcv)
  library(palmerpenguins)
})

args <- commandArgs(trailingOnly = TRUE)
out_path <- if (length(args) >= 1) args[[1]] else {
  here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
  file.path(here, "..", "tests", "fixtures", "gam-mgcv.json")
}

# Data ----------------------------------------------------------------------
set.seed(20261128)
sine <- data.frame(x = (0:99) / 10)
sine$y <- sin(sine$x) + rnorm(100, 0, 0.3)
sine$y3 <- sin(sine$x) + rnorm(100, 0, 3)

n2 <- 200
two <- data.frame(x1 = round(runif(n2), 3), x2 = round(runif(n2), 3), z = round(rnorm(n2), 3))
f1 <- sin(2 * pi * two$x1)
f2 <- 2 * (two$x2 - 0.5)^2
two$y <- f1 + f2 + 0.5 * two$z + rnorm(n2, 0, 0.4)
two$yb <- rbinom(n2, 1, plogis(1.5 * f1 + 2 * f2 - 0.3 + 0.4 * two$z))
eta1 <- 1.2 * f1 + 0.3
eta2 <- -1.5 * f2 + 0.8 * two$z
pr <- cbind(1, exp(eta1), exp(eta2))
two$yc <- apply(pr / rowSums(pr), 1, function(p) sample(0:2, 1, prob = p))

penguins_df <- as.data.frame(penguins)
penguins_df <- penguins_df[complete.cases(penguins_df[, c("body_mass_g", "flipper_length_mm",
                                                          "bill_length_mm", "bill_depth_mm", "sex")]), ]
penguins_df <- data.frame(
  species = as.character(penguins_df$species),
  species_code = as.integer(penguins_df$species) - 1L,
  male = as.integer(penguins_df$sex == "male"),
  body_mass_g = penguins_df$body_mass_g,
  flipper_length_mm = as.numeric(penguins_df$flipper_length_mm),
  bill_length_mm = penguins_df$bill_length_mm,
  bill_depth_mm = penguins_df$bill_depth_mm
)
rownames(penguins_df) <- NULL

data_sets <- list(sine = sine, two = two, penguins = penguins_df)

# New points for predict(): inside and outside the training range
new_points <- list(
  sine = data.frame(x = c(-0.5, 0, 0.37, 2.5, 5.05, 9.9, 10.4)),
  two = data.frame(x1 = c(-0.05, 0, 0.2, 0.5, 0.81, 1.1), x2 = c(0.5, 1.02, 0.3, 0.05, 0.9, 0.5),
                   z = c(0, 1, -1, 0.5, 2, -0.3)),
  penguins = data.frame(flipper_length_mm = c(170, 190, 200, 215, 235), bill_length_mm = c(35, 40, 45, 50, 60),
                        bill_depth_mm = c(14, 16, 18, 19, 21), body_mass_g = c(2800, 3500, 4200, 5000, 6500))
)

# Cases ---------------------------------------------------------------------
# formula: the mgcv formula; ds: the ds options (X columns, linear terms,
# nSplines per column, basis, smoothMethod, lambda); knots: mgcv knots
cases <- list(
  sine_cr4_unpenalized = list(data = "sine", formula = "y ~ s(x, bs = 'cr', k = 4, fx = TRUE)",
                              ds = list(X = "x", y = "y")),
  sine3_cr4_unpenalized = list(data = "sine", formula = "y3 ~ s(x, bs = 'cr', k = 4, fx = TRUE)",
                               ds = list(X = "x", y = "y3")),
  sine_cr10_sp = list(data = "sine", formula = "y ~ s(x, bs = 'cr', k = 10)", sp = 0.5,
                      ds = list(X = "x", y = "y", nSplines = 10, lambda = 0.5)),
  sine_cr10_gcv = list(data = "sine", formula = "y ~ s(x, bs = 'cr', k = 10)", method = "GCV.Cp",
                       ds = list(X = "x", y = "y", nSplines = 10, smoothMethod = "GCV")),
  sine_cr10_reml = list(data = "sine", formula = "y ~ s(x, bs = 'cr', k = 10)", method = "REML",
                        ds = list(X = "x", y = "y", nSplines = 10, smoothMethod = "REML")),
  sine3_cr10_gcv = list(data = "sine", formula = "y3 ~ s(x, bs = 'cr', k = 10)", method = "GCV.Cp",
                        ds = list(X = "x", y = "y3", nSplines = 10, smoothMethod = "GCV")),
  sine3_cr10_reml = list(data = "sine", formula = "y3 ~ s(x, bs = 'cr', k = 10)", method = "REML",
                         ds = list(X = "x", y = "y3", nSplines = 10, smoothMethod = "REML")),
  sine_cr8_uniform_reml = list(data = "sine", formula = "y ~ s(x, bs = 'cr', k = 8)", method = "REML",
                               knots = list(x = seq(0, 9.9, length = 8)),
                               ds = list(X = "x", y = "y", nSplines = 8, smoothMethod = "REML",
                                         knotPlacement = "uniform")),
  sine_ps12_reml = list(data = "sine", formula = "y ~ s(x, bs = 'ps', k = 12)", method = "REML",
                        ds = list(X = "x", y = "y", nSplines = 12, basis = "ps", smoothMethod = "REML")),
  sine_ps10_m3_sp = list(data = "sine", formula = "y ~ s(x, bs = 'ps', k = 10, m = c(2, 3))", sp = 2,
                         ds = list(X = "x", y = "y", nSplines = 10, basis = "ps", penaltyOrder = 3, lambda = 2)),
  sine_bs10_gcv = list(data = "sine", formula = "y ~ s(x, bs = 'bs', k = 10)", method = "GCV.Cp",
                       ds = list(X = "x", y = "y", nSplines = 10, basis = "bs", smoothMethod = "GCV")),
  two_linear_sp = list(data = "two", formula = "y ~ z + s(x1, bs = 'cr', k = 10) + s(x2, bs = 'cr', k = 8)",
                       sp = c(0.05, 3),
                       ds = list(X = c("x1", "x2", "z"), y = "y", linear = "z", nSplines = c(10, 8, 0),
                                 lambda = c(0.05, 3))),
  two_linear_gcv = list(data = "two", formula = "y ~ z + s(x1, bs = 'cr', k = 10) + s(x2, bs = 'cr', k = 8)",
                        method = "GCV.Cp",
                        ds = list(X = c("x1", "x2", "z"), y = "y", linear = "z", nSplines = c(10, 8, 0),
                                  smoothMethod = "GCV")),
  two_linear_reml = list(data = "two", formula = "y ~ z + s(x1, bs = 'cr', k = 10) + s(x2, bs = 'cr', k = 8)",
                         method = "REML",
                         ds = list(X = c("x1", "x2", "z"), y = "y", linear = "z", nSplines = c(10, 8, 0),
                                   smoothMethod = "REML")),
  penguins_mass_reml = list(data = "penguins",
                            formula = "body_mass_g ~ bill_depth_mm + s(flipper_length_mm, bs = 'cr', k = 10) + s(bill_length_mm, bs = 'cr', k = 10)",
                            method = "REML",
                            ds = list(X = c("flipper_length_mm", "bill_length_mm", "bill_depth_mm"), y = "body_mass_g",
                                      linear = "bill_depth_mm", nSplines = 10, smoothMethod = "REML")),
  penguins_mass_gcv = list(data = "penguins",
                           formula = "body_mass_g ~ s(flipper_length_mm, bs = 'cr', k = 10) + s(bill_length_mm, bs = 'cr', k = 10) + s(bill_depth_mm, bs = 'cr', k = 10)",
                           method = "GCV.Cp",
                           ds = list(X = c("flipper_length_mm", "bill_length_mm", "bill_depth_mm"), y = "body_mass_g",
                                     nSplines = 10, smoothMethod = "GCV")),
  two_binomial_unpenalized = list(data = "two", family = "binomial",
                                  formula = "yb ~ s(x1, bs = 'cr', k = 5, fx = TRUE) + s(x2, bs = 'cr', k = 4, fx = TRUE)",
                                  ds = list(X = c("x1", "x2"), y = "yb", nSplines = c(5, 4))),
  two_binomial_sp = list(data = "two", family = "binomial",
                         formula = "yb ~ s(x1, bs = 'cr', k = 8) + s(x2, bs = 'cr', k = 8)", sp = c(0.02, 1),
                         ds = list(X = c("x1", "x2"), y = "yb", nSplines = 8, lambda = c(0.02, 1))),
  two_binomial_ubre = list(data = "two", family = "binomial",
                           formula = "yb ~ z + s(x1, bs = 'cr', k = 8) + s(x2, bs = 'cr', k = 8)", method = "GCV.Cp",
                           ds = list(X = c("x1", "x2", "z"), y = "yb", linear = "z", nSplines = 8, smoothMethod = "GCV")),
  two_binomial_reml = list(data = "two", family = "binomial",
                           formula = "yb ~ z + s(x1, bs = 'cr', k = 8) + s(x2, bs = 'cr', k = 8)", method = "REML",
                           ds = list(X = c("x1", "x2", "z"), y = "yb", linear = "z", nSplines = 8, smoothMethod = "REML")),
  penguins_male_reml = list(data = "penguins", family = "binomial",
                            formula = "male ~ s(body_mass_g, bs = 'cr', k = 8) + s(bill_depth_mm, bs = 'cr', k = 8)",
                            method = "REML",
                            ds = list(X = c("body_mass_g", "bill_depth_mm"), y = "male", nSplines = 8,
                                      smoothMethod = "REML")),
  penguins_male_ps_ubre = list(data = "penguins", family = "binomial",
                               formula = "male ~ s(body_mass_g, bs = 'ps', k = 8) + s(bill_length_mm, bs = 'ps', k = 8)",
                               method = "GCV.Cp",
                               ds = list(X = c("body_mass_g", "bill_length_mm"), y = "male", nSplines = 8,
                                         basis = "ps", smoothMethod = "GCV")),
  # multinom(K): the formula is repeated for each of the K linear predictors
  two_multinom_reml = list(data = "two", family = "multinom", K = 2,
                           formula = "yc ~ s(x1, bs = 'cr', k = 6) + s(x2, bs = 'cr', k = 6)", method = "REML",
                           ds = list(X = c("x1", "x2"), y = "yc", nSplines = 6, smoothMethod = "REML")),
  two_multinom_sp = list(data = "two", family = "multinom", K = 2,
                         formula = "yc ~ z + s(x1, bs = 'cr', k = 6) + s(x2, bs = 'cr', k = 5)", sp = c(0.1, 1, 0.5, 2),
                         ds = list(X = c("x1", "x2", "z"), y = "yc", linear = "z", nSplines = c(6, 5, 0),
                                   lambda = c(0.1, 1, 0.5, 2))),
  penguins_species_reml = list(data = "penguins", family = "multinom", K = 2,
                               formula = "species_code ~ s(body_mass_g, bs = 'cr', k = 6) + s(flipper_length_mm, bs = 'cr', k = 6)",
                               method = "REML",
                               ds = list(X = c("body_mass_g", "flipper_length_mm"), y = "species",
                                         nSplines = 6, smoothMethod = "REML"))
)

tight <- gam.control(epsilon = 1e-13, mgcv.tol = 1e-13, newton = list(conv.tol = 1e-13), maxit = 400)

summarise <- function(b, d, nd) {
  s <- summary(b)
  fam <- b$family$family
  pr <- predict(b, newdata = nd, se.fit = TRUE)
  st <- s$s.table
  multi <- fam == "multinom"
  lp <- if (multi) b$linear.predictors else as.numeric(b$linear.predictors)
  list(
    coefficients = unname(coef(b)),
    coefNames = names(coef(b)),
    fitted = if (multi) unname(lapply(seq_len(nrow(fitted(b))), function(i) fitted(b)[i, ])) else unname(as.numeric(fitted(b))),
    linearPredictors = if (multi) unname(lapply(seq_len(nrow(lp)), function(i) lp[i, ])) else unname(lp),
    edf = unname(b$edf),
    edf1 = unname(b$edf1),
    Vp = unname(lapply(seq_len(nrow(b$Vp)), function(i) as.numeric(b$Vp[i, ]))),
    sp = if (length(b$sp)) unname(b$sp) else NULL,
    score = if (is.null(b$gcv.ubre)) NULL else as.numeric(b$gcv.ubre),
    scale = b$sig2,
    sTable = list(names = rownames(st), edf = unname(st[, 1]), refDf = unname(st[, 2]),
                  stat = unname(st[, 3]), p = unname(st[, 4])),
    pTable = list(names = rownames(s$p.table), estimate = unname(s$p.table[, 1]), se = unname(s$p.table[, 2]),
                  stat = unname(s$p.table[, 3]), p = unname(s$p.table[, 4])),
    rSqAdj = if (is.null(s$r.sq)) NA else s$r.sq,
    devExplained = s$dev.expl,
    deviance = b$deviance,
    nullDeviance = b$null.deviance,
    residualDf = s$residual.df,
    newFit = if (multi) unname(lapply(seq_len(nrow(pr$fit)), function(i) pr$fit[i, ])) else unname(as.numeric(pr$fit)),
    newSe = if (multi) unname(lapply(seq_len(nrow(pr$se.fit)), function(i) pr$se.fit[i, ])) else unname(as.numeric(pr$se.fit)),
    knots = lapply(b$smooth, function(sm) if (!is.null(sm$xp)) sm$xp else sm$knots),
    messages = if (is.null(b$outer.info)) NULL else as.character(b$outer.info$conv)
  )
}

fit_case <- function(spec, control) {
  d <- data_sets[[spec$data]]
  f <- as.formula(spec$formula)
  fam <- if (is.null(spec$family)) gaussian() else if (spec$family == "multinom") multinom(K = spec$K) else get(spec$family)()
  if (!is.null(spec$K)) f <- c(list(f), rep(list(as.formula(sub("^[^~]*", "", spec$formula))), spec$K - 1))
  method <- if (is.null(spec$method)) "GCV.Cp" else spec$method
  b <- gam(f, data = d, family = fam, method = method, sp = spec$sp, knots = spec$knots, control = control)
  summarise(b, d, new_points[[spec$data]])
}

fits <- list()
for (name in names(cases)) {
  spec <- cases[[name]]
  fits[[name]] <- list(
    data = spec$data, formula = spec$formula,
    family = if (is.null(spec$family)) "gaussian" else spec$family,
    ds = spec$ds,
    default = suppressWarnings(fit_case(spec, gam.control())),
    tight = suppressWarnings(fit_case(spec, tight))
  )
}

# Basis matrices ------------------------------------------------------------
basis_cases <- list(
  cr = list(data = "two", term = "x1", spec = s(x1, bs = "cr", k = 9)),
  cr_penguins = list(data = "penguins", term = "flipper_length_mm", spec = s(flipper_length_mm, bs = "cr", k = 10)),
  ps = list(data = "two", term = "x1", spec = s(x1, bs = "ps", k = 9)),
  ps_m3 = list(data = "two", term = "x2", spec = s(x2, bs = "ps", k = 11, m = c(2, 3))),
  bs = list(data = "two", term = "x1", spec = s(x1, bs = "bs", k = 9)),
  bs_m1 = list(data = "two", term = "x2", spec = s(x2, bs = "bs", k = 7, m = c(3, 1)))
)
bases <- lapply(basis_cases, function(bc) {
  d <- data_sets[[bc$data]]
  sm <- smoothCon(bc$spec, data = d, absorb.cons = TRUE, scale.penalty = TRUE)[[1]]
  nd <- data.frame(seq(min(d[[bc$term]]) - 0.1 * diff(range(d[[bc$term]])),
                       max(d[[bc$term]]) + 0.1 * diff(range(d[[bc$term]])), length = 13))
  names(nd) <- bc$term
  list(data = bc$data, term = bc$term, basis = sm$bs.dim, X = lapply(seq_len(nrow(sm$X)), function(i) sm$X[i, ]),
       S = lapply(seq_len(nrow(sm$S[[1]])), function(i) sm$S[[1]][i, ]), rank = sm$rank,
       newX = nd[[1]], P = lapply(seq_len(nrow(nd)), function(i) PredictMat(sm, nd)[i, ]))
})

out <- list(
  generator = sprintf("tests_compare-to-R/gam_reference.R, mgcv %s, %s", packageVersion("mgcv"), R.version.string),
  data = lapply(data_sets, function(d) as.list(d)),
  newPoints = lapply(new_points, function(d) as.list(d)),
  fits = fits,
  bases = bases
)
write_json(out, out_path, digits = NA, auto_unbox = TRUE, null = "null")
cat("wrote", out_path, "\n")
