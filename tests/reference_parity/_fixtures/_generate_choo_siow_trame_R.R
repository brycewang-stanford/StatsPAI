# Reference numbers for tests/reference_parity/test_choo_siow_trame_parity.py
# (parity round 2026-12-22): TraME-R 0.5.1 (Galichon and co-authors, GPL-2,
# GitHub only), run as a black box. Writes choo_siow_trame_R.json.
#
# TraME-R is not on CRAN. It was built into a private library:
#   R_MAKEVARS_USER=<file with FLIBS below> R CMD INSTALL -l ~/.statspai-rlib-dec22-trame TraME-R-master
# from the tarball of github.com/TraME-Project/TraME-R (master, last pushed
# 2018-08-22). R's Makeconf asks for the gfortran runtime under /opt/gfortran,
# which is not installed; FLIBS pointed at R's own libgfortran.5.dylib /
# libquadmath.0.dylib plus libemutls_w.a / libheapt_w.a of Homebrew GCC 16.2:
#   FLIBS = -L<gcc>/lib/gcc/current/gcc/aarch64-apple-darwin25/16 -lemutls_w -lheapt_w \
#           <R>/lib/libgfortran.5.dylib <R>/lib/libquadmath.0.dylib
# Its other dependencies (Rcpp, RcppArmadillo, rootSolve, nloptr, nleqslv,
# snow, snowfall, digest) come from the user library and ~/.statspai-rlib-pc-panel.
#
#   R_LIBS=~/.statspai-rlib-dec22-trame:~/.statspai-rlib-pc-panel \
#     Rscript tests/reference_parity/_fixtures/_generate_choo_siow_trame_R.R
#
# What is run, per table (the TU logit model with scale 1 on both sides is the
# Choo-Siow model; Phi is the joint surplus, as in sp.choo_siow):
# * mle(buildModel_TUlogit(basis, n, m), mu): TraME's maximum likelihood
#   estimator over individuals (byIndiv = TRUE), from its own start and from a
#   start given in the table (theta0);
# * model$mme(model, mu): TraME's moment-matching estimator. Its nloptr call
#   stops on a relative change of the objective (status 3) that no argument
#   reaches, so it is reported, not pinned;
# * solveEquilibrium.DSE(build_market_TU_logit(n, m, Phi)): the equilibrium for
#   a given surplus (the S3 method has to be called by name: the NAMESPACE
#   exports it but does not register it);
# * NonparametricEstimationTUGeneral with logit errors: the surplus of the
#   saturated model, found numerically (table 1 only; table 2 has an empty
#   couple cell, where the surplus is -Inf).
# Both estimators need the masses on the scale of a share: on the raw counts
# (2e5 households) mme returns status -1 at theta = 0 and mle does not finish
# in ten minutes. Every table is divided by the number of men, sum(n); the
# estimators are invariant to that scale and the equilibrium is homogeneous of
# degree one, so the equilibrium is reported back on the scale of the counts.
suppressMessages({library(TraME.R); library(jsonlite)})
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))

cupid <- fromJSON(file.path(here, "choo_siow_cupid.json"))
basis_sum <- function(B, beta) {
  phi <- matrix(0, dim(B)[1], dim(B)[2])
  for (k in seq_along(beta)) phi <- phi + B[, , k] * beta[k]
  phi
}
equilibrium <- function(n, m, phi) {
  sc <- sum(n)
  e <- solveEquilibrium.DSE(build_market_TU_logit(n / sc, m / sc, phi),
                            xFirst = TRUE, notifications = FALSE, tol = 1e-14)
  list(muxy = e$mu * sc, mux0 = e$mux0 * sc, mu0y = e$mu0y * sc, iter = e$iter)
}

## ---- table 1: cupid's simulated table (X = 5, Y = 4, K = 6) -----------------
t1 <- cupid$inputs
t1$theta0 <- cupid$poisson_glm_newton$beta  # cupid's Newton root, a start only

## ---- table 2: a new table (X = 6, Y = 5, K = 4), drawn here ----------------
# Households drawn from TraME's own equilibrium for beta_true: 20,000 of
# them, multinomial over the couple cells and the two kinds of singles. Man
# type 6 and woman type 1 are rare and far apart, so the couple cell (6, 1)
# expects 0.74 households; it is set to zero after the draw, the boundary
# case: the nonparametric surplus is -Inf there, the parametric model still
# uses the cell.
set.seed(20261222)
X <- 6; Y <- 5
xs <- (1:X - 1) / (X - 1); ys <- (1:Y - 1) / (Y - 1)
B2 <- array(0, c(X, Y, 4))
B2[, , 1] <- 1
B2[, , 2] <- outer(1:X, 1:Y, function(a, b) 1 * (abs(xs[a] - ys[b]) < 0.13))
B2[, , 3] <- -outer(xs, ys, "-")^2
B2[, , 4] <- outer(xs, ys)
beta_true <- c(-0.8, 0.6, 8, 0.9)
n_pop <- c(0.9, 1.1, 1.0, 1.2, 0.8, 0.2); m_pop <- c(0.2, 1.2, 0.9, 1.1, 0.8)
e <- equilibrium(n_pop, m_pop, basis_sum(B2, beta_true))
p <- c(e$muxy, e$mux0, e$mu0y)  # households, not individuals
draw <- rmultinom(1, 20000, p / sum(p))[, 1]
mu2 <- matrix(draw[1:(X * Y)], X, Y)
drawn_corner <- mu2[X, 1]
mu2[X, 1] <- 0
t2 <- list(muxy = mu2, mux0 = draw[X * Y + 1:X], mu0y = draw[X * Y + X + 1:Y],
           basis = B2, beta_true = beta_true, phi_true = basis_sum(B2, beta_true),
           cf_men = c(1200, 900, 1500, 800, 1100, 1000),
           cf_women = c(1000, 1300, 700, 1200, 900),
           theta0 = beta_true, drawn_corner = drawn_corner)

## ---- run TraME --------------------------------------------------------------
run <- function(t, nonparametric) {
  mu <- as.matrix(t$muxy); B <- t$basis
  n <- rowSums(mu) + t$mux0; m <- colSums(mu) + t$mu0y; sc <- sum(n)
  model <- buildModel_TUlogit(B, n / sc, m / sc)
  own <- suppressWarnings(mle(model, mu / sc, xtol_rel = 1e-12, print_level = 0))
  start <- suppressWarnings(mle(model, mu / sc, theta0 = t$theta0, xtol_rel = 1e-12,
                                print_level = 0))
  mme <- suppressWarnings(model$mme(model, mu / sc, xtol_rel = 1e-12, print_level = 0))
  out <- list(
    mle = list(beta = own$thetahat, fval = own$fval),
    mle_from_theta0 = list(beta = start$thetahat, fval = start$fval),
    mme = list(beta = mme$thetahat, status = mme$status),
    equilibrium_true = equilibrium(n, m, t$phi_true),
    counterfactual_true = equilibrium(t$cf_men, t$cf_women, t$phi_true))
  if (nonparametric) {
    np <- NonparametricEstimationTUGeneral(n / sc, m / sc, build_logit(nrow(mu), ncol(mu), 1),
      build_logit(ncol(mu), nrow(mu), 1), mu / sc, xtol_rel = 1e-12)
    out$nonparametric_phi <- np$phihat
  }
  out
}
out <- list(
  versions = list(R = R.version.string, TraME.R = as.character(packageVersion("TraME.R")),
                  nloptr = as.character(packageVersion("nloptr"))),
  table1 = c(list(inputs = list(theta0 = t1$theta0)), run(t1, TRUE)),
  table2 = c(list(inputs = t2[c("muxy", "mux0", "mu0y", "basis", "beta_true", "phi_true",
                                "cf_men", "cf_women", "theta0", "drawn_corner")]), run(t2, FALSE)))
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           file.path(here, "choo_siow_trame_R.json"))
cat("written\n")
