# Reference for tests/reference_parity/test_nonlinear_icp_r_parity.py.
#
# Packages (GPL, black boxes): nonlinearICP 0.1.2.1 and CondIndTests 0.1.5
# from the authors' repository (GitHub
# christinaheinze/nonlinearICP-and-CondIndTests; both archived on CRAN), and
# mgcv, which they fit with.
#
# Cases 0 to 3, every subset of {x1, x2, x3}, two regressions (gam: the
# package's own; linear: lm) and two residual tests:
#   * p_levene_wilcoxon: the p-value of
#     CondIndTests::InvariantResidualDistributionTest with its defaults (for
#     lm: leveneAndWilcoxResidualDistributions on the fitted values);
#   * p_ks_package: the same with test = ksResidualDistributions, whose
#     p-value is asymptotic;
#   * p_ks_exact: the same one-against-the-rest comparisons with
#     stats::ks.test(exact = TRUE). One test with two environments, K with
#     K > 2, the smallest p-value times the number of tests.
# p-values are capped at 1 here; the package does not cap them.
# gcv, rss: of the mgcv fit, to see where two optimisers stop at different
# minima of the GCV score.
# accepted_*: the sets nonlinearICP() accepts with each test.
#
# Case 4 has a predictor with four values, for which the package's s() fails
# in mgcv. It enters as factor(x1); exact Kolmogorov-Smirnov only.
#
#   R_LIBS=<private lib> Rscript tests/reference_parity/_fixtures/_generate_nonlinear_icp_R.R
suppressMessages({
  library(CondIndTests); library(nonlinearICP); library(mgcv); library(jsonlite)
})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0) here <- "."
d <- read.csv(file.path(here, "nonlinear_icp_data.csv"))
xs <- c("x1", "x2", "x3")
subsets <- c(list(character(0)), unlist(lapply(1:3, function(m)
  combn(xs, m, simplify = FALSE)), recursive = FALSE))
named <- function(sets) lapply(sets, function(s) I(xs[s]))
cap <- function(p) min(1, p)

ks_exact <- function(r, env) {
  lev <- unique(env)
  if (length(lev) == 2) lev <- lev[1]
  p <- sapply(lev, function(e) ks.test(r[env == e], r[env != e], exact = TRUE)$p.value)
  cap(length(lev) * min(p))
}
lin_ks <- function(Y, E, X, alpha = 0.05, verbose = FALSE) {
  f <- if (NCOL(X) == 0) rep(mean(Y), length(Y)) else as.numeric(fitted(lm(Y ~ as.matrix(X))))
  ksResidualDistributions(Y, f, E, verbose)
}

cases <- list()
for (k in 0:3) {
  s <- d[d$case == k, ]
  E <- as.factor(s$env)
  X <- as.matrix(s[, xs])
  per <- lapply(subsets, function(sub) {
    m0 <- lm(reformulate(c("1", sub), "y"), data = s)
    linear <- list(
      p_ks_exact = ks_exact(residuals(m0), s$env),
      p_levene_wilcoxon = cap(leveneAndWilcoxResidualDistributions(
        s$y, as.numeric(fitted(m0)), E, FALSE)$pvalue))
    if (length(sub) == 0) return(list(subset = I(sub), linear = linear))
    g <- gam(reformulate(paste0("s(", sub, ")"), "y"), data = s)
    z <- X[, sub, drop = FALSE]
    list(subset = I(sub), linear = linear, gam = list(
      gcv = unname(g$gcv.ubre), rss = sum(residuals(g)^2),
      p_ks_exact = ks_exact(residuals(g), s$env),
      p_ks_package = cap(InvariantResidualDistributionTest(
        s$y, E, z, test = ksResidualDistributions)$pvalue),
      p_levene_wilcoxon = cap(InvariantResidualDistributionTest(s$y, E, z)$pvalue)))
  })
  run <- function(...) {
    set.seed(1)
    named(nonlinearICP(X, s$y, E, stopIfEmpty = FALSE,
                       retrieveDefiningsSets = FALSE, ...)$acceptedSets)
  }
  cases[[length(cases) + 1]] <- list(
    case = k, n_env = nlevels(E), subsets = per,
    accepted_ks = run(argsCondIndTest = list(test = ksResidualDistributions)),
    accepted_levene_wilcoxon = run(),
    accepted_linear_ks = run(condIndTest = lin_ks))
}

s <- d[d$case == 4, ]
few <- lapply(subsets[-1], function(sub) {
  term <- c(x1 = "factor(x1)", x2 = "s(x2)", x3 = "s(x3)")[sub]
  g <- gam(reformulate(unname(term), "y"), data = s)
  list(subset = I(sub), rss = sum(residuals(g)^2),
       p_ks_exact = ks_exact(residuals(g), s$env))
})

write_json(list(R = R.version.string,
                nonlinearICP = as.character(packageVersion("nonlinearICP")),
                CondIndTests = as.character(packageVersion("CondIndTests")),
                mgcv = as.character(packageVersion("mgcv")),
                sha = packageDescription("nonlinearICP")$RemoteSha,
                cases = cases, few_values = few),
           file.path(here, "nonlinear_icp_R.json"), digits = NA, auto_unbox = TRUE)
