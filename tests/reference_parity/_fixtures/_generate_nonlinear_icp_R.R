# Reference for tests/reference_parity/test_nonlinear_icp_r_parity.py.
#
# Packages (GPL, black boxes): nonlinearICP 0.1.2.1 and CondIndTests 0.1.5
# from the authors' repository (GitHub
# christinaheinze/nonlinearICP-and-CondIndTests; both archived on CRAN).
#
# sp.nonlinear_icp regresses y on each subset by pooled least squares and
# compares the residual distributions of the environments with
# Kolmogorov-Smirnov tests. Recorded for every subset of {x1, x2, x3}:
#   * p_pairwise_exact: stats::ks.test(exact = TRUE) on the lm residuals of
#     every pair of environments, the smallest p-value times the number of
#     pairs, capped at 1 (StatsPAI's convention);
#   * p_package: CondIndTests::ksResidualDistributions(Y, fitted(lm), E),
#     the package's Kolmogorov-Smirnov residual test given the same linear
#     fit (asymptotic p-values; with more than two environments each
#     against the rest; not capped at 1).
# And per case:
#   * accepted_package: the sets nonlinearICP() accepts when that test, on
#     the linear fit, is passed as condIndTest;
#   * accepted_default_gam: the sets nonlinearICP() accepts with its own
#     regression (a GAM) and the same Kolmogorov-Smirnov test. This is the
#     published method; it is recorded to show what a linear fit changes.
#
#   R_LIBS=<private lib> Rscript tests/reference_parity/_fixtures/_generate_nonlinear_icp_R.R
suppressMessages({library(CondIndTests); library(nonlinearICP); library(jsonlite)})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0) here <- "."
d <- read.csv(file.path(here, "nonlinear_icp_data.csv"))
xs <- c("x1", "x2", "x3")
fit_lm <- function(Y, X) if (NCOL(X) == 0) rep(mean(Y), length(Y)) else
  as.numeric(fitted(lm(Y ~ as.matrix(X))))
lin_ks <- function(Y, E, X, alpha = 0.05, verbose = FALSE)
  ksResidualDistributions(Y, fit_lm(Y, X), E, verbose)
subsets <- c(list(character(0)), unlist(lapply(1:3, function(m)
  combn(xs, m, simplify = FALSE)), recursive = FALSE))
named <- function(sets) lapply(sets, function(s) I(xs[s]))
cases <- list()
for (k in sort(unique(d$case))) {
  s <- d[d$case == k, ]
  E <- as.factor(s$env)
  X <- as.matrix(s[, xs])
  levs <- levels(E)
  per <- lapply(subsets, function(sub) {
    r <- s$y - fit_lm(s$y, X[, sub, drop = FALSE])
    pairs <- combn(levs, 2, simplify = FALSE)
    p <- sapply(pairs, function(ab)
      ks.test(r[E == ab[1]], r[E == ab[2]], exact = TRUE)$p.value)
    list(subset = I(sub), p_pairwise_exact = min(1, length(pairs) * min(p)),
         p_package = lin_ks(s$y, E, X[, sub, drop = FALSE])$pvalue)
  })
  pk <- nonlinearICP(X, s$y, E, condIndTest = lin_ks, stopIfEmpty = FALSE,
                     retrieveDefiningsSets = FALSE)
  set.seed(1)
  gam <- nonlinearICP(X, s$y, E, stopIfEmpty = FALSE,
                      argsCondIndTest = list(test = ksResidualDistributions),
                      retrieveDefiningsSets = FALSE)
  cases[[length(cases) + 1]] <- list(
    case = k, n_env = length(levs), subsets = per,
    accepted_package = named(pk$acceptedSets),
    accepted_default_gam = named(gam$acceptedSets))
}
write_json(list(R = R.version.string,
                nonlinearICP = as.character(packageVersion("nonlinearICP")),
                CondIndTests = as.character(packageVersion("CondIndTests")),
                sha = packageDescription("nonlinearICP")$RemoteSha,
                cases = cases),
           file.path(here, "nonlinear_icp_R.json"), digits = NA, auto_unbox = TRUE)
