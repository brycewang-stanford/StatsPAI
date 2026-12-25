# Heteroskedastic logit: base alternative, no constants, sandwich variance
# (2026-12-25). mlogit::mlogit(heterosc = TRUE) with 40 Gauss-Laguerre points.
#   Rscript tests/reference_parity/_fixtures/_generate_option_values_choice_R.R
# vcov() of such a fit is the inverse outer product of its scores and mlogit
# has no analytic Hessian for it, so the observed information is the numerical
# derivative of its log likelihood, and the sandwich is built from its scores.
suppressMessages({library(mlogit); library(numDeriv); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fx, "b7_choice.csv"))
D <- dfidx(d, idx = list(c("case", "pid"), "alt"), choice = "choice")
tight <- list(tol = 1e-13, ftol = 1e-15, steptol = 1e-13, iterlim = 500)
one <- function(f, ref) {
  m <- do.call(mlogit, c(list(f, D, reflevel = ref, heterosc = TRUE), tight))
  # the log likelihood at any point: the same call stopped before its first step
  ll <- function(b) as.numeric(logLik(suppressWarnings(mlogit(f, D, reflevel = ref,
    heterosc = TRUE, start = setNames(b, names(coef(m))), iterlim = 0))))
  b <- as.numeric(coef(m))
  H <- numDeriv::hessian(ll, b, method.args = list(r = 4, d = 0.1, eps = 0.02, zero.tol = 1e-3))
  G <- as.matrix(m$gradient)
  V <- solve(-H)
  list(names = names(coef(m)), b = b, ll = as.numeric(logLik(m)), at = ll(b),
       opg = unname(sqrt(diag(vcov(m)))), oim = unname(sqrt(diag(V))),
       sandwich = if (nrow(G) > 1) unname(sqrt(diag(V %*% crossprod(G) %*% V))) else NA,
       rows = nrow(G))
}
out <- list(version = as.character(packageVersion("mlogit")),
  base_c = one(choice ~ price + time | income | 0, "c"),
  noconst = one(choice ~ price + time | income + 0 | 0, "a"),
  plain = one(choice ~ price + time | income | 0, "a"))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = 1), file.path(fx, "option_values_choice_R.json"))
str(out)
