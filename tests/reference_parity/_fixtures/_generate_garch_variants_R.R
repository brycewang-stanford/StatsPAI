# Regenerates garch_variants_R.json: the rugarch models of
# test_garch_variants_gap_parity.py. For each: what ugarchfit reports at tight
# settings, then rugarch's own likelihood (ugarchfilter at given parameters)
# taken to its maximum by Newton steps on numDeriv's extrapolated derivatives,
# with the standard errors of its Hessian there.
# Data: garch_variants.csv, mgarch_data.csv.
# Run from this directory:  Rscript _generate_garch_variants_R.R
suppressMessages({library(rugarch); library(numDeriv); library(jsonlite)})
d <- read.csv("garch_variants.csv")
g <- read.csv("mgarch_data.csv")
w <- matrix(exp(-g$x / 2), ncol = 1)
power <- na.omit(d$power); skew <- na.omit(d$skewt)
attributes(power) <- attributes(skew) <- NULL
models <- list(
  aparch = list(y = power, v = list(model = "apARCH")),
  tgarch = list(y = power, v = list(model = "fGARCH", submodel = "TGARCH")),
  ngarch = list(y = power, v = list(model = "fGARCH", submodel = "NAGARCH")),
  aparch_m = list(y = power, v = list(model = "apARCH"),
                  m = list(archm = TRUE, archpow = 1)),
  skewt = list(y = skew, v = list(model = "sGARCH"), dist = "sstd"),
  sgarch_x = list(y = g$r1, v = list(model = "sGARCH", external.regressors = w)),
  sgarch_t_x = list(y = g$r1, v = list(model = "sGARCH", external.regressors = w),
                    dist = "std"))
out <- list(rugarch = as.character(packageVersion("rugarch")))
for (nm in names(models)) {
  k <- models[[nm]]
  dist <- if (is.null(k$dist)) "norm" else k$dist
  make <- function(fixed = list()) ugarchspec(
    variance.model = c(k$v, list(garchOrder = c(1, 1))),
    mean.model = c(list(armaOrder = c(0, 0)), k$m),
    distribution.model = dist, fixed.pars = fixed)
  fit <- ugarchfit(make(), k$y, solver = "solnp",
                   solver.control = list(tol = 1e-13, delta = 1e-9, trace = 0))
  b <- coef(fit)
  ll <- function(p) {
    names(p) <- names(b)
    likelihood(ugarchfilter(make(as.list(p)), k$y))
  }
  se <- sqrt(diag(vcov(fit)))
  # in units of standard errors from b, shifted by one because numDeriv's
  # first step is d times the argument: two hundredths of a standard error
  f <- function(u) ll(b + (u - 1) * se)
  arg <- list(d = 0.02, r = 5)
  u <- 0 * b + 1
  for (i in 1:4) u <- u - solve(hessian(f, u, method.args = arg),
                                 grad(f, u, method.args = arg))
  H <- hessian(f, u, method.args = arg)
  out[[nm]] <- list(names = names(b), coef = unname(b), se = unname(se),
    loglik = likelihood(fit), loglik_filter = ll(b),
    polished = unname(b + (u - 1) * se), polished_loglik = f(u),
    polished_se = unname(se * sqrt(diag(solve(-H)))),
    score = unname(grad(f, u, method.args = arg)))
  cat(nm, likelihood(fit) - ll(b), f(u) - ll(b), max(abs(u - 1)), "\n")
}
write(toJSON(out, auto_unbox = TRUE, digits = I(17)), "garch_variants_R.json")
