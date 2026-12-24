# Bootstrap distributions of ARIMA estimates. Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_arima_bootstrap.R
# (a) TSA::arima.boot for a pure autoregression, stationary start (version
#     1.3.1 generates wrong series for models with moving-average terms);
# (b) direct simulation, refitted by stats::arima: from a fitted ARMA(1,1) and
#     a fitted (0,0,1)(1,0,0)_4 model with stats::arima.sim, and from the
#     autoregression with the first observation kept.
suppressMessages({library(TSA); library(jsonlite)})
options(digits = 17)
B <- 3000
digest <- function(b) list(
  B = nrow(b), mean = unname(colMeans(b)), sd = unname(apply(b, 2, sd)),
  q05 = unname(apply(b, 2, quantile, .05)), q50 = unname(apply(b, 2, median)),
  q95 = unname(apply(b, 2, quantile, .95)))
est <- function(f) c(unname(coef(f)), f$sigma2)
set.seed(20261214)
y_ar <- round(3 * as.numeric(arima.sim(list(ar = .7), n = 60)) + 10, 6)
y_ar[1] <- y_ar[1] + 6  # a start far from the mean, which conditioning keeps
f <- TSA::arima(y_ar, order = c(1, 0, 0))
tsa <- list(est = est(f))
for (nm in c(TRUE, FALSE))
  tsa[[if (nm) "normal" else "residual"]] <-
    digest(TSA::arima.boot(f, cond.boot = FALSE, is.normal = nm, B = B))
keep_first <- t(replicate(B, {
  u <- numeric(60); u[1] <- y_ar[1] - coef(f)[2]
  z <- rnorm(60, sd = sqrt(f$sigma2))
  for (t in 2:60) u[t] <- coef(f)[1] * u[t - 1] + z[t]
  est(stats::arima(u + coef(f)[2], order = c(1, 0, 0)))
}))
y_arma <- round(as.numeric(arima.sim(list(ar = .7, ma = .4), n = 60)) + 10, 6)
# the defaults of optim stop 5e-6 short of the maximum
tight <- function(k) list(reltol = 1e-14, maxit = 2000, ndeps = rep(1e-5, k))
g <- stats::arima(y_arma, order = c(1, 0, 1), optim.control = tight(3))
y_s <- round(as.numeric(arima.sim(list(ar = c(0, 0, 0, .6), ma = .5), n = 60)), 6)
h <- stats::arima(y_s, order = c(0, 0, 1),
                  seasonal = list(order = c(1, 0, 0), period = 4),
                  include.mean = FALSE, optim.control = tight(2))
simulate <- function(ar, ma, mean, s2, refit) {
  out <- matrix(NA_real_, B, length(refit(y_arma)))
  for (i in seq_len(B)) {
    x <- mean + as.numeric(arima.sim(list(ar = ar, ma = ma), n = 60,
                                     sd = sqrt(s2), n.start = 200))
    r <- try(suppressWarnings(refit(x)), silent = TRUE)
    if (!inherits(r, "try-error")) out[i, ] <- r
  }
  out[complete.cases(out), ]
}
cg <- coef(g); ch <- coef(h)
arma <- simulate(cg["ar1"], cg["ma1"], cg["intercept"], g$sigma2,
                 function(x) est(stats::arima(x, order = c(1, 0, 1))))
seas <- simulate(c(0, 0, 0, ch["sar1"]), ch["ma1"], 0, h$sigma2,
                 function(x) est(stats::arima(x, order = c(0, 0, 1),
                   seasonal = list(order = c(1, 0, 0), period = 4),
                   include.mean = FALSE)))
out <- list(
  versions = list(R = R.version.string, TSA = as.character(packageVersion("TSA"))),
  data = list(ar = y_ar, arma = y_arma, seasonal = y_s),
  tsa = tsa,
  direct = list(arma = c(list(est = est(g)), digest(arma)),
                seasonal = c(list(est = est(h)), digest(seas)),
                conditional_ar = c(list(est = est(f)), digest(keep_first))))
write_json(out, "tests/reference_parity/_fixtures/arima_bootstrap_r.json",
           digits = NA, auto_unbox = TRUE)
