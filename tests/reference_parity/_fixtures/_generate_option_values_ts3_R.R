# boxcox_ar(order_max = ), arimax(trend = "c") with a difference, the AIC of
# beveridge_nelson (test_option_values_ts3_R_parity.py). TSA, stats.
#   cd tests/reference_parity/_fixtures; Rscript _generate_option_values_ts3_R.R
.libPaths(c("~/.statspai-rlib-pc-ts1", .libPaths()))
suppressPackageStartupMessages({library(TSA); library(jsonlite)})
pdf(NULL)
y <- as.numeric(AirPassengers)
out <- list(versions = list(TSA = as.character(packageVersion("TSA")), R = R.version.string), y = y)
grid <- seq(-1, 1, 0.25)
# TSA::BoxCox.ar returns the same numbers whatever order= is
tsa <- lapply(c(1, 13), function(p) BoxCox.ar(y, order = p, lambda = grid, method = "yule-walker"))
own <- BoxCox.ar(y, lambda = grid, method = "yule-walker")
out$tsa <- list(o1 = tsa[[1]]$loglike, o13 = tsa[[2]]$loglike, default = own$loglike)
# its profile from stats::ar with the order asked for
u <- y / (max(y) + 1); n <- length(u)
out$boxcox <- lapply(c(o1 = 1, o3 = 3, o11 = 11, o13 = 13), function(p) sapply(grid, function(l) {
  b <- if (l == 0) log(u) else (u^l - 1) / l
  v <- ar(b, order.max = p, method = "yule-walker")$var.pred
  -n / 2 * log(v) + (l - 1) * sum(log(u)) }))
# drift of an ARIMA(1,1,0) with a regressor: the mean of the differenced
# series (stats::arima itself starts the level with a variance of 1e6)
z <- log(y); n <- length(z); x <- sin(seq_len(n) * 0.7)
fit <- function(...) stats::arima(diff(z), c(1, 0, 0), xreg = cbind(x = diff(x)), method = "ML",
  optim.control = list(reltol = 1e-16, maxit = 1000, ndeps = rep(1e-5, 3)), ...)
f <- fit(); f <- fit(init = coef(f))
b <- coef(f); names(b)[names(b) == "intercept"] <- "drift"
out$drift <- list(b = as.list(b), ll = as.numeric(logLik(f)), s2 = f$sigma2)
# AIC of autoregressions of the first difference on common rows
d <- diff(z); K <- 5; E <- embed(d, K + 1)
out$bn_aic <- sapply(0:K, function(p) {
  m <- if (p == 0) lm(E[, 1] ~ 1) else lm(E[, 1] ~ E[, 2:(p + 1)])
  extractAIC(m)[2] })
write_json(out, "option_values_ts3_R.json", digits = NA, auto_unbox = TRUE)
