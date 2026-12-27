# Options of the univariate time-series functions that no comparison had used
# (2026-12-27). Packages are run as black boxes.
# Data: opt27_ts_data.csv, nonlinear_ts_data.csv. Run: Rscript <this file>
.libPaths(c("~/.cache/statspai-refs/Rlib", "~/.statspai-rlib-pc-ts1",
            "~/.statspai-rlib-pc-ts2", "~/.statspai-rlib-pc-ts3", .libPaths()))
suppressPackageStartupMessages({ library(jsonlite); library(forecast); library(tseries)
  library(urca); library(fracdiff); library(astsa); library(NTS); library(ltsa)
  library(glarma); library(lmtest); library(sandwich) })
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
setwd(dirname(normalizePath(f)))
quiet <- function(e) { sink(nullfile()); on.exit(sink()); suppressWarnings(suppressMessages(force(e))) }
D <- read.csv("opt27_ts_data.csv"); n <- nrow(D); N <- read.csv("nonlinear_ts_data.csv")
pk <- c("forecast", "tseries", "urca", "fracdiff", "astsa", "NTS", "ltsa", "glarma", "lmtest", "sandwich")
out <- list(versions = c(list(R = R.version.string),
  sapply(pk, function(p) as.character(packageVersion(p)), simplify = FALSE)))
step <- function(name, e) {
  r <- tryCatch(force(e), error = function(e) { message(name, ": ", conditionMessage(e)); NULL })
  out[[name]] <<- r; cat(name, "\n")
}
w <- D$w[6:n]; q <- ts(D$q, frequency = 4)

# ---- arima by maximum likelihood; the bounds of the search --------------------
step("ml", { m <- function(x, o) { r <- arima(x, order = o, method = "ML",
      optim.control = list(reltol = 1e-15, maxit = 2000)); list(b = unname(coef(r)), s2 = r$sigma2, ll = r$loglik) }
  # optim() ends on a numerical gradient; Newton steps on the same likelihood
  up <- function(x, o) { r <- m(x, o); b <- r$b
    f <- function(b) arima(x, order = o, fixed = b, transform.pars = FALSE, method = "ML")$loglik
    for (i in 1:4) b <- b - solve(numDeriv::hessian(f, b), numDeriv::grad(f, b)); c(r, list(top = b, top_ll = f(b))) }
  list(ar2 = up(w, c(2, 0, 0)), arma11 = up(w, c(1, 0, 1)), ma2 = up(D$y3, c(0, 0, 2))) })
step("auto", { a <- function(...) { r <- auto.arima(q, stepwise = FALSE, approximation = FALSE, seasonal = TRUE, ic = "aicc", ...)
      list(order = unname(arimaorder(r))[1:6], drift = any(names(coef(r)) %in% c("drift", "intercept"))) }
  list(D0 = a(max.p = 2, max.q = 2, max.D = 0, max.P = 1, max.Q = 1, max.order = 10),
       d0 = a(max.p = 2, max.q = 2, max.d = 0, max.P = 1, max.Q = 1, max.order = 10),
       P0 = a(max.p = 2, max.q = 2, max.P = 0, max.Q = 1, max.order = 10),
       Q0 = a(max.p = 2, max.q = 2, max.P = 2, max.Q = 0, max.order = 10)) })
# ---- spectra -------------------------------------------------------------------
step("cross", { s <- spec.pgram(ts(cbind(D$y1, D$y2), frequency = 12), spans = c(3, 5), taper = .1, detrend = TRUE,
      fast = FALSE, plot = FALSE)
  list(freq = s$freq, spec = s$spec, coh = s$coh[, 1], phase = s$phase[, 1], bw = s$bandwidth, df = s$df) })
step("lagreg", { wd <- setwd(tempdir()); on.exit(setwd(wd)); graphics.off()
  r <- quiet(LagReg(ts(D$x2), ts(D$y2), L = c(3, 3), M = 20, threshold = .15, inverse = TRUE)); graphics.off(); setwd(wd)
  ft <- as.matrix(unclass(r$fit))
  list(betas = r$betas, fit = unname(ft)) })
# the response at k / M, composed from the coherency and the phase of spec.pgram
step("gain", { g <- function(taper, detrend, demean) {
    s <- spec.pgram(cbind(D$x2, D$y2), spans = c(5, 3), taper = taper, detrend = detrend, demean = demean, fast = FALSE, plot = FALSE)
    at <- (1:10) * n / 20; list(mod = sqrt(s$coh[at, 1] * s$spec[at, 2] / s$spec[at, 1]), arg = s$phase[at, 1]) }
  list(none = g(0, FALSE, FALSE), mean = g(0, FALSE, TRUE), linear = g(0, TRUE, FALSE), taper = g(.2, TRUE, FALSE)) })
# ---- decomposition with two seasonal periods ----------------------------------------
step("mstl", { x <- msts(D$q + 3 * sin(2 * pi * (1:n) / 10), seasonal.periods = c(4, 10))
  h <- function(k) { r <- mstl(x, iterate = k, s.window = c(9, 13)); unname(unclass(r)[, c("Trend", "Seasonal4", "Seasonal10")]) }
  list(x = as.numeric(x), i1 = h(1), i2 = h(2), i4 = h(4)) })
# ---- memory --------------------------------------------------------------------------
step("sperio", { a <- fdSperio(D$y3, bandw.exp = log(18.5) / log(n), beta = log(11.5) / log(n)); unlist(a) })
step("arma_sim", { set.seed(3); e <- rnorm(50); r <- tacvfARMA(phi = c(.5, .2), theta = -.4, maxLag = 49)
  list(e = e, x = as.numeric(DLSimulate(50, r, rand.gen = function(k) e[seq_len(k)]))) })
# ---- unit roots: the default truncation lags -----------------------------------------------
step("kpss", { k <- function(x, type) { r <- suppressWarnings(kpss.test(x, null = type)); list(stat = unname(r$statistic), lag = unname(r$parameter)) }
  list(level = k(w, "Level"), trend = k(w, "Trend"), big = k(D$m, "Level")) })
step("kpss_urca", { k <- function(x, type) { r <- ur.kpss(x, type = type, lags = "short"); list(stat = r@teststat, lag = r@lag) }
  list(level = k(w, "mu"), trend = k(w, "tau")) })
# Zivot-Andrews with the lag order chosen again at every break date by AIC on the
# common sample: composed from lm() and AIC()
step("za_break", { y <- D$q; dy <- c(NA, diff(y)); L <- function(x, k) c(rep(NA, k), x[seq_len(n - k)]); top <- 4
  lagd <- sapply(1:top, function(k) L(dy, k)); common <- (top + 2):n; t <- 1:n
  one <- function(b, crit) { du <- as.numeric(t > b); dt <- pmax(t - b, 0)
    X <- cbind(L(y, 1), t, du, dt)
    ic <- sapply(0:top, function(k) { m <- lm(dy ~ cbind(X, if (k) lagd[, 1:k]), subset = common); if (crit == "aic") AIC(m) else BIC(m) })
    k <- which.min(ic) - 1; m <- lm(dy ~ cbind(X, if (k) lagd[, 1:k]))
    c(k, summary(m)$coefficients[2, 3]) }
  bs <- 40:200; r <- lapply(c(aic = "aic", bic = "bic"), function(cr) t(sapply(bs, one, crit = cr)))
  list(breaks = bs, aic = r$aic, bic = r$bic) })
# ---- forecast comparison --------------------------------------------------------------------
step("dm", { e1 <- D$y1; e2 <- .8 * D$y2; r <- list()
  for (h in c(1, 3)) for (v in c("acf", "bartlett")) { m <- dm.test(e1, e2, h = h, power = 1, varestimator = v)
    r[[paste0("h", h, v)]] <- c(unname(m$statistic), m$p.value) }
  # a loss of another form: the mean over its Newey-West standard error
  d <- pmax(e1, 0) - pmax(e2, 0); m <- lm(d ~ 1)
  for (h in c(1, 3)) r[[paste0("linex", h)]] <- unname(coeftest(m, vcov = NeweyWest(m, lag = h - 1, prewhite = FALSE))[1, 1:3])
  r })
step("prnd", { num <- function(...) { tx <- capture.output(PRnd(D$y3, m = 12, ...))
    as.numeric(unlist(regmatches(tx, gregexpr("-?[0-9]+\\.?[0-9]*(e[-+]?[0-9]+)?", tx)))) }
  options(digits = 15); list(df0 = num(), df2 = num(p = 1, q = 1), df3 = num(p = 3)) })
# ---- counts with an exposure ------------------------------------------------------------------
step("glarma", { y <- N$gl_y[1:400]; X <- cbind(one = 1, gl_x = N$gl_x[1:400]); off <- .3 * sin(1:400 / 7) + log(2)
  h <- function(type, ...) { g <- quiet(glarma(y, X, offset = off, type = type, method = "NR", residuals = "Pearson", maxit = 300, grad = 1e-10, ...))
    list(delta = as.numeric(g$delta), se = sqrt(diag(g$cov)), ll = as.numeric(logLik(g))) }
  list(offset = off, poi_ma = h("Poi", thetaLags = 1:2), poi_ar = h("Poi", phiLags = 1)) })
# ---- long-run variance: the cut-off of small kernel weights --------------------------------------
step("lrvar", { x <- cbind(D$y1, D$y2); m <- lm(x ~ 1); r <- list()
  for (tol in c(1e-7, 1e-3, 5e-2)) r[[as.character(tol)]] <- unname(lrvar(x, type = "Andrews", kernel = "Quadratic Spectral", bw = 4.3,
      prewhite = FALSE, adjust = FALSE, tol = tol) * n)
  r })
write(toJSON(out, digits = NA, auto_unbox = TRUE, na = "null", null = "null"), "opt27_ts_univariate.json")
