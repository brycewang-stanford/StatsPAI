# Options of the time-series functions that no comparison had used
# (2026-12-25): orders, thresholds, deterministic terms, lag rules, padding,
# loess degrees. Every package is run as a black box.
# Data: nonlinear_ts_data.csv, option_gaps_st_ts.csv, dec20_ts2_*.csv.
# Run: Rscript <this file>   (extra libraries: see .libPaths below)
.libPaths(c("~/.cache/statspai-refs/Rlib", "~/.statspai-rlib-pc-ts1",
            "~/.statspai-rlib-pc-ts2", "~/.statspai-rlib-pc-ts3", .libPaths()))
suppressPackageStartupMessages({
  library(jsonlite); library(TSA); library(NTS); library(tsDyn); library(uroot)
  library(urca); library(strucchange); library(sandwich); library(vars)
  library(cointReg); library(MTS); library(GVARX); library(forecast)
})
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f)); setwd(here)
pdf(NULL)
quiet <- function(e) { sink(nullfile()); on.exit(sink()); suppressWarnings(suppressMessages(force(e))) }
D <- read.csv("nonlinear_ts_data.csv"); S <- read.csv("option_gaps_st_ts.csv")
v <- function(n) as.numeric(na.omit(D[[n]]))
pk <- c("TSA", "NTS", "tsDyn", "uroot", "urca", "strucchange", "sandwich", "vars",
        "cointReg", "MTS", "GVARX", "forecast")
out <- list(versions = c(list(R = R.version.string),
  sapply(pk, function(p) as.character(packageVersion(p)), simplify = FALSE)))
save_ <- function() write(toJSON(out, digits = NA, auto_unbox = TRUE, na = "null", null = "null"),
                          "option_values_ts_R.json")
step <- function(name, e) {
  r <- tryCatch(quiet(e), error = function(e) { message(name, ": ", conditionMessage(e)); NULL })
  out[[name]] <<- r
}

# ---- threshold autoregression: no constants, orders given, threshold given --
tar_ <- function(...) {
  r <- TSA::tar(v("tar"), a = .1, b = .9, print = FALSE, ...)
  list(thd = unname(r$thd), p1 = r$p1, p2 = r$p2, n1 = r$n1, n2 = r$n2,
       coef1 = unname(r$qr1$coefficients), coef2 = unname(r$qr2$coefficients),
       rms1 = unname(r$rms1), rms2 = unname(r$rms2))
}
step("tar_nocons", tar_(p1 = 2, p2 = 2, d = 1, is.constant1 = FALSE, is.constant2 = FALSE,
                        order.select = FALSE))
step("tar_onecons", tar_(p1 = 2, p2 = 1, d = 1, is.constant2 = FALSE, order.select = FALSE))
step("tar_orders", tar_(p1 = 3, p2 = 2, d = 2, order.select = FALSE))
step("tar_known", tar_(p1 = 2, p2 = 2, d = 1, order.select = FALSE, estimate.thd = FALSE,
                       threshold = 0.25))
step("tar_known_select", tar_(p1 = 3, p2 = 3, d = 1, estimate.thd = FALSE, threshold = 0.25))
step("tar_nocons_select", tar_(p1 = 3, p2 = 3, d = 1, is.constant1 = FALSE,
                               is.constant2 = FALSE))
# arranged regression ordered by another series. NTS 1.1.3 lags thrV by
# max(p, d) instead of d: thrV = y with p = 2, d = 1 is not its own default
step("thr", {
  y <- v("sv_a"); z <- v("sv_b"); F <- function(...) NTS::thr.test(y, ini = 50, ...)$F.ratio
  list(p1d1 = F(p = 1, d = 1, thrV = z), p1d2 = F(p = 1, d = 2, thrV = z),
       p2d2 = F(p = 2, d = 2, thrV = z), p2d1 = F(p = 2, d = 1, thrV = z),
       own_p2d1 = F(p = 2, d = 1, thrV = y), default_p2d1 = F(p = 2, d = 1),
       default_p2d2 = F(p = 2, d = 2)) })
# Tsay's test without a constant: nested regressions
step("tsay_nocons", {
  y <- v("tar"); E <- embed(y, 4); y0 <- E[, 1]; X <- E[, 2:4]
  Q <- cbind(X[, 1] * X, X[, 2] * X[, 2:3], X[, 3]^2)
  a <- anova(lm(y0 ~ X - 1), lm(y0 ~ X + Q - 1)); list(F = a$F[2], df = c(a$Df[2], a$Res.Df[2])) })

# ---- threshold error correction without a constant ---------------------------
step("tvecm_n", {
  M <- cbind(a = v("tv_a"), b = v("tv_b"))
  one <- function(...) {
    r <- tsDyn::TVECM(M, plot = FALSE, trace = FALSE, include = "none", beta = list(exact = 1), ...)
    list(th = unname(r$model.specific$Thresh), ssr = deviance(r),
         coef = lapply(r$coefficients, function(m) unname(m)))
  }
  list(l1 = one(lag = 1, ngridTh = 400), l2 = one(lag = 2, ngridTh = 400)) })

# ---- unit roots --------------------------------------------------------------
step("hegy", {
  series <- list(ukgas = log(UKgas), air = log(AirPassengers))
  # (without any deterministic term uroot 2.1.3 stops with an error)
  ord <- list()
  for (nm in names(series)) for (m in c("BIC", "AICc")) for (d in list(c(1,0,0), c(1,0,1), c(1,1,1)))
    ord[[paste(nm, m, paste(d, collapse = ""), sep = "_")]] <-
      hegy.test(series[[nm]], deterministic = d, lag.method = m, maxlag = 8, pvalue = "raw")$lag.order
  ord })
step("ursp", {
  r <- list()
  for (y in c("lev", "y1")) for (k in 1:4) for (type in c("tau", "rho")) {
    z <- urca::ur.sp(S[[y]], type = type, pol.deg = k, signif = .05)
    r[[paste(y, k, type, sep = "_")]] <- list(stat = z@teststat, cval = z@cval)
  }
  r })

# ---- structural breaks -------------------------------------------------------
step("fstats", {
  r <- list()
  for (h in c("HC0", "HC1")) for (rng in list(c(.15, .85), c(40, 90), c(77, 77))) {
    from <- if (rng[1] == 40) 40 else rng[1]
    fs <- strucchange::Fstats(y1 ~ y2, data = S, from = rng[1], to = rng[2],
                              vcov. = function(x, ...) sandwich::vcovHC(x, type = h, ...))
    r[[paste(h, rng[1], sep = "_")]] <- list(F = as.numeric(fs$Fstats), bp = fs$breakpoint,
      from = fs$from, to = fs$to)
  }
  r })

# ---- cointegrating regressions -----------------------------------------------
step("cointreg", {
  n <- nrow(S); t <- 1:n; x <- as.matrix(S$y2); y <- S$y1; r <- list()
  dets <- list(n = NULL, c = cbind(rep(1, n)), ct = cbind(1, t), ctt = cbind(1, t, t^2))
  for (k in c("ba", "pa")) for (d in names(dets)) {
    g <- if (d == "n") cointReg::cointRegFM(x = x, y = y, deter = matrix(0, n, 0), kernel = k, bandwidth = 5)
         else cointReg::cointRegFM(x = x, y = y, deter = dets[[d]], kernel = k, bandwidth = 5)
    r[[paste("fm", d, k, sep = "_")]] <- list(b = as.numeric(g$theta), se = as.numeric(g$sd.theta))
  }
  # deterministic terms of the regressors: the published formula with the
  # package's own long-run covariance
  lr <- function(u) cointReg::getLongRunVar(u = u, bandwidth = 5, kernel = "ba", demeaning = FALSE)
  for (d in c("n", "c", "ct", "ctt")) for (xd in c("n", "c", "ct", "ctt")) {
    P <- dets[[d]]; Q <- dets[[xd]]
    xr <- if (is.null(Q)) x else resid(lm(x ~ Q - 1))
    Z <- cbind(x, P)[-1, , drop = FALSE]; yy <- y[-1]
    u <- resid(lm(yy ~ Z - 1)); e <- diff(as.matrix(xr)); w <- cbind(u, e); L <- lr(w)
    O <- L$Omega; De <- L$Delta
    ys <- yy - e %*% solve(O[2, 2], O[2, 1]); adj <- De[1:2, ] ; r[[paste("x", d, xd, sep = "_")]] <-
      list(Omega = O, Delta = De)
    dp <- De[2, 1] - De[2, 2] / O[2, 2] * O[2, 1]
    b <- solve(crossprod(Z), crossprod(Z, ys) - (nrow(Z)) * c(dp, rep(0, ncol(Z) - 1)))
    w2 <- O[1, 1] - O[1, 2]^2 / O[2, 2]
    r[[paste("x", d, xd, sep = "_")]] <- list(b = as.numeric(b),
      se = sqrt(w2 * diag(solve(crossprod(Z)))))
  }
  r })

# ---- spectra ------------------------------------------------------------------
step("spec", {
  X <- ts(cbind(S$y1, S$y2)); r <- list()
  for (o in list(list("none_pad", FALSE, FALSE, .17, .1), list("linear_pad", TRUE, FALSE, .5, 0),
                 list("mean_pad", FALSE, TRUE, .17, .2))) {
    s <- spec.pgram(X, spans = c(3, 5), taper = o[[5]], detrend = o[[2]], demean = o[[3]], pad = o[[4]],
                    fast = FALSE, plot = FALSE)
    r[[o[[1]]]] <- list(freq = s$freq, spec = s$spec, coh = as.numeric(s$coh),
                        phase = as.numeric(s$phase), df = s$df)
  }
  r })

# ---- decomposition, exponential smoothing --------------------------------------
step("stl", {
  y <- log(AirPassengers); r <- list(y = as.numeric(y))
  for (a in 0:1) for (b in 0:1) for (s in 0:1) {
    z <- stats::stl(y, s.window = 9, s.degree = s, t.degree = a, l.degree = b, t.window = 21, l.window = 13,
                    s.jump = 1, t.jump = 1, l.jump = 1, inner = 2, outer = 0)
    r[[paste0("d", s, a, b)]] <- list(seasonal = as.numeric(z$time.series[, 1]), trend = as.numeric(z$time.series[, 2]))
  }
  r })
step("ets_damped", {
  y <- log(AirPassengers)
  z <- forecast::ets(ts(as.numeric(y)), model = "AAN", damped = TRUE, opt.crit = "lik")
  list(par = as.list(z$par), loglik = z$loglik, states = unname(as.matrix(z$states)[1, ])) })

# ---- vector autoregressions with other deterministic terms ----------------------
step("gvar", {
  wts <- read.csv("dec20_ts2_weights.csv"); glob <- read.csv("dec20_ts2_global.csv")
  W <- t(as.matrix(wts[, -1])); colnames(W) <- wts$unit
  dates <- as.character(seq(as.Date("2000-01-01"), by = "month", length.out = 120))
  gd <- data.frame(ID = glob$unit, Time = dates[glob$period], gdp = glob$gdp, inf = glob$inf)
  r <- list()
  for (ty in c("none", "both")) {
    m <- GVARest(data = gd, p = 1, lag.max = NULL, type = ty, ic = "AIC", weight.matrix = W)
    eqs <- lapply(m$gvar, function(unit) lapply(coef(unit), function(tab)
      list(terms = rownames(tab), b = unname(tab[, 1]), se = unname(tab[, 2]))))
    names(eqs) <- NULL; r[[ty]] <- eqs
  }
  r })
step("mfvar", {
  hi <- read.csv("dec20_ts2_high.csv"); lo <- read.csv("dec20_ts2_low.csv")
  n <- nrow(lo); H <- matrix(hi$x[1:(3 * n)], ncol = 3, byrow = TRUE); colnames(H) <- paste0("x_", 1:3)
  Z <- cbind(H, y = lo$y); r <- list()
  for (ty in c("none", "both")) {
    m <- vars::VAR(Z, p = 1, type = ty)
    r[[ty]] <- lapply(coef(m), function(tab) list(terms = rownames(tab), b = unname(tab[, 1]), se = unname(tab[, 2])))
    r[[paste0(ty, "_chol")]] <- list(low_last = unname(t(chol(summary(m)$covres))),
      low_first = unname(t(chol(summary(m)$covres[c(4, 1:3), c(4, 1:3)]))))
  }
  r })

# ---- multivariate volatility checks -----------------------------------------------
step("mch", {
  E <- scale(as.matrix(read.csv("mgarch_data.csv")[, c("r1", "r2", "r3")]), scale = FALSE)
  S0 <- cov(E); sig <- matrix(rep(as.numeric(S0), nrow(E)), nrow(E), byrow = TRUE)
  sapply(c(3, 7), function(m) { txt <- capture.output(MTS::MCHdiag(E, sig, m = m)); txt }, simplify = FALSE) })
# seasonal harmonics of an interrupted series: least squares with Newey-West
step("its", {
  n <- nrow(S); t <- 0:(n - 1); post <- as.numeric(t >= 100); after <- post * (t - 100); r <- list()
  for (h in c(1, 3)) {
    X <- do.call(cbind, lapply(1:h, function(k) cbind(sin(2 * pi * k * t / 12), cos(2 * pi * k * t / 12))))
    m <- lm(S$sta ~ t + post + after + X)
    V <- sandwich::NeweyWest(m, lag = 4, prewhite = FALSE, adjust = FALSE)
    r[[as.character(h)]] <- list(b = unname(coef(m)), se = unname(sqrt(diag(V))))
  }
  r })
save_()
cat("done\n")
