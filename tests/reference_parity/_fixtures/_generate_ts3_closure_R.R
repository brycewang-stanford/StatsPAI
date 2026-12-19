# Reference values for tests/reference_parity/test_ts3_closure_parity.py.
#
#   R_LIBS=~/.statspai-rlib-pc-ts3 \
#     Rscript tests/reference_parity/_fixtures/_generate_ts3_closure_R.R
#
# Reads the ts3_closure_* files written by _generate_ts3_closure_data.py (and
# forecasting_series.csv of the forecasting fixture) and writes ts3_closure_R.json next to them (digits = 17).
#
# Packages, all run as black boxes through their documented interfaces:
#   urca (ca.po, ur.df, ur.ers, ur.pp, ur.kpss), tseries (po.test),
#   tsDyn (TVAR, TVAR.LRtest), hts (hts, gts, aggts, smatrix),
#   forecast (seasonaldummy, tslm, BoxCox.lambda and its criterion guer.cv),
#   TSA (tar.sim), KFAS (KFS),
#   controlcompR (ctrl_dare, ctrl_kalman; r-universe adamrsophie).
suppressMessages({
  library(jsonlite); library(urca); library(tseries); library(tsDyn)
  library(hts); library(forecast); library(TSA); library(KFAS)
  library(controlcompR)
})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0 || here == "") here <- "tests/reference_parity/_fixtures"
f <- function(n) file.path(here, n)
ver <- function(p) as.character(packageVersion(p))
out <- list(versions = list(
  R = R.version.string, urca = ver("urca"), tseries = ver("tseries"),
  tsDyn = ver("tsDyn"), hts = ver("hts"), forecast = ver("forecast"),
  TSA = ver("TSA"), KFAS = ver("KFAS"), controlcompR = ver("controlcompR")))

# ---- Phillips-Ouliaris -------------------------------------------------
z <- as.matrix(read.csv(f("ts3_closure_coint.csv")))
po <- list()
for (dm in c("none", "constant", "trend")) for (lg in c("short", "long"))
  for (ty in c("Pu", "Pz")) {
    r <- ca.po(z, demean = dm, lag = lg, type = ty)
    po[[paste(dm, lg, ty, sep = ".")]] <- list(
      statistic = as.numeric(r@teststat), cval = as.numeric(r@cval))
  }
zc <- scale(z, scale = FALSE)
po[["constant.short.Pz.demeaned"]] <- list(
  statistic = as.numeric(ca.po(zc, demean = "constant", type = "Pz")@teststat))
tt <- seq_len(nrow(z))
zd <- apply(z, 2, function(v) residuals(lm(v ~ tt)))
po[["trend.short.Pz.detrended"]] <- list(
  statistic = as.numeric(ca.po(zd, demean = "trend", type = "Pz")@teststat))
r2 <- ca.po(z[, 1:2], demean = "constant", type = "Pu")
po[["constant.short.Pu.two"]] <- list(
  statistic = as.numeric(r2@teststat), cval = as.numeric(r2@cval))
za <- list()
for (dm in c(TRUE, FALSE)) for (ls in c(TRUE, FALSE)) {
  r <- suppressWarnings(po.test(z, demean = dm, lshort = ls))
  za[[paste(if (dm) "c" else "n", if (ls) "short" else "long", sep = ".")]] <-
    list(statistic = as.numeric(r$statistic), lag = as.numeric(r$parameter),
         pvalue = as.numeric(r$p.value))
}
r <- suppressWarnings(po.test(z[, 1:2]))
za[["c.short.two"]] <- list(statistic = as.numeric(r$statistic),
                            lag = as.numeric(r$parameter),
                            pvalue = as.numeric(r$p.value))
out$phillips_ouliaris <- list(urca = po, tseries = za)

# ---- threshold VAR -----------------------------------------------------
d <- read.csv(f("ts3_closure_tvar.csv"))
tv <- function(lag, thDelay, trim, include = "const") {
  m <- TVAR(d, lag = lag, nthresh = 1, thDelay = thDelay, trim = trim,
            mTh = 1, include = include, plot = FALSE, trace = FALSE)
  set.seed(1)
  lr <- if (include == "const") suppressWarnings(TVAR.LRtest(
    d, lag = lag, mTh = 1, thDelay = thDelay, nboot = 2, trim = trim,
    test = "1vs", plot = FALSE, trace = FALSE))$LRtest.val[["1vs2"]] else NA
  list(threshold = as.numeric(m$model.specific$Thresh),
       ssr = sum(residuals(m)^2), aic = AIC(m), bic = BIC(m),
       loglik = as.numeric(logLik(m)),
       n_low = as.numeric(m$model.specific$nobs[1]) * m$t,
       nobs = as.numeric(m$model.specific$nobs), t = m$t,
       Bdown = unname(coef(m)$Bdown), Bup = unname(coef(m)$Bup),
       colnames = colnames(coef(m)$Bdown), lr = lr)
}
out$tvar <- list(l2_d1 = tv(2, 1, 0.15), l2_d2 = tv(2, 2, 0.15),
                 l1_d1_trim10 = tv(1, 1, 0.10),
                 l2_d1_none = tv(2, 1, 0.15, include = "none"))

# ---- hierarchy ---------------------------------------------------------
h <- read.csv(f("ts3_closure_hier.csv"))
h$id <- paste(h$state, h$region, h$purpose, sep = "/")
ids <- unique(h$id)
bts <- sapply(ids, function(i) h$y[h$id == i][order(h$t[h$id == i])])
colnames(bts) <- ids
y <- ts(bts)
# Total -> 2 states -> regions (2, 1) -> purposes (2, 2, 2)
hh <- hts(y, nodes = list(2, c(2, 1), c(2, 2, 2)))
key <- do.call(rbind, strsplit(ids, "/"))
grp <- rbind(state = key[, 1], purpose = key[, 3],
             state_purpose = paste(key[, 1], key[, 3]))
gg <- gts(y, groups = grp)
out$hierarchy <- list(
  bottom = ids,
  hts = list(Y = unname(as.matrix(aggts(hh))), S = unname(as.matrix(smatrix(hh)))),
  gts = list(Y = unname(as.matrix(aggts(gg))), S = unname(as.matrix(smatrix(gg)))))

# ---- seasonal dummies --------------------------------------------------
sd <- list()
x4 <- ts(seq_len(22), frequency = 4)                 # starts in season 1
sd$q22 <- unname(seasonaldummy(x4))
sd$q22_h6 <- unname(seasonaldummy(x4, h = 6))
x12 <- ts(seq_len(40), frequency = 12, start = c(2001, 5))  # starts in season 5
sd$m40_start5 <- unname(seasonaldummy(x12))
sd$m40_start5_h14 <- unname(seasonaldummy(x12, h = 14))
x7 <- ts(seq_len(30), frequency = 7)
# the season factor tslm builds, through R's treatment contrasts
sd$w30_tslm <- unname(model.matrix(~ season, data = tslm(x7 ~ season)$data)[, -1])
sd$m40_start5_tslm <- unname(model.matrix(~ season, data = tslm(x12 ~ season)$data)[, -1])
out$seasonal_dummies <- sd

# ---- threshold AR simulation -------------------------------------------
e <- read.csv(f("ts3_closure_tar_shocks.csv"))$e
# tar.sim puts xstart in positions 1..p and draws position p + i with e[p + i]:
# the first p shocks are never used and ntransient + n + p of them are needed.
out$tar_simulate <- list(
  ar1 = as.numeric(tar.sim(ntransient = 200, n = 499, Phi1 = c(0, 0.5),
    Phi2 = c(0, -1.8), p = 1, d = 1, thd = -1, sigma1 = 1, sigma2 = 2,
    xstart = 0, e = e)$y),
  ar2_d2 = as.numeric(tar.sim(ntransient = 0, n = 698, Phi1 = c(0.5, 0.4, -0.3),
    Phi2 = c(-0.2, -0.5, 0.2), p = 2, d = 2, thd = 0.3, sigma1 = 0.7,
    sigma2 = 1.5, xstart = c(0.2, -0.1), e = e)$y))

# ---- Riccati equation --------------------------------------------------
P <- fromJSON(f("ts3_closure_riccati.json"))
m <- function(x) if (is.matrix(x)) x else matrix(x, 1, 1)
ric <- list()
for (k in c("integrator", "unstable3", "cross3")) {
  p <- P[[k]]
  r <- ctrl_dare(m(p$A), m(p$B), m(p$Q), m(p$R), if (is.null(p$S)) NULL else m(p$S))
  ric[[k]] <- list(X = r$P, gain = r$K, poles_mod = sort(Mod(r$poles), decreasing = TRUE),
                   residual = r$residual)
}
out$dare <- ric
kal <- list()
for (k in c("kalman3", "kalman_level")) {
  p <- P[[k]]
  Fm <- m(p$F); G <- m(p$G); Q <- m(p$Q); R <- m(p$R)
  n <- nrow(Fm); q <- nrow(G)
  ck <- ctrl_kalman(ctrl_ss(Fm, matrix(0, n, 1), G, matrix(0, q, 1), dt = 1), Qn = Q, Rn = R)
  # KFAS: the covariance recursion of a filter with constant matrices, run
  # for 400 dates from a proper start (the covariances do not depend on y)
  yy <- matrix(0, 400, q)
  mod <- SSModel(yy ~ -1 + SSMcustom(Z = G, T = Fm, R = diag(n), Q = Q,
                                     a1 = rep(0, n), P1 = diag(n)), H = R)
  kf <- KFS(mod, filtering = "state", smoothing = "none")
  kal[[k]] <- list(
    controlcompR = list(predicted_cov = ck$P, filtered_cov = ck$Z, gain = ck$M,
                        prediction_gain = ck$L,
                        poles_mod = sort(Mod(ck$poles), decreasing = TRUE)),
    KFAS = list(predicted_cov = kf$P[, , 401], filtered_cov = kf$Ptt[, , 400],
                innovations_cov = kf$F[, 400],
                step = max(abs(kf$P[, , 401] - kf$P[, , 400]))))
}
out$kalman_steady_state <- kal

# ---- unit-root tests ---------------------------------------------------
ts_ <- read.csv(f("ts3_closure_ts.csv"))
ur <- list()
for (v in c("walk", "stat")) {
  x <- ts_[[v]]
  u <- list()
  for (ty in c("none", "drift", "trend")) for (k in c(0, 2))
    u[[paste("adf", ty, k, sep = ".")]] <-
      as.numeric(ur.df(x, type = ty, lags = k)@teststat[1])
  for (mo in c("constant", "trend")) for (k in c(1, 3)) {
    u[[paste("dfgls", mo, k, sep = ".")]] <-
      as.numeric(ur.ers(x, type = "DF-GLS", model = mo, lag.max = k)@teststat)
    # the P-test picks its lag by BIC over 1..lag.max
    r <- ur.ers(x, type = "P-test", model = mo, lag.max = k)
    u[[paste("ers", mo, k, sep = ".")]] <- list(
      statistic = as.numeric(r@teststat), cval = as.numeric(r@cval))
  }
  # Phillips-Perron: tseries::pp.test (constant and trend). urca::ur.pp is
  # left out: at use.lag = 0 it does not return the Dickey-Fuller statistics
  # (see the test module).
  for (ty in c("Z(alpha)", "Z(t_alpha)")) for (ls in c(TRUE, FALSE)) {
    r <- suppressWarnings(pp.test(x, type = ty, lshort = ls))
    u[[paste("pp_tseries", if (ty == "Z(alpha)") "alpha" else "t",
             if (ls) "short" else "long", sep = ".")]] <- list(
      statistic = as.numeric(r$statistic), lag = as.numeric(r$parameter))
  }
  for (ty in c("mu", "tau")) for (k in c(0, 4))
    u[[paste("kpss", ty, k, sep = ".")]] <-
      as.numeric(ur.kpss(x, type = ty, use.lag = k)@teststat)
  r <- suppressWarnings(kpss.test(x, null = "Level", lshort = TRUE))
  u[["kpss_tseries.level"]] <- list(statistic = as.numeric(r$statistic),
                                    lag = as.numeric(r$parameter))
  r <- suppressWarnings(kpss.test(x, null = "Trend", lshort = TRUE))
  u[["kpss_tseries.trend"]] <- list(statistic = as.numeric(r$statistic),
                                    lag = as.numeric(r$parameter))
  ur[[v]] <- u
}
out$unitroot <- ur

# ---- Guerrero's Box-Cox parameter --------------------------------------
# BoxCox.lambda() minimises forecast's criterion (guer.cv) with optimize() at
# its default tolerance, about 1.2e-4. The same criterion minimised to 1e-12
# is the number the method defines; the series are those of the forecasting
# fixture (forecasting_series.csv).
fs <- read.csv(f("forecasting_series.csv"))
bc <- list()
for (n in c("quarterly", "monthly", "level")) {
  x <- fs[fs$series == n, ]
  yy <- ts(x$y, frequency = x$period[1])
  o <- optimize(forecast:::guer.cv, c(-1, 2), x = yy, nonseasonal.length = 2, tol = 1e-12)
  o01 <- optimize(forecast:::guer.cv, c(0, 1), x = yy, nonseasonal.length = 2, tol = 1e-12)
  bc[[n]] <- list(default = BoxCox.lambda(yy), tight = o$minimum,
                  objective = o$objective, tight_0_1 = o01$minimum)
}
out$boxcox_lambda <- bc

writeLines(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE,
                  na = "null"), f("ts3_closure_R.json"))
cat("wrote", f("ts3_closure_R.json"), "\n")
