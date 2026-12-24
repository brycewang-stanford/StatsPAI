# Reference values for tests/reference_parity/test_parts_m2_ts_parity.py: the
# options and outputs of time-series functions that earlier rounds left out.
# Reads files committed by other generators, writes parts_m2_ts_R.json. Run in
# this folder; R_LIBS must hold the packages below:
#   Rscript _generate_parts_m2_ts.R
# Where no package reports a quantity it is composed from lm / sandwich / car /
# numDeriv on the same data; those entries are named *_composed.
suppressPackageStartupMessages({
  library(jsonlite); library(numDeriv); library(sandwich); library(car)
  library(ARDL); library(dynlm); library(cointReg); library(forecast)
  library(fracdiff); library(GVARX); library(vars); library(midasr)
  library(nnet); library(hts); library(TSA); library(tsDyn); library(sstvars)
  library(ACDm); library(NTS)
})
quiet <- function(e) { sink(nullfile()); on.exit(sink()); suppressMessages(suppressWarnings(force(e))) }
out <- list(versions = c(list(R = R.version.string), sapply(c("sandwich", "car",
  "ARDL", "cointReg", "forecast", "fracdiff", "GVARX", "vars", "midasr", "nnet",
  "hts", "TSA", "tsDyn", "sstvars", "ACDm", "NTS", "numDeriv"),
  function(p) as.character(packageVersion(p)), simplify = FALSE)))
# Newton steps on Richardson derivatives: the maximum to about 1e-10
newton <- function(f, x, steps = 12) {
  for (i in 1:3) x <- optim(x, f, method = "BFGS", control = list(fnscale = -1, reltol = 1e-15, maxit = 2000,
    parscale = pmax(abs(x), 1e-2)))$par
  for (i in seq_len(steps)) {
    g <- grad(f, x); H <- hessian(f, x); d <- solve(H, g)
    x <- x - d; if (max(abs(d / pmax(abs(x), 1e-3))) < 1e-12) break
  }
  x
}

dm <- read.csv("dynamic_modelling.csv")
nl <- read.csv("nonlinear_ts_data.csv"); g <- function(k) nl[[k]][!is.na(nl[[k]])]

# ---- chow_test(vce=): lm with regime interactions, vcovHC, Wald -------------
D <- as.numeric(seq_len(nrow(dm)) > 100); f <- lm(dm$y ~ dm$x * D)
out$chow <- lapply(c(HC0 = "HC0", HC1 = "HC1"), function(ty) {
  h <- linearHypothesis(f, c("D = 0", "dm$x:D = 0"), vcov. = vcovHC(f, type = ty), test = "F")
  list(F = h$F[2], p = h[["Pr(>F)"]][2], df = c(h$Df[2], h$Res.Df[2]))
})

# ---- ardl: order search (ARDL::auto_ardl), Granger test ---------------------
gr <- data.frame(dg = diff(dm$gdp), x = dm$x[-1], r = dm$ret[-1])
gz <- ts(gr)
for (s in c("BIC", "AIC")) {
  a <- auto_ardl(dg ~ x + r, data = gz, max_order = 3, selection = s, grid = TRUE, start = 4)
  o <- as.matrix(a$top_orders)
  out$ardl[[s]] <- list(best = as.numeric(a$best_order), table = unname(o), names = colnames(o),
    coef = unname(coef(a$best_model)), n = nobs(a$best_model))
}
m <- dynlm(dg ~ L(dg, 1:2) + L(x, 1:2) + L(r, 1), data = gz)
nm <- names(coef(m)); hx <- nm[grepl("L(x", nm, fixed = TRUE)]
out$ardl$granger <- lapply(list(const = NULL, HC1 = vcovHC(m, type = "HC1"),
    NW4 = NeweyWest(m, lag = 4, prewhite = FALSE, adjust = FALSE)), function(V) {
  h <- if (is.null(V)) linearHypothesis(m, hx) else linearHypothesis(m, hx, vcov. = V)
  list(F = h$F[2], p = h[["Pr(>F)"]][2])
})
out$ardl$psi <- c(1, ARMAtoMA(ar = coef(m)[2:3], lag.max = 5))

# ---- cointreg(bandwidth = 'newey-west') -------------------------------------
co <- read.csv("cointreg_data.csv"); X <- as.matrix(co[, c("x1", "x2")])
u <- residuals(lm(co$y ~ X)); v <- cbind(u[-1], diff(X))
out$cointreg <- list(
  bw = as.list(sapply(c(ba = "ba", pa = "pa", qs = "qs"), function(k) getBandwidthNW(v, kernel = k))),
  fm = lapply(c(ba = "ba", pa = "pa", qs = "qs"), function(k) {
    z <- cointRegFM(X, co$y, deter = rep(1, nrow(X)), kernel = k, bandwidth = "nw")
    list(bw = z$bandwidth$number, theta = as.numeric(z$theta), se = as.numeric(z$sd.theta),
         omega = as.numeric(z$omega.u.v)) }))

# ---- cross_spectrum: the bands R draws (plot.type = coherency / phase) ------
xy <- ts(read.csv("ts1_xy.csv"))
bands <- function(ty, ...) {
  s <- spec.pgram(xy, plot = FALSE, ...)
  pdf(NULL); on.exit(dev.off()); dev.control("enable")
  plot(s, plot.type = ty, ci = 0.95); p <- recordPlot()[[1]]
  k <- Filter(function(z) identical(z[[2]][[1]]$name, "C_plotXY"), p)
  lapply(k, function(z) as.numeric(z[[2]][[2]]$y))
}
out$cross <- list(m33 = list(coh = bands("coherency", spans = c(3, 3)), phase = bands("phase", spans = c(3, 3))),
  d5 = list(coh = bands("coherency", kernel = kernel("daniell", 5), taper = 0, fast = FALSE),
            phase = bands("phase", kernel = kernel("daniell", 5), taper = 0, fast = FALSE)))

# ---- ets(boxcox =), accuracy (Theil's U), tsCV(window =) --------------------
fs <- read.csv("forecasting_series.csv")
rd <- function(s) { x <- fs[fs$series == s, ]; ts(x$y, frequency = x$period[1]) }
eb <- function(s, model, lam, ba, damped = FALSE) {
  y <- rd(s); f <- ets(y, model = model, damped = damped, lambda = lam, biasadj = ba,
    opt.crit = "lik"); fc <- forecast(f, h = 8, level = c(80, 95), biasadj = ba)
  list(series = s, model = model, lambda = lam, biasadj = ba, par = as.list(f$par[1:sum(names(f$par) %in%
       c("alpha", "beta", "gamma", "phi"))]), states = unname(as.matrix(f$states)),
    sigma2 = f$sigma2, loglik = f$loglik, fitted = as.numeric(f$fitted), mean = as.numeric(fc$mean),
    lower = unname(as.matrix(fc$lower)), upper = unname(as.matrix(fc$upper)))
}
out$ets_boxcox <- list(eb("level", "ANN", 0, FALSE), eb("level", "ANN", 0.4, TRUE),
  eb("walk", "AAN", 0.5, FALSE), eb("walk", "AAN", 0.5, TRUE), eb("quarterly", "AAA", 0.3, FALSE),
  eb("quarterly", "AAA", 0.3, TRUE))
y <- rd("quarterly"); n <- length(y); tr <- window(y, end = time(y)[n - 8]); te <- window(y, start = time(y)[n - 7])
out$accuracy <- list(
  snaive = as.list(accuracy(snaive(tr, h = 8), te)[2, ]),
  drift = as.list(accuracy(rwf(tr, h = 8, drift = TRUE), te)[2, ]))
fc <- rwf(tr, h = 8, drift = TRUE, level = c(80, 95))
sc <- function(j, a) { l <- fc$lower[, j]; h <- fc$upper[, j]   # Gneiting-Raftery interval score
  mean((h - l) + 2 / a * pmax(l - te, 0) + 2 / a * pmax(te - h, 0)) }
s <- (fc$upper[, 2] - fc$mean) / qnorm(.975)
crps <- function(y, mu, s) integrate(function(z) (pnorm(z, mu, s) - (z >= y))^2, mu - 12 * s, y, rel.tol = 1e-12)$value +
  integrate(function(z) (pnorm(z, mu, s) - 1)^2, y, mu + 12 * s, rel.tol = 1e-12)$value
out$accuracy$interval_composed <- list(w80 = sc(1, .2), w95 = sc(2, .05),
  crps = mean(mapply(crps, as.numeric(te), as.numeric(fc$mean), as.numeric(s))))
ar1 <- function(x, h) { x <- as.numeric(x); f <- coef(lm(x[-1] ~ x[-length(x)])); p <- numeric(h); l <- tail(x, 1)
  for (i in 1:h) { l <- f[[1]] + f[[2]] * l; p[i] <- l }; structure(list(mean = ts(p)), class = "forecast") }
w <- rd("walk")
out$tscv <- list(
  drift_w20 = unname(as.matrix(tsCV(w, rwf, drift = TRUE, h = 3, window = 20))),
  mean_w20 = unname(as.matrix(tsCV(w, meanf, h = 2, window = 20))),
  snaive_w12 = unname(as.matrix(tsCV(y, snaive, h = 4, window = 12))),
  ar1_w25 = unname(as.matrix(tsCV(w, ar1, h = 2, window = 25))),
  ar1 = unname(as.matrix(tsCV(w, ar1, h = 2, initial = 9))))

# ---- gph(m =) ---------------------------------------------------------------
fd <- read.csv("ts1_fd.csv"); N <- length(fd$y)
out$gph <- lapply(c(20, 37, 61), function(k) { r <- fdGPH(fd$y, bandw.exp = log(k + 0.5) / log(N))
  list(m = k, d = r$d, sd_as = r$sd.as, sd_reg = r$sd.reg) })

# ---- gvar: responses, decomposition, forecasts, weak exogeneity ------------
glob <- read.csv("dec20_ts2_global.csv"); wts <- read.csv("dec20_ts2_weights.csv")
W <- t(as.matrix(wts[, -1])); colnames(W) <- wts$unit
dates <- as.character(seq(as.Date("2000-01-01"), by = "month", length.out = 120))
gd <- data.frame(ID = glob$unit, Time = dates[glob$period], gdp = glob$gdp, inf = glob$inf)
s2 <- quiet(GVAR_GF(data = gd, p = 2, type = "const", ic = "AIC", weight.matrix = W))
e2 <- quiet(GVARest(data = gd, p = 2, lag.max = NULL, type = "const", ic = "AIC", weight.matrix = W))
G0 <- t(s2$G0); F1 <- solve(G0, t(s2$G1)); F2 <- solve(G0, t(s2$G2)); K <- nrow(G0)
U <- as.matrix(s2$RESID); S <- crossprod(U) / nrow(U); Gi <- solve(G0); Om <- Gi %*% S %*% t(Gi)
C <- list(diag(K), F1); for (h in 2:8) C[[h + 1]] <- F1 %*% C[[h]] + F2 %*% C[[h - 1]]
girf <- sapply(C, function(A) A %*% Gi %*% S[, 1] / sqrt(S[1, 1]))
girf_global <- sapply(C, function(A) A %*% Om[, 1] / sqrt(Om[1, 1]))
num <- Reduce(`+`, lapply(C[1:8], function(A) (A %*% Gi %*% S)^2)) %*% diag(1 / diag(S))
den <- Reduce(`+`, lapply(C[1:8], function(A) diag(A %*% Om %*% t(A))))
cn <- unlist(lapply(e2$gvar, function(unit) sapply(coef(unit), function(tab) tab["const", 1])))
xs <- as.numeric(t(as.matrix(sapply(split(gd, gd$ID), function(q) as.matrix(q[, 3:4])[119:120, ]))))
gx <- do.call(cbind, lapply(split(gd, gd$ID), function(q) as.matrix(q[, 3:4])))
p1 <- gx[120, ]; p2 <- gx[119, ]; fcs <- NULL
for (h in 1:6) { nw <- Gi %*% cn + F1 %*% p1 + F2 %*% p2; fcs <- cbind(fcs, nw); p2 <- p1; p1 <- nw }
mse <- sapply(1:6, function(h) diag(Reduce(`+`, lapply(C[1:h], function(A) A %*% Om %*% t(A)))))
we <- list()                       # each foreign variable on lags of itself and of the unit
uu <- wts$unit; Wr <- as.matrix(wts[, -1]); rownames(Wr) <- uu
one <- function(v) sapply(split(glob[[v]], glob$unit), identity)
for (i in seq_along(uu)) { st <- sapply(c("gdp", "inf"), function(v) one(v)[, colnames(Wr)] %*% Wr[i, ])
  ow <- sapply(c("gdp", "inf"), function(v) one(v)[, uu[i]]); T <- 120
  for (j in 1:2) { q <- data.frame(y = st[3:T, j], s1 = st[2:(T-1), ], s2 = st[1:(T-2), ], x1 = ow[2:(T-1), ], x2 = ow[1:(T-2), ])
    f <- lm(y ~ ., q); h <- linearHypothesis(f, grep("^x", names(coef(f)), value = TRUE))
    we[[length(we) + 1]] <- list(unit = uu[i], variable = c("gdp*", "inf*")[j], F = h$F[2], p = h[["Pr(>F)"]][2]) } }
out$gvar_composed <- list(names = colnames(U), girf = unname(girf), girf_global = unname(girf_global),
  gfevd = unname(num / den), forecast = unname(fcs), se = unname(sqrt(mse)), weak = we)

# ---- mfvar: dates (calendar quarters) and responses -------------------------
hi <- read.csv("dec20_ts2_high.csv"); lo <- read.csv("dec20_ts2_low.csv")
xm <- matrix(hi$x, ncol = 3, byrow = TRUE); colnames(xm) <- c("x_1", "x_2", "x_3")
vv <- vars::VAR(cbind(xm, y = lo$y), p = 2, type = "const")
ir <- function(o) lapply(irf(vv, impulse = c("x_2", "y"), n.ahead = 6, ortho = o, boot = FALSE)$irf, unname)
out$mfvar <- list(ortho = ir(TRUE), plain = ir(FALSE))
# months March 1990 onwards against quarters: R's own calendar puts each month
# in its quarter; quarters without three months are dropped at the ends
md <- seq(as.Date("1990-03-01"), by = "month", length.out = 400); qk <- paste(format(md, "%Y"), quarters(md))
tb <- table(qk); ok <- sort(names(tb)[tb == 3]); qd <- seq(as.Date("1990-01-01"), by = "quarter", length.out = 130)
ql <- paste(format(qd, "%Y"), quarters(qd)); use <- intersect(ql, ok)
xs3 <- t(sapply(use, function(q) hi$x[1:400][qk == q])); colnames(xs3) <- colnames(xm)
vd <- vars::VAR(cbind(xs3, y = lo$y[1:130][ql %in% use]), p = 1, type = "const")
out$mfvar$dated <- list(n = length(use), first = use[1], last = tail(use, 1),
  coef = unname(t(sapply(vd$varresult, coef))), terms = names(coef(vd$varresult[[1]])))

# ---- midas: a plain regressor, and no intercept -----------------------------
xh <- hi$x; y1 <- lo$y; z1 <- lo$w
mr <- function(fo, st) { m <- midas_r(fo, start = st, weight_gradients = list(nealmon = nealmon_gradient),
    Ofunction = "optim", method = "BFGS", control = list(reltol = 1e-15, maxit = 10000))
  list(names = names(coef(m)), coef = unname(coef(m)), se = unname(sqrt(diag(vcov(m)))), ssr = sum(residuals(m)^2)) }
out$midas <- list(exog = mr(y1 ~ z1 + mls(xh, 0:11, 3, nealmon), list(xh = c(1, 0, 0))),
  noint = mr(y1 ~ mls(xh, 0:11, 3, nealmon) - 1, list(xh = c(1, 0, 0))),
  both = mr(y1 ~ z1 + mls(xh, 0:11, 3, nealmon) - 1, list(xh = c(1, 0, 0))))

# ---- nnar(combine = 'mean'): mean of nnet predictions at fixed weights ------
E <- embed(g("tar"), 3); c0 <- mean(g("tar")); s0 <- sd(g("tar")); Es <- (E - c0) / s0
set.seed(7); nets <- lapply(1:4, function(i) nnet(Es[, 2:3], Es[, 1], size = 2, linout = TRUE,
  decay = .1, trace = FALSE, maxit = 60))
pm <- rowMeans(sapply(nets, function(f) predict(f, Es[1:6, 2:3])))
out$nnar <- list(center = c0, spread = s0, weights = unname(sapply(nets, function(f) f$wts)),
  mean_prediction = c0 + s0 * pm, X = unname(E[1:6, 2:3]))

# ---- reconcile: bottom-up, top-down, middle-out, standard deviations --------
S <- as.matrix(read.csv("forecasting_hts_S.csv", header = FALSE)); B <- as.matrix(read.csv("forecasting_hts_base.csv", header = FALSE))
R <- as.matrix(read.csv("forecasting_hts_res.csv", header = FALSE)); dimnames(S) <- dimnames(B) <- dimnames(R) <- NULL
# hts::forecast.gts reconciles forecasts it makes itself; with fmethod = "rw"
# they are the last observed values and drifts, which the test can form
set.seed(20261224); T <- 40; nb <- ncol(S)
bt <- sapply(1:nb, function(j) round(20 + 3 * j + cumsum(rnorm(T)), 3)); nodes <- list(3, c(2, 2, 3))
hh <- hts(ts(bt), nodes = nodes)
rf <- function(...) unname(as.matrix(aggts(forecast(hh, h = 3, fmethod = "rw", ...))))
out$reconcile <- list(bottom = bt, S = unname(as.matrix(smatrix(hh))), base = unname(as.matrix(allts(hh))[T, ]),
  bu = rf(method = "bu"), tdgsa = rf(method = "tdgsa"), tdgsf = rf(method = "tdgsf"),
  tdfp = rf(method = "tdfp"), mo = rf(method = "mo", level = 1))
dg <- function(W, sd) { P <- solve(t(S) %*% solve(W, S), t(solve(W, S))); C <- cov2cor(W)
  Wh <- diag(sd) %*% C %*% diag(sd); sqrt(diag(S %*% P %*% Wh %*% t(S %*% P))) }
W0 <- crossprod(R) / nrow(R); xs0 <- sweep(R, 2, sqrt(diag(W0)), "/"); n0 <- nrow(R); co0 <- cov2cor(W0)
vc <- (crossprod(xs0^2) - crossprod(xs0)^2 / n0) / (n0 * (n0 - 1)); diag(vc) <- 0; ap <- co0^2; diag(ap) <- 0
lam <- min(1, max(0, sum(vc) / sum(ap)))   # Schafer-Strimmer intensity
out$reconcile_sd_composed <- list(sd = seq(1, 2, length.out = nrow(S)), lambda = lam,
  ols = dg(diag(nrow(S)), seq(1, 2, length.out = nrow(S))),
  wls_var = dg(diag(diag(W0)), seq(1, 2, length.out = nrow(S))),
  mint_shrink = dg(lam * diag(diag(W0)) + (1 - lam) * W0, seq(1, 2, length.out = nrow(S))))

# ---- reg_var_errors: standard errors from numDeriv's Hessian ----------------
mt <- read.csv("mts_varma_data.csv"); Z <- as.matrix(mt[, c("w1", "w2")]); XX <- cbind(1, mt$x1, mt$x2); T <- nrow(Z)
ll <- function(th) { U <- Z - XX %*% t(matrix(th[1:6], 2, byrow = TRUE)); A <- matrix(th[7:14], 2, byrow = TRUE)
  a <- U[3:T, ] - cbind(U[2:(T - 1), ], U[1:(T - 2), ]) %*% t(A); n <- T - 2
  -n / 2 * (2 * log(2 * pi) + 2 + log(det(crossprod(a) / n))) }
b0 <- c(t(coef(lm(Z ~ XX - 1)))); U0 <- residuals(lm(Z ~ XX - 1))
a0 <- c(coef(lm(U0[3:T, ] ~ cbind(U0[2:(T - 1), ], U0[1:(T - 2), ]) - 1)))
b0 <- c(coef(lm(Z ~ XX - 1)))      # equation by equation
th <- newton(ll, c(b0, a0))
out$reg_var_errors_composed <- list(par = th, loglik = ll(th), se = sqrt(diag(solve(-hessian(ll, th)))))

# ---- star_test: the nested sequence and the LM form -------------------------
y <- g("star"); e <- embed(y, 3); y0 <- e[, 1]; l1 <- e[, 2]; l2 <- e[, 3]; z <- l1
m0 <- lm(y0 ~ l1 + l2); m1 <- update(m0, . ~ . + I(l1 * z) + I(l2 * z))
m2 <- update(m1, . ~ . + I(l1 * z^2) + I(l2 * z^2)); m3 <- update(m2, . ~ . + I(l1 * z^3) + I(l2 * z^3))
a <- anova(m0, m1, m2, m3); ss <- a$RSS; n <- length(y0)
p <- function(a, b) anova(a, b)[["Pr(>F)"]][2]
out$star <- list(H04 = p(m2, m3), H03 = p(m1, m2), H02 = p(m0, m1),
  LM = n * summary(lm(residuals(m0) ~ model.matrix(m3) - 1))$r.squared)

# ---- stvar: responses with the regime held fixed (sstvars::linear_IRF) ------
Y <- cbind(g("sv_a"), g("sv_b")); pp <- fromJSON("nonlinear_ts_stvar_start.json")
sm <- STVAR(data = Y, p = 1, M = 2, params = pp, weight_function = "logistic", weightfun_pars = c(2, 1),
            cond_dist = "Gaussian", identification = "recursive", calc_std_errors = FALSE)
li <- function(r) quiet(linear_IRF(sm, N = 8, regime = r, which_cumulative = numeric(0), scale = NULL, ci = NULL, bootstrap_reps = 1))
out$stvar <- lapply(1:2, function(r) aperm(li(r)$point_est, c(3, 1, 2)))

# ---- tar: standard errors by regime, skeleton, a path on given shocks -------
t1 <- quiet(TSA::tar(g("tar"), 4, 4, 2, a = .1, b = .9, method = "MAIC"))
lagm <- embed(g("tar"), 5); zt <- lagm[, 3]; lo1 <- zt <= t1$thd
fr <- function(keep, p) { X <- lagm[keep, 1 + seq_len(p), drop = FALSE]; summary(lm(lagm[keep, 1] ~ X))$coefficients }
f1 <- fr(lo1, t1$p1); f2 <- fr(!lo1, t1$p2)
out$tar <- list(thd = t1$thd, p1 = t1$p1, p2 = t1$p2, b1 = unname(f1[, 1]), se1 = unname(f1[, 2]),
  b2 = unname(f2[, 1]), se2 = unname(f2[, 2]), qr1 = unname(t1$qr1$coefficients), qr2 = unname(t1$qr2$coefficients),
  skeleton = as.numeric(quiet(tar.skeleton(t1, n = 60, ntransient = 0, xstart = c(.5, -.4, .3, .2), plot = FALSE))))

# ---- tvar(threshold_var =) ---------------------------------------------------
tv <- read.csv("ts3_closure_tvar.csv"); ext <- read.csv("ts3_closure_ts.csv")
th <- as.numeric(filter(tv[, 1] - tv[, 2], rep(1 / 3, 3), sides = 1)); th[1:2] <- th[3]
m <- TVAR(tv[, c("y1", "y2")], lag = 1, nthresh = 1, thDelay = 1, trim = .15, thVar = th, plot = FALSE, trace = FALSE)
out$tvar <- list(z = th, threshold = as.numeric(m$model.specific$Thresh), ssr = sum(residuals(m)^2),
  Bdown = unname(coef(m)$Bdown), Bup = unname(coef(m)$Bup), nobs = as.numeric(m$model.specific$nobs), t = m$t)

# ---- tvecm with an estimated cointegrating coefficient ----------------------
Y <- cbind(a = g("tv_a"), b = g("tv_b"))
tb <- function(...) { m <- quiet(TVECM(Y, lag = 1, nthresh = 1, plot = FALSE, trace = FALSE, ...))
  list(ssr = deviance(m), beta = -as.numeric(m$model.specific$coint[2, 1]), th = as.numeric(getTh(m)),
       coef = lapply(coef(m), unname)) }
out$tvecm <- list(all = tb(trim = .1, ngridBeta = 60, ngridTh = 400),
                  ect = tb(trim = .1, ngridBeta = 60, ngridTh = 400, common = "only_ECT"))

# ---- acm: standard errors from numDeriv's Hessian ---------------------------
yy <- g("acm_nb"); n <- length(yy)
rec <- function(th) { lam <- numeric(n); lam[1] <- mean(yy)
  for (t in 2:n) lam[t] <- th[1] + th[2] * yy[t - 1] + th[3] * lam[t - 1]; lam[-1] }
llp <- function(th) sum(dpois(yy[-1], rec(th), log = TRUE))
lln <- function(th) sum(dnbinom(yy[-1], size = th[4], mu = rec(th), log = TRUE))
acm <- function(f, x) { x <- newton(f, x); list(par = x, loglik = f(x), se = sqrt(diag(solve(-hessian(f, x))))) }
tx <- capture.output(a1 <- ACMx(yy, order = c(1, 1), cond.dist = "po"))
out$acm <- list(poisson = acm(llp, unname(a1$estimates)), negbin = acm(lln, c(.4, .3, .5, 3)),
  nts_poisson = lapply(grep("^(omega|alpha|gamma)", tx, value = TRUE), function(s)
    as.numeric(regmatches(s, gregexpr("[0-9.]+(e[-+]?[0-9]+)?", s))[[1]][1:2])))

# ---- acd: sandwich standard errors, ACDm's own 'robustSE', other densities --
du <- read.csv("ts1_dur.csv")$x; n <- length(du)
psi <- function(th) { p <- numeric(n); p[1] <- mean(du)
  for (t in 2:n) p[t] <- th[1] + th[2] * du[t - 1] + th[3] * p[t - 1]; p }
# analytic scores (T x K); th = omega, alpha, beta, Weibull shape (1 = exponential)
sco <- function(th) { p <- psi(th); k <- if (length(th) > 3) th[4] else 1; d <- matrix(0, n, 3)
  for (t in 2:n) d[t, ] <- c(1, du[t - 1], p[t - 1]) + th[3] * d[t - 1, ]
  u <- du / p; lc <- lgamma(1 + 1 / k); dlc <- -digamma(1 + 1 / k) / k^2; w <- (exp(lc) * u)^k
  J <- k * (w - 1) / p * d
  if (length(th) > 3) J <- cbind(J, 1 / k + lc + k * dlc + log(u) - w * (lc + log(u) + k * dlc)); J }
lla <- function(th) { p <- psi(th); k <- if (length(th) > 3) th[4] else 1
  sum(dweibull(du / p, k, 1 / gamma(1 + 1 / k), log = TRUE) - log(p)) }
ac <- function(d, x) { for (i in 1:12) x <- x - solve(jacobian(function(t) colSums(sco(t)), x), colSums(sco(x)))
  H <- solve(-jacobian(function(t) colSums(sco(t)), x)); B <- crossprod(sco(x))
  fit <- quiet(acdFit(du, model = "ACD", dist = d, order = c(1, 1), startPara = x, output = FALSE))
  list(par = x, loglik = lla(x), se = sqrt(diag(H)), opg = sqrt(diag(solve(B))), robust = sqrt(diag(H %*% B %*% H)),
       acdm_coef = unname(c(fit$mPara, fit$dPara)), acdm_se = unname(fit$parameterInference$SE),
       acdm_robust = unname(fit$parameterInference$robustSE)) }
s0 <- quiet(acdFit(du, model = "ACD", dist = "exponential", order = c(1, 1), output = FALSE))$mPara
out$acd <- list(exponential = ac("exponential", unname(s0)), weibull = ac("weibull", c(unname(s0), .8)))
gg <- quiet(acdFit(du, model = "ACD", dist = "gengamma", order = c(1, 1), output = FALSE))
out$acd$gengamma <- list(coef = unname(c(gg$mPara, gg$dPara)), names = names(c(gg$mPara, gg$dPara)),
  loglik = unname(gg$goodnessOfFit$value[1]))
write_json(out, "parts_m2_ts_R.json", digits = NA, auto_unbox = TRUE, matrix = "rowmajor", null = "null")
