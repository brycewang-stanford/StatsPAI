# R reference numbers for time-series functions whose other reference is
# Stata: mFilter, KFAS, depmixS4 (forward recursion), hwwntest, EventStudy, glm.
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_side_s4_ts.R
# Reads committed csv files only; writes side_s4_ts_R.csv (17 digits).
suppressMessages({
  library(mFilter); library(KFAS); library(depmixS4); library(hwwntest)
  library(MSwM); library(EventStudy); library(numDeriv)
})
fx <- "tests/reference_parity/_fixtures/"
keys <- character(0); vals <- character(0)
put <- function(k, v) {
  v <- as.numeric(unlist(v))
  if (length(v) > 1) k <- paste0(k, "[", seq_along(v) - 1, "]")
  keys <<- c(keys, k); vals <<- c(vals, sprintf("%.17g", v))
}
# maximise f: Nelder-Mead, BFGS, then Newton steps with a Richardson Hessian
maximise <- function(f, start) {
  g <- function(p) -f(p)
  o <- optim(start, g, control = list(maxit = 20000, reltol = 1e-14))
  o <- optim(o$par, g, method = "BFGS", control = list(maxit = 1000, reltol = 1e-15))
  p <- o$par
  for (i in 1:5) p <- p - solve(hessian(g, p), grad(g, p))
  p
}

## tsfilter ---------------------------------------------------------------
y <- read.csv(paste0(fx, "tsfilter.csv"))$y
filt <- function(k, m) { put(paste0("tsf.", k, ".c"), m$cycle); put(paste0("tsf.", k, ".t"), m$trend) }
filt("hp1600", hpfilter(y, freq = 1600, type = "lambda"))
filt("hp100", hpfilter(y, freq = 6.25, type = "lambda"))
filt("bk", bkfilter(y, pl = 6, pu = 32, nfix = 12))
filt("bk_2_8_3", bkfilter(y, pl = 2, pu = 8, nfix = 3))
filt("cf", cffilter(y, pl = 6, pu = 32, root = TRUE, drift = FALSE))
filt("cf_drift", cffilter(y, pl = 6, pu = 32, root = TRUE, drift = TRUE))
filt("cf_st", cffilter(y, pl = 6, pu = 32, root = FALSE, drift = FALSE))
# mFilter's second-order Butterworth cycle of a straight line is not zero, so
# the filter does not remove n differences; Pollock's (2000) formula instead,
# with Q the n-th differences and Lam the autocovariances of (1 + L)^n:
# cycle = lambda Q' (Lam + lambda QQ')^-1 Q y
put("tsf.bw_line", bwfilter(1:150, freq = 32, nfix = 2)$cycle[1:3])
pollock <- function(y, freq, n) {
  N <- length(y); lam <- 1 / tan(pi / freq)^(2 * n)
  Q <- diff(diag(N), differences = n)
  a <- c(choose(2 * n, n - 0:n), rep(0, N - 2 * n - 1))
  cy <- lam * drop(t(Q) %*% solve(toeplitz(a) + lam * Q %*% t(Q), Q %*% y))
  list(cycle = cy, trend = y - cy)
}
filt("bw", pollock(y, 32, 2)); filt("bw_o4", pollock(y, 12, 4))

## ucm: KFAS likelihood with exact diffuse states --------------------------
ts3 <- read.csv(paste0(fx, "ts3_closure_ts.csv"))
llik <- function(y, H, level, slope, seas) {
  form <- if (is.null(slope)) SSModel(y ~ SSMtrend(1, Q = level), H = H) else
    if (is.null(seas)) SSModel(y ~ SSMtrend(2, Q = list(level, slope)), H = H) else
      SSModel(y ~ SSMtrend(2, Q = list(level, slope)) +
                SSMseasonal(4, Q = seas, sea.type = "dummy"), H = H)
  as.numeric(logLik(form))
}
ucm <- list(
  strend_s4 = function(p) llik(ts3$u, p[1], 0, p[2], p[3]),
  rwdrift_s4 = function(p) llik(ts3$u, 0, p[1], 0, p[2]),
  llevel_walk = function(p) llik(ts3$walk, p[1], p[2], NULL, NULL),
  lldtrend_stat = function(p) llik(ts3$stat, p[1], p[2], 0, NULL),
  strend_s4_x = function(p) llik(ts3$u2 - p[4] * ts3$x, p[1], 0, p[2], p[3]),
  llevel_walk_x = function(p) llik(ts3$walk - p[3] * ts3$x, p[1], p[2], NULL, NULL)
)
start <- list(c(.3, .02, .1), c(.5, .1), c(.1, .8), c(.4, .5), c(.3, .02, .1, .5), c(.1, .8, .1))
nvar <- c(3, 2, 2, 2, 3, 2)
for (i in seq_along(ucm)) {
  k <- names(ucm)[i]; f <- ucm[[i]]; nv <- nvar[i]
  nat <- function(q) { q[1:nv] <- exp(q[1:nv]); q }
  s <- start[[i]]; s[1:nv] <- log(s[1:nv])
  p <- nat(maximise(function(q) f(nat(q)), s))
  put(paste0("ucm.", k, ".b"), p)
  put(paste0("ucm.", k, ".se"), sqrt(diag(solve(-hessian(f, p)))))
  put(paste0("ucm.", k, ".ll"), f(p))
}

## mswitch: depmixS4's forward recursion from the ergodic distribution -----
ms <- read.csv(paste0(fx, "mswitch.csv"))
fwd <- function(dens, p12, p21) {
  A <- array(c(1 - p12, p21, p12, 1 - p21), c(2, 2))
  a <- array(0, c(1, 2, 2)); a[1, , ] <- t(A)          # filled by destination
  init <- matrix(c(p21, p12) / (p12 + p21), 1)
  B <- array(dens, c(nrow(dens), 1, 2))
  depmixS4:::fb(init, a, B, return.all = TRUE)
}
nl <- length(ms$y_ar)
sw <- list(
  mean = list(function(p) cbind(dnorm(ms$y_mean, p[1], p[3]), dnorm(ms$y_mean, p[2], p[3])),
              c(-.9, 2, 1, .05, .1)),
  var = list(function(p) cbind(dnorm(ms$y_var, p[1], p[3]), dnorm(ms$y_var, p[2], p[4])),
             c(0, 1, 1, 2, .05, .1)),
  z = list(function(p) cbind(dnorm(ms$y_z, p[1] + p[3] * ms$z, p[5]),
                             dnorm(ms$y_z, p[2] + p[4] * ms$z, p[5])),
           c(.1, 1, -1, 1.5, 1, .05, .1)),
  drlag = list(function(p) cbind(dnorm(ms$y_ar[-1], p[1] + p[3] * ms$y_ar[-nl], p[4]),
                                 dnorm(ms$y_ar[-1], p[2] + p[3] * ms$y_ar[-nl], p[4])),
               c(0, 2.2, .2, .8, .05, .1))
)
for (k in names(sw)) {
  dens <- sw[[k]][[1]]; s <- sw[[k]][[2]]; m <- length(s)
  f <- function(p) {
    if (any(p[(m - 1):m] <= 0 | p[(m - 1):m] >= 1) || any(dens(p) <= 0)) return(-1e10)
    fwd(dens(p), p[m - 1], p[m])$logLike
  }
  p <- maximise(f, s)
  put(paste0("ms.", k, ".b"), p)
  put(paste0("ms.", k, ".se"), sqrt(diag(solve(-hessian(f, p)))))
  put(paste0("ms.", k, ".ll"), f(p))
  put(paste0("ms.", k, ".smooth"), fwd(dens(p), p[m - 1], p[m])$gamma[1:50, 1])
}
# MSwM estimates the initial distribution as well
set.seed(1)
m <- msmFit(lm(y_mean ~ 1, ms), k = 2, sw = c(TRUE, FALSE),
            control = list(parallel = FALSE, maxiter = 1000, tol = 1e-12))
put("mswm.mean", m@Coef[, 1]); put("mswm.sigma", m@std[1]); put("mswm.ll", -m@Fit@logLikel)
put("mswm.P", m@transMat); put("mswm.init", m@iniProb)
put("mswm.ll_ergodic", fwd(cbind(dnorm(ms$y_mean, m@Coef[1, 1], m@std[1]), dnorm(ms$y_mean, m@Coef[2, 1], m@std[1])),
                            m@transMat[2, 1], m@transMat[1, 2])$logLike)

## price_change_model, star_test --------------------------------------------
nt <- read.csv(paste0(fx, "nonlinear_ts_data.csv"))
tight <- glm.control(epsilon = 1e-15, maxit = 100)
tk <- nt[!is.na(nt$tick) & !is.na(nt$tick_x), ]; n <- nrow(tk)
A <- as.numeric(tk$tick != 0); D <- sign(tk$tick); S <- abs(tk$tick)
lag1 <- function(v) c(NA, v[-n])
m <- glm(A ~ lag1(A) + tk$tick_x, family = binomial, control = tight)
putfit <- function(k, m) {
  put(paste0(k, ".b"), coef(m)); put(paste0(k, ".se"), sqrt(diag(vcov(m)))); put(paste0(k, ".ll"), logLik(m))
}
putfit("pcm.activity", m)
putfit("pcm.direction", glm((D == 1) ~ lag1(D), family = binomial, control = tight,
                            subset = A == 1))
# geometric size: S - 1 failures before one success
for (s in c(1, -1)) {
  k <- which(D == s & !is.na(lag1(S))); nm <- paste0("pcm.size", s)
  m <- glm(cbind(1, S[k] - 1) ~ lag1(S)[k], family = binomial, control = tight)
  put(paste0(nm, ".b"), coef(m)); put(paste0(nm, ".se"), sqrt(diag(vcov(m))))
  put(paste0(nm, ".ll"), sum(dgeom(S[k] - 1, fitted(m), log = TRUE)))
}
st <- nt$star[!is.na(nt$star)]; e <- embed(st, 3); y0 <- e[, 1]; l1 <- e[, 2]; l2 <- e[, 3]
r0 <- lm(y0 ~ l1 + l2)
r1 <- lm(y0 ~ l1 + l2 + I(l1^2) + I(l1^3) + I(l1^4) + I(l2 * l1) + I(l2 * l1^2) + I(l2 * l1^3))
a <- anova(r0, r1); put("star", c(a$F[2], a$Df[2], a$Res.Df[2], a$`Pr(>F)`[2]))
sv <- na.omit(nt[, c("sv_a", "sv_b")]); k <- nrow(sv)
Y <- as.matrix(sv[-1, ]); L <- as.matrix(sv[-k, ]); q <- L[, 2]
m0 <- lm(Y ~ L); m1 <- lm(Y ~ L + I(L * q) + I(L * q^2) + I(L * q^3))
a <- anova(m0, m1, test = "Wilks")
put("stvar", unlist(a[2, c("approx F", "num Df", "den Df", "Pr(>F)")]))

## cumulative_periodogram_test ------------------------------------------------
sp <- read.csv(paste0(fx, "spectral.csv"))
for (v in c("x", "z")) {
  w <- sp[[v]][!is.na(sp[[v]])]
  put(paste0("cp.", v, ".F"), cumperiod(w)$cumperiod)
  t <- bartlettB.test(w); put(paste0("cp.", v, ".B"), c(t$statistic, t$p.value))
}

## abnormal_returns -------------------------------------------------------------
# s03 is left out: three of its returns are missing and the package then
# drops the security. Prices are cumulated from the returns.
d <- read.csv(paste0(fx, "event_study_returns.csv")); d <- d[d$id != "s03", ]
ev <- read.csv(paste0(fx, "event_study_events.csv")); ev <- ev[ev$id != "s03", ]
d <- d[order(d$id, d$date), ]
path <- function(id, date, r) data.frame(
  symbol = id, date = c("01.01.2020", format(as.Date(date), "%d.%m.%Y")),
  adjusted = 100 * cumprod(c(1, 1 + r)))
px <- do.call(rbind, lapply(split(d, d$id), function(u) path(u$id[1], u$date, u$ret)))
one <- d[d$id == "s01", ]; ix <- path("mkt", one$date, one$mkt)
rq <- data.frame(event_id = seq_len(nrow(ev)), firm_symbol = ev$id, index_symbol = "mkt",
                 event_date = format(as.Date(ev$event_date), "%d.%m.%Y"), group = "g",
                 event_window_start = -1, event_window_end = 1,
                 shift_estimation_window = -11, estimation_window_length = 190)
models <- list(market = MarketModel$new(), market_adjusted = MarketAdjustedModel$new(),
               mean_adjusted = ComparisonPeriodMeanAdjustedModel$new())
for (k in names(models)) {
  ps <- ParameterSet$new(
    return_calculation = SimpleReturn$new(), return_model = models[[k]],
    multi_event_statistics = MultiEventStatisticsSet$new(list(
      CSectTTest$new(), PatellZTest$new(), BMPTest$new(), KolariPynnonenTest$new())))
  t <- run_event_study(EventStudyTask$new(px, ix, rq), ps, verbose = FALSE)
  put(paste0("es.", k, ".ar"), sapply(1:11, function(i) t$get_ar(i)$abnormal_returns))
  put(paste0("es.", k, ".sigma"), sapply(1:11, function(i) t$get_model_stats(i)$sigma))
  a <- t$aar_caar_tbl
  put(paste0("es.", k, ".aar"), a$CSectT[[1]]$aar)
  put(paste0("es.", k, ".caar"), a$CSectT[[1]]$caar)
  put(paste0("es.", k, ".cs_day"), a$CSectT[[1]]$aar_t)
  put(paste0("es.", k, ".cs"), a$CSectT[[1]]$caar_t)
  put(paste0("es.", k, ".patell_day"), a$PatellZ[[1]]$aar_z)
  put(paste0("es.", k, ".patell"), a$PatellZ[[1]]$caar_z)
  put(paste0("es.", k, ".bmp_day"), a$BMP[[1]]$bmp_t)
  put(paste0("es.", k, ".bmp"), a$BMP[[1]]$cbmp_t)
  put(paste0("es.", k, ".kp_day"), a$KP[[1]]$kp_t)
  put(paste0("es.", k, ".kp"), a$KP[[1]]$ckp_t)
}

## mean forecast on a Box-Cox scale ---------------------------------------
v <- pmax(read.csv(paste0(fx, "tsfilter.csv"))$y[1:30], 1)
for (b in c(FALSE, TRUE)) {
  f <- forecast::meanf(v, h = 1, level = c(80, 95), lambda = 0.3, biasadj = b)
  put(paste0("sf.boxcox.", b), c(f$mean, f$lower, f$upper))
}

writeLines(c("key,value", paste(keys, vals, sep = ",")), paste0(fx, "side_s4_ts_R.csv"))
