# Reference values for the nonlinear and count time-series models.
# Input:  nonlinear_ts_data.csv (simulated series, frozen; loglynx is
#         log10(datasets::lynx)). Output: nonlinear_ts_R.json.
# Every package is run as a black box. Run in this folder:
#   R_LIBS=$HOME/.cache/statspai-refs/Rlib Rscript _generate_nonlinear_ts.R
#
# How the series were simulated (R, Mersenne Twister, then rounded):
#   tar      SETAR(3, 1), delay 2, threshold 0.3, 300 periods
#   star     LSTAR(2), delay 2, gamma 2.5, c 0.2;  estar ESTAR(1), gamma 0.8
#   sv_a/b   logistic VAR(1) on sv_b, covariance by regime
#   tv_a/b   VECM with stronger adjustment when a - b <= -1.2
#   gl_*     counts with MA(1, 2), ARMA(1, 1) negative binomial and AR(1)
#            binomial dependence, regressor gl_x
#   acm_*    conditional mean (0.4, 0.3, 0.5), Poisson and negative binomial
#   state, binary   autoregressive conditional multinomial, three states
suppressPackageStartupMessages({library(TSA); library(NTS); library(tsDyn)
  library(sstvars); library(glarma); library(nnet); library(portes)
  library(jsonlite)})
options(digits = 15)
d <- read.csv("nonlinear_ts_data.csv"); g <- function(k) d[[k]][!is.na(d[[k]])]
out <- list(); quiet <- function(e) {sink(nullfile()); on.exit(sink()); force(e)}
out$versions <- c(list(R = as.character(getRversion())), sapply(c("TSA", "NTS",
  "tsDyn", "sstvars", "glarma", "nnet", "portes"),
  function(p) as.character(packageVersion(p)), simplify = FALSE))

# -- TSA::tar and TSA::tlrt ------------------------------------------------
cfg <- expand.grid(series = c("tar", "loglynx", "star"), k = 1:4,
                   stringsAsFactors = FALSE)
opt <- list(list(4, 4, 2, .1, "MAIC"), list(1, 4, 1, .15, "MAIC"),
            list(3, 2, 2, .1, "CLS"), list(2, 5, 3, .2, "MAIC"))
out$tar <- lapply(seq_len(nrow(cfg)), function(i) {
  o <- opt[[cfg$k[i]]]; y <- g(cfg$series[i])
  m <- quiet(TSA::tar(y, o[[1]], o[[2]], o[[3]], a = o[[4]], b = 1 - o[[4]],
                      method = o[[5]]))
  list(series = cfg$series[i], p1 = o[[1]], p2 = o[[2]], d = o[[3]], a = o[[4]],
       method = o[[5]], thd = m$thd, op1 = m$p1, op2 = m$p2, n1 = m$n1, n2 = m$n2,
       # rms, not rss: TSA's rss2 leaves one squared effect out, its rms2 does not
       rms1 = as.numeric(m$rms1), rms2 = as.numeric(m$rms2), coef1 = as.numeric(m$qr1$coefficients),
       coef2 = as.numeric(m$qr2$coefficients), AIC = m$AIC)})
out$tlrt <- lapply(list(list(3, 2, .25), list(3, 1, .1), list(1, 1, .25),
                        list(2, 3, .25)), function(o) {
  r <- tlrt(g("tar"), p = o[[1]], d = o[[2]], a = o[[3]], b = 1 - o[[3]])
  list(p = o[[1]], d = o[[2]], a = o[[3]], stat = r$test.statistic,
       pvalue = r$p.value)})

# -- NTS::thr.test, NTS::F.test --------------------------------------------
out$thr <- lapply(list(list(2, 2, 40, TRUE), list(1, 1, 30, TRUE),
  list(2, 3, 40, FALSE), list(3, 1, 50, TRUE)), function(o) {
  r <- unlist(quiet(thr.test(g("tar"), p = o[[1]], d = o[[2]], ini = o[[3]],
                             include.mean = o[[4]])))
  list(p = o[[1]], d = o[[2]], ini = o[[3]], mean = o[[4]], out = unname(r))})
out$ftest <- lapply(c(0, 1.645, 1.9, 3), function(th) {
  r <- unlist(quiet(NTS::F.test(g("loglynx"), 11, th)))
  list(thres = th, out = unname(r))})
out$mahdi_mcleod <- lapply(c(5, 10), function(m) list(lags = m, stat =
  as.numeric(portes::MahdiMcLeod(g("star"), lags = m)[, 2])))

# -- tsDyn::lstar -----------------------------------------------------------
m <- quiet(lstar(g("star"), m = 2, thDelay = 1, trace = FALSE,
                 control = list(maxit = 5000, reltol = 1e-15)))
out$lstar <- list(coef = as.list(m$coefficients), ssr = deviance(m))

# -- sstvars: likelihood and standard errors at the StatsPAI estimates ------
Y <- cbind(g("sv_a"), g("sv_b"))
p <- fromJSON("nonlinear_ts_stvar_start.json")
m <- STVAR(data = Y, p = 1, M = 2, params = p, weight_function = "logistic",
           weightfun_pars = c(2, 1), cond_dist = "Gaussian",
           calc_std_errors = TRUE)
again <- quiet(iterate_more(m, maxit = 100))
# calc_std_errors differences the likelihood with one step of 1e-3 and is off by
# 1e-5; the same likelihood differenced with Richardson extrapolation
ll <- function(q) as.numeric(STVAR(data = Y, p = 1, M = 2, params = q,
  weight_function = "logistic", weightfun_pars = c(2, 1),
  cond_dist = "Gaussian")$loglik)
H <- numDeriv::hessian(ll, p, method.args = list(d = 1e-2, r = 4))
out$stvar <- list(params = p, loglik = as.numeric(m$loglik),
                  se = as.numeric(m$std_errors),
                  se_richardson = sqrt(diag(solve(-H))),
                  loglik_iterated = as.numeric(again$loglik))

# -- tsDyn::TVECM and TVECM.HStest -------------------------------------------
Y <- cbind(a = g("tv_a"), b = g("tv_b"))
one <- function(...) {m <- quiet(TVECM(Y, beta = list(exact = 1), ngridTh = 2000,
  plot = FALSE, trace = FALSE, ...)); list(ssr = deviance(m), aic = AIC(m),
  th = as.numeric(getTh(m)), coef = lapply(coef(m), function(b) unname(b)))}
out$tvecm <- list(all1 = one(lag = 1, nthresh = 1, trim = .05),
  ect1 = one(lag = 2, nthresh = 1, trim = .1, common = "only_ECT"),
  all2 = one(lag = 1, nthresh = 2, trim = .1),
  ect2 = one(lag = 1, nthresh = 2, trim = .1, common = "only_ECT"))
v <- VECM(Y, lag = 1, estim = "ML"); out$vecm_beta <- -v$model.specific$beta[2]
hs <- function(...) {h <- quiet(TVECM.HStest(Y, ngridTh = 2000, nboot = 0, ...))
  list(stat = h$stat, n = length(h$values), first = head(h$values, 4))}
out$hs <- list(est = hs(lag = 1, trim = .05), fixed = hs(lag = 2, trim = .1,
  fixed.beta = 1), noint = hs(lag = 1, trim = .05, intercept = FALSE))
set.seed(1); h <- quiet(TVECM.HStest(Y, lag = 1, ngridTh = 300, trim = .05,
                                     nboot = 1000))
out$hs_boot <- list(pvalue = h$PvalBoot, crit = as.numeric(h$CriticalValBoot))

# -- tsDyn::TVECM.SeoTest (no cointegration), the statistic only. Its bootstrap
# is no reference: on series W (300 samples) the 90% critical value is 37.7,
# where 1000 simulated pairs of independent random walks give 24.2.
W <- apply(cbind(a = g("sv_a"), b = g("sv_b"))[1:80, ], 2, cumsum)
seo <- function(series, n, lag, trim) {
  y <- if (series == "tv") Y[1:n, ] else W
  s <- quiet(suppressWarnings(TVECM.SeoTest(y, lag = lag, beta = 1, trim = trim,
                                            nboot = 1)))
  list(series = series, n = n, lags = lag, trim = trim, stat = s$supWald,
       g1 = s$gamma1, g2 = s$gamma2)}
out$seo <- list(seo("tv", 120, 1, .1), seo("tv", 120, 2, .1), seo("tv", 200, 1, .1),
  seo("walk", 80, 1, .05), seo("walk", 80, 1, .1), seo("walk", 80, 1, .15))

# -- nnet ---------------------------------------------------------------------
y <- g("tar"); E <- embed(y, 3); set.seed(1)
out$nnet <- lapply(list(list(2, .1, FALSE), list(3, .5, TRUE), list(1, .01, FALSE)),
  function(o) {best <- NULL
    for (i in 1:20) {f <- nnet(E[, 2:3], E[, 1], size = o[[1]], linout = TRUE,
      decay = o[[2]], skip = o[[3]], trace = FALSE, maxit = 20000, reltol = 1e-15,
      abstol = 1e-15); if (is.null(best) || f$value < best$value) best <- f}
    list(size = o[[1]], decay = o[[2]], skip = o[[3]], value = best$value,
         ssr = sum(best$residuals^2), at = as.numeric(predict(best,
           matrix(c(1, 0, -1, 2), 2, byrow = TRUE))))})

# -- glarma ----------------------------------------------------------------
X <- cbind(1, g("gl_x")); m <- g("gl_m"); bin <- cbind(g("gl_bin"), m - g("gl_bin"))
fit <- function(y, ...) {r <- glarma(y, X, method = "NR", maxit = 300,
  grad = 1e-9, ...); list(delta = unname(r$delta), loglik = r$logLik,
  se = unname(sqrt(diag(r$cov))), mu = unname(tail(r$mu, 2)))}
out$glarma <- list(
  poisson_pearson = fit(g("gl_y"), thetaLags = 1:2, type = "Poi"),
  poisson_score = fit(g("gl_y"), thetaLags = 1:2, type = "Poi", residuals = "Score"),
  binomial_pearson = fit(bin, phiLags = 1, type = "Bin"),
  binomial_score = fit(bin, phiLags = 1, type = "Bin", residuals = "Score"),
  binomial_identity = fit(bin, phiLags = 1, type = "Bin", residuals = "Identity"),
  negbin_pearson = fit(g("gl_nb"), phiLags = 1, thetaLags = 1, type = "NegBin",
    phiInit = .6, thetaInit = -.3, alphaInit = 4),
  negbin_score = fit(g("gl_nb"), phiLags = 1, thetaLags = 1, type = "NegBin",
    residuals = "Score", phiInit = .6, thetaInit = -.3, alphaInit = 4))
# glarma stops at a lower maximum for the two mixed negative binomial models:
# its own log-likelihood at the StatsPAI estimates is higher
at <- function(f, z) list(delta = z, loglik = as.numeric(f(g("gl_nb"), X, delta = z,
  phiLags = 1, thetaLags = 1, method = "NR")$ll))
out$glarma_negbin_points <- list(
  pearson = at(glarmaNegBinPearson, c(0.88516393, 0.31198291, 0.50501347,
                                      -0.24562320, 4.54511995)),
  score = at(glarmaNegBinScore, c(0.88898219, 0.30586631, 0.50232922,
                                  -0.18716699, 4.47405925)))
k <- quiet(likTests(glarma(g("gl_y"), X, thetaLags = 1:2, type = "Poi",
                           method = "NR", maxit = 300, grad = 1e-9)))
out$glarma_lr <- unname(k[1, 1])
# the likelihood of the binary ARMA(1, 1) with identity residuals at a point
b <- g("binary"); z <- c(-0.32, 0.383, 0.493)
out$glarma_identity_point <- list(delta = z, loglik = as.numeric(
  glarmaBinomialIdentity(cbind(b, 1 - b), cbind(rep(1, length(b))), delta = z,
                         phiLags = 1, thetaLags = 1, method = "NR")$ll))

# -- NTS::ACMx ---------------------------------------------------------------
acm <- function(...) {txt <- capture.output(m <- suppressWarnings(ACMx(...)))
  ll <- as.numeric(sub(".*: *", "", grep("Maximized", txt, value = TRUE)))
  list(est = unname(m$estimates), loglik = ll, resid = head(as.numeric(m$residuals),
       4), sresi = head(as.numeric(m$sresi), 4))}
out$acm <- list(poisson = acm(g("acm_nb"), order = c(1, 1), cond.dist = "po"),
  negbin = acm(g("acm_nb"), order = c(1, 1), cond.dist = "nb"),
  double_poisson = acm(g("acm_nb"), order = c(1, 1), cond.dist = "dp"),
  negbin_x = acm(g("acm_y"), order = c(1, 1), X = g("acm_x"), cond.dist = "nb"),
  double_poisson_x = acm(g("acm_y"), order = c(1, 1), X = g("acm_x"),
                         cond.dist = "dp"))
write_json(out, "nonlinear_ts_R.json", digits = NA, auto_unbox = TRUE, pretty = TRUE)
