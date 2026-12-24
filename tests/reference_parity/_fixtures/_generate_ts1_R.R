# Reference numbers for tests/reference_parity/test_ts1_*_parity.py.
#
#   R_LIBS=~/.statspai-rlib-pc-ts1 Rscript _generate_ts1_R.R
#
# run from this directory, after _generate_ts1_data.py. Reads ts1_ar2.csv,
# ts1_xy.csv, ts1_fd.csv, ts1_dur.csv and dynamic_modelling.csv; writes
# ts1_R.json with 17 significant digits. Every package is run as a black box.
suppressPackageStartupMessages({
  library(jsonlite); library(astsa); library(MTS); library(fracdiff)
  library(longmemo); library(ACDm); library(dynlm); library(ARDL)
  library(sandwich); library(tseries); library(glarma)
})
out <- list()
out$versions <- list(
  R = R.version.string,
  stats = as.character(packageVersion("stats")),
  astsa = as.character(packageVersion("astsa")),
  TSA = as.character(packageVersion("TSA")),
  MTS = as.character(packageVersion("MTS")),
  fracdiff = as.character(packageVersion("fracdiff")),
  longmemo = as.character(packageVersion("longmemo")),
  ACDm = as.character(packageVersion("ACDm")),
  dynlm = as.character(packageVersion("dynlm")),
  ARDL = as.character(packageVersion("ARDL")),
  sandwich = as.character(packageVersion("sandwich")),
  tseries = as.character(packageVersion("tseries")),
  glarma = as.character(packageVersion("glarma")),
  numDeriv = as.character(packageVersion("numDeriv"))
)

# ---- ARMA utilities (stats) -------------------------------------------------
models <- list(
  arma23 = list(ar = c(1.2, -0.5), ma = c(-0.3, 0.2, 0.1)),
  ar1 = list(ar = 0.7, ma = numeric(0)),
  ma2 = list(ar = numeric(0), ma = c(0.5, -0.4)),
  arma11 = list(ar = -0.6, ma = 0.45)
)
out$arma <- lapply(models, function(m) {
  roots_ar <- if (length(m$ar)) polyroot(c(1, -m$ar)) else complex(0)
  roots_ma <- if (length(m$ma)) polyroot(c(1, m$ma)) else complex(0)
  list(
    ar = as.list(m$ar), ma = as.list(m$ma),
    psi = ARMAtoMA(m$ar, m$ma, 12),
    # pi weights: the psi weights of the model with the polynomials swapped
    pi = -ARMAtoMA(-m$ma, -m$ar, 12),
    acf = unname(ARMAacf(m$ar, m$ma, 12)),
    pacf = unname(ARMAacf(m$ar, m$ma, 12, pacf = TRUE)),
    ar_root_re = Re(roots_ar), ar_root_im = Im(roots_ar),
    ar_root_mod = Mod(roots_ar),
    ma_root_re = Re(roots_ma), ma_root_im = Im(roots_ma),
    ma_root_mod = Mod(roots_ma)
  )
})

# ---- ARMA spectrum (astsa, TSA) ---------------------------------------------
pdf(NULL)
s1 <- astsa::arma.spec(ar = c(1, -0.9), ma = 0.5, var.noise = 2, n.freq = 9,
                       plot = FALSE)
s2 <- astsa::arma.spec(ar = 0.7, var.noise = 1, n.freq = 6, plot = FALSE)
s3 <- astsa::arma.spec(ma = c(0.5, -0.4), var.noise = 0.5, n.freq = 6,
                       plot = FALSE)
fr <- seq(0, 0.5, 0.05)
s4 <- TSA::ARMAspec(list(ar = 0.5, ma = -0.3,
                         seasonal = list(sar = 0.4, period = 4), sigma2 = 1.5),
                    freq = fr, plot = FALSE)
out$spectrum <- list(
  astsa_arma21 = list(freq = s1$freq, spec = as.numeric(s1$spec)),
  astsa_ar1 = list(freq = s2$freq, spec = as.numeric(s2$spec)),
  astsa_ma2 = list(freq = s3$freq, spec = as.numeric(s3$spec)),
  tsa_seasonal = list(freq = fr, spec = as.numeric(s4$spec))
)

# ---- VAR autocovariances (MTS) ----------------------------------------------
Phi <- matrix(c(.5, .1, -.2, .3, .1, 0, 0, .2), 2, 4)
Sig <- matrix(c(1, .3, .3, .5), 2, 2)
invisible(capture.output(
  vc <- MTS::VARMAcov(Phi = Phi, Sigma = Sig, lag = 4, trun = 800)))
Phi3 <- matrix(c(.4, .1, 0, -.2, .3, .2, .1, 0, .5), 3, 3)
Sig3 <- matrix(c(1, .2, .1, .2, 2, -.3, .1, -.3, .7), 3, 3)
invisible(capture.output(
  vc3 <- MTS::VARMAcov(Phi = Phi3, Sigma = Sig3, lag = 3, trun = 800)))
# autocov is K x K(lag+1), the blocks Gamma_0 .. Gamma_lag side by side
out$varmacov <- list(
  var2 = list(phi = as.numeric(Phi), sigma = as.numeric(Sig),
              autocov = as.numeric(vc$autocov), dim = dim(vc$autocov)),
  var1_k3 = list(phi = as.numeric(Phi3), sigma = as.numeric(Sig3),
                 autocov = as.numeric(vc3$autocov), dim = dim(vc3$autocov))
)

# ---- cross-spectrum (stats::spec.pgram) -------------------------------------
d <- read.csv("ts1_xy.csv")
X <- cbind(x = d$x, y = d$y)
pg <- function(s) list(
  freq = s$freq, spec_x = s$spec[, 1], spec_y = s$spec[, 2],
  coherence = as.numeric(s$coh), phase = as.numeric(s$phase),
  df = s$df, bandwidth = s$bandwidth
)
out$spec_pgram <- list(
  daniell9 = pg(spec.pgram(X, kernel = kernel("daniell", 4), plot = FALSE)),
  daniell57_notaper = pg(spec.pgram(X, kernel = kernel("daniell", c(2, 3)),
                                    taper = 0, detrend = FALSE, demean = TRUE,
                                    fast = FALSE, plot = FALSE)),
  moddaniell55 = pg(spec.pgram(X, spans = c(5, 5), plot = FALSE)),
  moddaniell3_slow = pg(spec.pgram(X, spans = 3, fast = FALSE, plot = FALSE))
)

# ---- GPH (fracdiff::fdGPH) --------------------------------------------------
f <- read.csv("ts1_fd.csv")
gp <- function(v, b) {
  g <- fdGPH(v, bandw.exp = b)
  list(d = g$d, sd_as = g$sd.as, sd_reg = g$sd.reg)
}
out$fdGPH <- list(y_05 = gp(f$y, 0.5), y_08 = gp(f$y, 0.8), z_05 = gp(f$z, 0.5),
                  z_065 = gp(f$z, 0.65))

# ---- Yule-Walker (stats::ar) ------------------------------------------------
x <- read.csv("ts1_ar2.csv")$x
a <- ar(x, method = "yule-walker")
p <- predict(a, n.ahead = 6)
a3 <- ar(x, aic = FALSE, order.max = 3)
a0 <- ar(x, aic = FALSE, order.max = 3, demean = FALSE)
out$ar_yw <- list(
  order = a$order, order_max = a$order.max, ar = a$ar, var_pred = a$var.pred,
  x_mean = a$x.mean, aic = unname(a$aic), partialacf = as.numeric(a$partialacf),
  asy_var_coef = as.numeric(a$asy.var.coef),
  pred = as.numeric(p$pred), pred_se = as.numeric(p$se),
  fixed3 = list(ar = a3$ar, var_pred = a3$var.pred,
                asy_var_coef = as.numeric(a3$asy.var.coef)),
  fixed3_nodemean = list(ar = a0$ar, var_pred = a0$var.pred)
)

# Newton steps on numDeriv's extrapolated derivatives of a log likelihood
newton <- function(f, u, iter = 6, opt = list(eps = 1e-2, d = 5e-2, r = 5)) {
  for (i in 1:iter) {
    step <- as.numeric(solve(numDeriv::hessian(f, u, method.args = opt),
                             numDeriv::grad(f, u, method.args = opt)))
    u <- u - step
    if (max(abs(step)) < 1e-11) break
  }
  list(u = u, H = numDeriv::hessian(f, u, method.args = opt), last = max(abs(step)))
}

# ---- Whittle (longmemo::WhittleEst) ----------------------------------------
w0 <- WhittleEst(f$z, model = "fARIMA", p = 0, q = 0)
w1 <- WhittleEst(f$z, model = "fARIMA", p = 0, q = 1,
                 start = list(H = 0.7, AR = numeric(), MA = 0.1))
out$whittle <- list(
  d0q0 = list(coef = unname(w0$coefficients[, 1]),
              se = unname(w0$coefficients[, 2])),
  d0q1 = list(coef = unname(w1$coefficients[, 1]),
              se = unname(w1$coefficients[, 2]))
)
# WhittleEst's optim() stops 1e-5 to 1e-4 from the minimum of its criterion and
# CetaARIMA integrates a log^2 singularity with 10,000 rectangles (0.5% to 0.8%
# off). Finish the first by Newton steps on Qeta, and take the second to the
# limit: the error of the rectangle rule is (a + b log m + c log^2 m) / m.
yp <- per(f$z)[2:((nrow(f) + 1) %/% 2)]
whit <- function(w) {
  eta <- unname(w$coefficients[, 1]); q <- length(eta) - 1
  crit <- function(e) length(yp) * log(Qeta(e, model = "fARIMA", n = nrow(f),
                                            yper = yp, pq.ARIMA = c(0, q))$B)
  e <- newton(crit, eta)
  m <- 2^(12:18) * 5
  C <- sapply(m, function(k) solve(CetaARIMA(e$u, 0, q, m = k)))
  L <- log(m); X <- cbind(1, 1 / m, L / m, L^2 / m, 1 / m^2, L / m^2, L^2 / m^2)
  lim <- solve(X, t(rbind(C)))[1, ]
  list(coef = e$u, se = sqrt(diag(solve(matrix(lim, q + 1))) / nrow(f)))
}
out$whittle$d0q0_limit <- whit(w0)
out$whittle$d0q1_limit <- whit(w1)

# ---- ACD (ACDm::acdFit) -----------------------------------------------------
dur <- read.csv("ts1_dur.csv")$x
af <- function(dist) {
  # acdFit's Nelder-Mead stops about 1e-5 short of the maximum: restart it
  # from its own estimates (the log-likelihood rises each time)
  fit <- function(start) {
    invisible(capture.output(
      m <- acdFit(dur, model = "ACD", dist = dist, order = c(1, 1),
                  startPara = start, output = FALSE)))
    m
  }
  m <- fit(NULL)
  first <- unname(m$goodnessOfFit$value[1])
  for (i in 1:8) m <- fit(c(m$mPara, m$dPara))
  # ACDm's likelihood at given parameters: every parameter held fixed. Newton
  # steps on its extrapolated derivatives finish what the simplex leaves
  p <- c(m$mPara, m$dPara)
  ll <- function(v) {
    names(v) <- names(p)
    invisible(capture.output(e <- suppressWarnings(
      acdFit(dur, model = "ACD", dist = dist, order = c(1, 1), startPara = v,
             fixedParamPos = rep(TRUE, length(v)), output = FALSE))))
    e$goodnessOfFit$value[1]
  }
  z <- newton(ll, p)
  list(polished = unname(z$u), polished_loglik = ll(z$u), last_step = z$last,
       polished_se = unname(sqrt(diag(solve(-z$H)))),
       coef = unname(p),
       se = unname(m$parameterInference$SE),
       names = names(c(m$mPara, m$dPara)),
       loglik = unname(m$goodnessOfFit$value[1]), loglik_first_run = first,
       convergence = m$convergence)
}
out$acdm <- list(exponential = af("exponential"), weibull = af("weibull"))

# ---- AR / ADL regressions (dynlm, ARDL) -------------------------------------
dm <- read.csv("dynamic_modelling.csv")
g <- ts(data.frame(dg = diff(dm$gdp), x = dm$x[-1], r = dm$ret[-1]))
lmout <- function(m) {
  s <- summary(m)
  list(coef = unname(coef(m)), names = names(coef(m)),
       se = unname(s$coefficients[, 2]),
       se_hc1 = unname(sqrt(diag(vcovHC(m, type = "HC1")))),
       se_hc0 = unname(sqrt(diag(vcovHC(m, type = "HC0")))),
       se_nw4 = unname(sqrt(diag(NeweyWest(m, lag = 4, prewhite = FALSE,
                                           adjust = FALSE)))),
       sigma = s$sigma, r2 = s$r.squared, r2_adj = s$adj.r.squared,
       rss = sum(resid(m)^2), nobs = length(resid(m)),
       aic = AIC(m), bic = BIC(m))
}
m_ar3 <- dynlm(dg ~ L(dg, 1:3), data = g)
m_adl <- dynlm(dg ~ L(dg, 1:2) + L(x, 1:2) + L(r, 1), data = g)
m_adl0 <- dynlm(dg ~ L(dg, 1:2) + L(x, 0:1) + L(r, 0:2), data = g)
m_trend <- dynlm(dg ~ trend(g) + L(dg, 1:2) + L(x, 1), data = g)
m_ardl <- ARDL::ardl(dg ~ x + r, data = g, order = c(2, 1, 2))
lr <- ARDL::multipliers(m_ardl, type = "lr")
out$ardl <- list(
  ar3 = lmout(m_ar3), adl_212 = lmout(m_adl), adl_contemp = lmout(m_adl0),
  ar2_x1_trend = lmout(m_trend),
  ARDL_212 = list(coef = unname(coef(m_ardl)), names = names(coef(m_ardl)),
                  se = unname(summary(m_ardl)$coefficients[, 2]),
                  lr_term = as.character(lr$Term), lr_est = lr$Estimate,
                  lr_se = lr[["Std. Error"]])
)

# ---- BDS (tseries::bds.test) ------------------------------------------------
ret <- dm$ret
eps <- c(0.5, 1, 1.5, 2) * sd(ret)
b <- bds.test(ret, m = 5, eps = eps)
out$bds <- list(eps = eps, statistic = as.numeric(b$statistic),
                p_value = as.numeric(b$p.value), dim = dim(b$statistic),
                rows = rownames(b$statistic), n = length(ret))

# ---- two-state ACM = binomial GLARMA with identity residuals (glarma) -------
# eta_t = c + a e_{t-1} + b eta_{t-1} is glarma's W_t = beta + Z_t with
# beta = c / (1 - b), phi = b, theta = a - b. glarma's own Newton iteration
# stops below the maximum of its likelihood in this model, so its exported
# likelihood is evaluated at fixed points and maximised with optim().
bin <- read.csv("nonlinear_ts_data.csv")$binary
bin <- bin[!is.na(bin)]
gl_ll <- function(th) {
  z <- c(th[1] / (1 - th[3]), th[3], th[2] - th[3])
  as.numeric(glarmaBinomialIdentity(cbind(bin, 1 - bin),
    cbind(rep(1, length(bin))), delta = z, phiLags = 1, thetaLags = 1,
    method = "NR")$ll)
}
pts <- rbind(c(-0.2, 0.88, 0.38), c(0.1, 0.4, 0.6), c(-0.5, 1.2, -0.3),
             c(0.05, 0.2, 0.9), c(-0.197593, 0.876146, 0.383103))
o <- optim(c(-0.2, 0.8, 0.4), function(th) -gl_ll(th), method = "BFGS",
           control = list(reltol = 1e-15, maxit = 1000))
for (i in 1:3) o <- optim(o$par, function(th) -gl_ll(th), method = "BFGS",
                          control = list(reltol = 1e-15, maxit = 1000))
# Newton steps with Richardson-extrapolated derivatives: BFGS on forward
# differences leaves the estimates about 1e-7 from the maximum
nll <- function(th) -gl_ll(th)
par <- o$par
for (i in 1:4) par <- par - solve(numDeriv::hessian(nll, par),
                                  numDeriv::grad(nll, par))
H <- numDeriv::hessian(nll, par)
own <- function(method) tryCatch({
  r <- glarma(cbind(bin, 1 - bin), cbind(rep(1, length(bin))), phiLags = 1,
              thetaLags = 1, type = "Bin", residuals = "Identity",
              method = method, maxit = 300, grad = 1e-9)
  list(delta = unname(r$delta), loglik = r$logLik, error = "")
}, error = function(e) list(delta = rep(NA_real_, 3), loglik = NA_real_,
                            error = conditionMessage(e)))
out$acm_two_state <- list(
  points = as.numeric(t(pts)), loglik_at_points = apply(pts, 1, gl_ll),
  optim_par = par, optim_loglik = gl_ll(par),
  optim_convergence = o$convergence, optim_se = sqrt(diag(solve(H))),
  optim_gradient = numDeriv::grad(nll, par),
  glarma_own_nr = own("NR"), glarma_own_fs = own("FS")
)

writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           "ts1_R.json")
