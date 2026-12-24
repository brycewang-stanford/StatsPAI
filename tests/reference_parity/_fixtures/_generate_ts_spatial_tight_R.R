# R references of the time-series and spatial tests, run to the end, for
# tests/reference_parity/test_ts_spatial_tight_parity.py.
#
# The other generators take the packages' ordinary output, which stops at an
# optimiser's default tolerance and differences a likelihood once. Here the
# likelihood is still the package's own (it is asked for its value at chosen
# parameters); only the search and the derivatives are done with care: Newton
# steps on numDeriv's extrapolated derivatives. All packages are black boxes.
#
#   Rscript tests/reference_parity/_fixtures/_generate_ts_spatial_tight_R.R
#   (from the repository root; about four minutes)
# Requires: numDeriv, forecast, splm, spatialreg, spdep, jsonlite.
suppressMessages({
  library(numDeriv); library(jsonlite); library(forecast); library(splm)
  library(spatialreg); library(spdep)
})
options(digits = 17)
here <- "tests/reference_parity/_fixtures"
rd <- function(f) read.csv(file.path(here, f))
n <- function(v) unname(as.numeric(v))
out <- list(versions = list(
  R = R.version.string, forecast = as.character(packageVersion("forecast")),
  splm = as.character(packageVersion("splm")),
  spatialreg = as.character(packageVersion("spatialreg"))))
# maximum of f near b, its value there and the standard errors; the
# derivatives are taken in units of se
finish <- function(f, b, se, eps = 3e-2, r = 5) {
  for (k in 1:6) {
    u <- function(z) f(b + z * se)
    H <- hessian(u, 0 * b, method.args = list(eps = eps, r = r))
    g <- grad(u, 0 * b, method.args = list(eps = eps / 3, r = r))
    step <- -solve(H, g); b <- b + step * se
    if (max(abs(step)) < 1e-9) break
  }
  list(b = n(b), se = n(se * sqrt(diag(solve(-H)))), ll = f(b))
}

# ---- stats::arima ---------------------------------------------------------
# R gives the level of a differenced series a N(0, 1e6 sigma2) prior in place
# of a diffuse one, so a differenced model is also fitted as an ARMA model of
# the differenced series and regressors, where no prior is needed.
ser <- rd("forecasting_series.csv")
s <- function(k) ser$y[ser$series == k]
p1 <- function(k) rd(paste0("probe_ts_", k, ".csv"))$y
arma <- function(w, order, seasonal = c(0, 0, 0), period = NA, x = NULL, mean = FALSE) {
  a <- list(w, order = order, seasonal = list(order = seasonal, period = period),
            include.mean = mean, xreg = x, method = "ML")
  f <- do.call(arima, a)
  ll <- function(b) do.call(arima, c(a, list(fixed = b, transform.pars = FALSE)))$loglik
  r <- finish(ll, coef(f), sqrt(diag(vcov(f))))
  at <- do.call(arima, c(a, list(fixed = r$b, transform.pars = FALSE)))
  c(r, list(names = names(coef(f)), sigma2 = at$sigma2))
}
d12 <- function(v) diff(diff(v), 12)
lq <- log(s("quarterly"))
air <- log(p1("airpassengers"))
out$arima <- list(
  nile = arma(diff(p1("nile")), c(0, 0, 1)),
  lynx = arma(log10(p1("lynx")), c(2, 0, 0), mean = TRUE),
  air = arma(d12(air), c(0, 0, 1), c(0, 0, 1), 12),
  arma_201 = arma(s("arma"), c(2, 0, 1), mean = TRUE),
  walk_011_drift = arma(diff(s("walk")), c(0, 0, 1), x = cbind(drift = rep(1, length(s("walk")) - 1))),
  dyn_100_x = arma(s("dyn_y"), c(1, 0, 0), x = cbind(x = s("dyn_x")), mean = TRUE))
# the series of test_dynamic_modelling_parity.py
gdp <- rd("dynamic_modelling.csv")$gdp
one <- function(v) cbind(drift = rep(1, length(v)))
out$arima$gdp_110 <- arma(diff(gdp), c(1, 0, 0))
out$arima$gdp_011 <- arma(diff(gdp), c(0, 0, 1))
out$arima$gdp_021 <- arma(diff(gdp, differences = 2), c(0, 0, 1))
out$arima$gdp_110_drift <- arma(diff(gdp), c(1, 0, 0), x = one(diff(gdp)))
# the seasonal transfer-function model of test_arimax_parity.py with the
# denominator held at its estimate: an ARMA model with two regressors
J <- fromJSON(file.path(here, "arimax_tsa.json"))
w <- J$data$w; P <- rep(0, length(w)); P[100] <- 1
delta <- J$polished$seasonal$coef[4]
out$arima$transfer_delta_fixed <- arma(d12(w), c(0, 0, 1), c(0, 0, 1), 12,
  x = cbind(P = d12(P), lagged = d12(as.numeric(stats::filter(P, delta, "recursive")))))
# Levels: arima() and predict() at those coefficients. The prior's variance is
# the argument kappa; its effect is proportional to 1 / kappa and is removed by
# extrapolation from kappa = 1e6 (R's default) and 1e7. ordinary = the default.
bc <- (sqrt(s("quarterly")) - 1) / 0.5
dq <- cbind(drift = rep(4, length(lq) - 4))  # the trend, differenced
out$arima$qbc <- arma(diff(bc, 4), c(1, 0, 0), c(0, 0, 1), 4)
# two series whose seasonal moving-average root goes to the unit circle: the
# other coefficients with that one held at -1
edge <- function(w, order, period, x = NULL) {
  a <- list(w, order = order, seasonal = list(order = c(0, 0, 1), period = period),
            include.mean = FALSE, xreg = x, method = "ML", transform.pars = FALSE)
  k <- sum(order)
  put <- function(b) append(b, -1, after = k)
  ll <- function(b) do.call(arima, c(a, list(fixed = put(b))))$loglik
  b <- if (is.null(x)) -0.67 else c(0.19, 0.0067)
  r <- finish(ll, b, if (is.null(x)) 0.06 else c(0.1, 1e-4))
  r$b <- put(r$b); r
}
out$arima$monthly_011_011 <- edge(d12(s("monthly")), c(0, 0, 1), 12)
out$arima$quarterly_log_100_011_drift <- edge(diff(lq, 4), c(1, 0, 0), 4, dq)
level <- function(key, y, h, order, seasonal = c(0, 0, 0), period = NA, x = NULL,
                  xnew = NULL, mean = FALSE) {
  at <- function(kappa) {
    m <- arima(y, order = order, seasonal = list(order = seasonal, period = period),
               xreg = x, include.mean = mean, method = "ML", fixed = out$arima[[key]]$b,
               transform.pars = FALSE, kappa = kappa)
    f <- predict(m, n.ahead = h, newxreg = xnew)
    c(m$loglik, n(f$pred), n(f$se))
  }
  a <- at(1e6); v <- if (order[2] + seasonal[2] > 0) (10 * at(1e7) - a) / 9 else a
  list(ll = v[1], mean = v[1 + 1:h], se = v[1 + h + 1:h], ordinary_ll = a[1])
}
walk <- s("walk"); m1 <- length(walk); m4 <- length(lq)
gm <- length(gdp)
out$arima_level <- list(
  gdp_110 = level("gdp_110", gdp, 4, c(1, 1, 0)),
  gdp_011 = level("gdp_011", gdp, 4, c(0, 1, 1)),
  gdp_021 = level("gdp_021", gdp, 4, c(0, 2, 1)),
  gdp_110_drift = level("gdp_110_drift", gdp, 4, c(1, 1, 0), x = cbind(drift = 1:gm),
                        xnew = cbind(drift = gm + 1:4)),
  arma_201 = level("arma_201", s("arma"), 8, c(2, 0, 1), mean = TRUE),
  dyn_100_x = level("dyn_100_x", s("dyn_y"), 6, c(1, 0, 0), x = cbind(x = s("dyn_x")),
                    xnew = cbind(x = c(0.5, -0.5, 1, 0, 0.25, -1)), mean = TRUE),
  walk_011_drift = level("walk_011_drift", walk, 8, c(0, 1, 1), x = cbind(drift = 1:m1),
                         xnew = cbind(drift = m1 + 1:8)),
  qbc = level("qbc", bc, 8, c(1, 0, 0), c(0, 1, 1), 4),
  monthly_011_011 = level("monthly_011_011", s("monthly"), 12, c(0, 1, 1), c(0, 1, 1), 12),
  quarterly_log_100_011_drift = level("quarterly_log_100_011_drift", lq, 8, c(1, 0, 0),
    c(0, 1, 1), 4, x = cbind(drift = 1:m4), xnew = cbind(drift = m4 + 1:8)))

# ---- spatialreg::spautolm: standard error of lambda -----------------------
# llprof = returns the profile log likelihood at chosen lambdas; its second
# derivative is the information on lambda with the rest concentrated out.
J <- fromJSON(file.path(here, "spatial_rates_esda_R.json"))
data(columbus, package = "spData")
columbus$w <- columbus$HOVAL / 10
fm <- CRIME ~ INC + HOVAL
out$spautolm <- list()
for (fam in c("SAR", "CAR", "SMA")) for (sty in c("B", "W")) for (w in c(FALSE, TRUE)) {
  if (fam == "CAR" && (sty == "W" || w)) next
  key <- paste("spautolm", fam, sty, w, sep = "_")
  lw <- nb2listw(col.gal.nb, style = sty)
  a <- list(fm, columbus, lw, family = fam, control = list(tol.opt = 1e-14))
  if (w) a$weights <- columbus$w
  prof <- function(l) {
    r <- do.call(spautolm, c(a, list(llprof = c(l, l))))$llprof
    n(r$ll)[1]
  }
  out$spautolm[[key]] <- finish(prof, J[[key]]$lambda, J[[key]]$lambda_se)
}

# ---- splm::spreml ---------------------------------------------------------
# Started at given error parameters with a wide x.tol, spreml returns its log
# likelihood and its GLS coefficients there. A spatial lag is a change of
# variable: the same model of y - lambda W y plus T log |I - lambda W|.
J <- fromJSON(file.path(here, "spatial_panel_serial_R.json"))
d <- rd("spatial_panel_serial.csv")
nr <- 5; nc <- 6; N <- nr * nc; TT <- 8
W <- matrix(0, N, N)
for (i in 1:nr) for (j in 1:nc) {
  a <- (i - 1) * nc + j
  if (j < nc) { W[a, a + 1] <- 1; W[a + 1, a] <- 1 }
  if (i < nr) { W[a, a + nc] <- 1; W[a + nc, a] <- 1 }
}
W <- W / rowSums(W)
W2 <- (W %*% W > 0) * 1; diag(W2) <- 0; W2 <- W2 / rowSums(W2)
slag <- function(v, W) n(matrix(v, TT, N) %*% t(W))
wy <- slag(d$y, W)
splm_at_ols <- function(dd) {
  m <- spreml(y ~ x1 + x2, dd, w = W, w2 = W, errors = "ols")
  list(ll = n(m$logLik), b = n(m$coefficients), vb = n(sqrt(diag(m$vcov))))
}
splm_at <- function(errors, p, lam, w2) {
  dd <- d; dd$y <- d$y - lam * wy
  if (errors == "sem") {  # rho near 0, where x.tol does not hold it: pooled
    # least squares after the change of variable I - rho W (rows of W sum to 1)
    for (v in c("y", "x1", "x2")) dd[[v]] <- dd[[v]] - p * slag(dd[[v]], w2)
    r <- splm_at_ols(dd)
    one <- c(1 - p, 1, 1)
    return(list(ll = r$ll + TT * n(determinant(diag(N) - p * w2)$modulus +
                                   determinant(diag(N) - lam * W)$modulus),
                b = r$b / one, vb = r$vb / one))
  }
  a <- list(y ~ x1 + x2, dd, w = w2, w2 = w2, errors = errors)
  if (length(p)) a <- c(a, list(initval = p))
  if (length(p)) a$x.tol <- 1  # wide enough to stop at the starting point
  m <- do.call(spreml, a)
  if (length(p)) stopifnot(max(abs(n(m$errcomp) - p)) == 0, n(m$logLik) != 0)
  list(ll = n(m$logLik) + TT * n(determinant(diag(N) - lam * W)$modulus),
       b = n(m$coefficients), vb = n(sqrt(diag(m$vcov))))
}
out$spreml <- list()
for (key in setdiff(grep("sem|sr|re|ols", names(J), value = TRUE), c("hess_semsrre", "ols"))) {
  r <- J[[key]]
  lag <- !is.null(r$ar)
  e <- sub("^(lag|w2)_", "", key); w2 <- if (key == "w2_semsrre") W2 else W
  k <- length(r$err)
  split <- function(t) list(p = t[seq_len(k)], lam = if (lag) t[k + 1] else 0)
  f <- function(t) { z <- split(t); splm_at(e, z$p, z$lam, w2)$ll }
  for (eps in c(2e-2, 1e-2, 5e-3, 2e-3)) {  # the widest step at which spreml stays put
    z <- try(finish(f, c(n(unlist(r$err)), if (lag) r$ar),
                    c(n(unlist(r$err_se)), if (lag) r$ar_se), eps = eps, r = 3), silent = TRUE)
    if (!inherits(z, "try-error")) break
  }
  stopifnot(is.list(z)); z$eps <- eps
  at <- split(z$b)
  out$spreml[[key]] <- c(z, list(names = c(names(r$err), if (lag) "lag"),
                                 at = splm_at(e, at$p, at$lam, w2)[c("b", "vb")]))
  message(key, " ", eps)
}
write(toJSON(out, digits = 17, na = "null", auto_unbox = TRUE), file.path(here, "ts_spatial_tight_R.json"))
