# Reference for sp.arimax and sp.arima_outliers: TSA::arimax, detectAO, detectIO.
# Run in this folder with TSA and jsonlite installed:  Rscript _generate_arimax.R
# TSA's optimiser stops early; each model is restarted from its own answer until
# the log likelihood stops rising. (arimax ignores kappa=, so its prior for the level
# of a differenced series is N(0, 1e6 sigma2); w starts near 0 to make that harmless.)
# polish() then takes the same likelihood function (arimax() returns it at init=
# when optim is allowed no iterations) to its maximum, by Newton steps on
# extrapolated differences, and inverts its Hessian. The differenced models are
# polished on the differenced series and inputs, where no prior is needed.
suppressMessages({library(TSA); library(jsonlite); library(numDeriv)})
set.seed(42)
n <- 160
x <- as.numeric(arima.sim(list(ar = .6), n)); x <- round(x - mean(x), 6)
I <- 1 * (seq(n) == 90)
e <- as.numeric(arima.sim(list(ar = .5, ma = .3), n))
u <- stats::filter(.8 * x + .4 * c(0, x[-n]), .55, method = "recursive")
v <- stats::filter(4 * I, .7, method = "recursive")
y <- 10 + as.numeric(u) + as.numeric(v) + e
y[40] <- y[40] + 5
y <- round(y, 6)
cy <- cumsum(y - 10)
# a seasonal series with a permanent and a transitory intervention
w <- as.numeric(log(AirPassengers)); m <- length(w)
P <- 1 * (seq(m) == 100)
w <- round(w - 0.2 * as.numeric(stats::filter(P, .8, method = "recursive")) - 4.8, 8)

fit <- function(..., init = NULL) {
  ctl <- list(reltol = 1e-15, maxit = 5000)
  f <- arimax(..., method = "ML", init = init, optim.control = ctl)
  for (k in 1:15) {
    k0 <- length(coef(f))
    ctl$ndeps <- rep(if (k %% 2) 1e-4 else 1e-5, k0)
    g <- try(arimax(..., method = "ML", init = as.numeric(coef(f)),
                    optim.control = ctl), silent = TRUE)
    if (inherits(g, "try-error")) next
    done <- abs(g$loglik - f$loglik) < 1e-11
    if (g$loglik > f$loglik) f <- g
    if (done && k > 3) break
  }
  list(coef = as.numeric(coef(f)), names = names(coef(f)),
       se = as.numeric(sqrt(diag(f$var.coef))), loglik = f$loglik,
       sigma2 = f$sigma2, residuals = as.numeric(residuals(f)))
}
I2 <- data.frame(I = I); X2 <- data.frame(x = x)
out <- list(
  two_inputs = fit(y, order = c(1, 0, 1), xtransf = data.frame(x = x, I = I),
                   transfer = list(c(1, 1), c(1, 0))),
  denominator = fit(y, order = c(1, 0, 0), xtransf = X2, transfer = list(c(1, 0))),
  denominator2 = fit(y, order = c(1, 0, 0), xtransf = X2, transfer = list(c(2, 0))),
  pulse = fit(y, order = c(1, 0, 0), xtransf = I2, transfer = list(c(1, 0)),
              # from its own start TSA stops 3e-4 lower
              init = c(.795, 9.842, .834, 4.937), transform.pars = FALSE),
  io = fit(y - 10, order = c(1, 0, 1), io = c(40), include.mean = FALSE),
  io_differenced = fit(cy, order = c(0, 1, 1), io = c(40)),
  seasonal = fit(w, order = c(0, 1, 1), seasonal = list(order = c(0, 1, 1), period = 12),
                 xtransf = data.frame(P = P, P = P), transfer = list(c(0, 0), c(1, 0)))
)
polish <- function(b, se, ...) {
  f <- function(b) arimax(..., method = "ML", init = b, transform.pars = FALSE,
                          optim.control = list(maxit = 0, reltol = 1e-15))$loglik
  for (k in 1:3) {
    u <- function(z) f(b + z * se)
    H <- hessian(u, 0 * b, method.args = list(eps = 3e-2, d = 1e-1, r = 5))
    g <- grad(u, 0 * b, method.args = list(eps = 1e-2, d = 5e-2, r = 5))
    step <- -solve(H, g); b <- b + step * se
    if (max(abs(step)) < 1e-7) break
  }
  list(coef = b, se = se * sqrt(diag(solve(-H))), loglik = f(b))
}
go <- function(k, ...) polish(out[[k]]$coef, out[[k]]$se, ...)
dw <- diff(diff(w), 12); dP <- diff(diff(P), 12)
polished <- list(
  two_inputs = go("two_inputs", y, order = c(1, 0, 1), xtransf = data.frame(x = x, I = I),
                  transfer = list(c(1, 1), c(1, 0))),
  denominator = go("denominator", y, order = c(1, 0, 0), xtransf = X2, transfer = list(c(1, 0))),
  denominator2 = go("denominator2", y, order = c(1, 0, 0), xtransf = X2, transfer = list(c(2, 0))),
  pulse = go("pulse", y, order = c(1, 0, 0), xtransf = I2, transfer = list(c(1, 0))),
  io = go("io", y - 10, order = c(1, 0, 1), io = c(40), include.mean = FALSE),
  io_differenced = go("io_differenced", diff(cy), order = c(0, 0, 1), io = c(39), include.mean = FALSE),
  seasonal = go("seasonal", dw, order = c(0, 0, 1), seasonal = list(order = c(0, 0, 1), period = 12),
                xtransf = data.frame(P = dP, P = dP), transfer = list(c(0, 0), c(1, 0)),
                include.mean = FALSE))
det <- function(y, order, seasonal = list(order = c(0, 0, 0), period = NA)) {
  # the default difference step of optim (1e-3) stops 1e-6 off the maximum
  k <- sum(order[-2], seasonal$order[-2]) + (order[2] == 0)
  f <- stats::arima(y, order = order, seasonal = seasonal, method = "ML",
                    optim.control = list(reltol = 1e-16, ndeps = rep(1e-5, k)))
  r <- list()
  for (rb in c(TRUE, FALSE)) {
    invisible(capture.output({a <- detectAO(f, robust = rb); i <- detectIO(f, robust = rb)}))
    key <- if (rb) "robust" else "ml"
    r[[key]] <- list(ao = if (is.list(a) || is.data.frame(a)) as.list(as.data.frame(a)) else NULL,
                     io = if (is.list(i) || is.data.frame(i)) as.list(as.data.frame(i)) else NULL)
  }
  r
}
det_all <- list(ar1 = det(y, c(1, 0, 0)), arma11 = det(y, c(1, 0, 1)), ima = det(cy, c(0, 1, 1)),
                seasonal = det(w, c(0, 1, 1), list(order = c(0, 1, 1), period = 12)))
write_json(list(versions = list(R = as.character(getRversion()), TSA = as.character(packageVersion("TSA"))),
                data = list(y = y, x = x, cy = cy, w = w), fits = out, polished = polished,
                outliers = det_all),
           "arimax_tsa.json", digits = NA, auto_unbox = TRUE, pretty = FALSE)
