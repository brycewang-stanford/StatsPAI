# The parts without simulation error of the Bayesian time-series models, for the
# options that no comparison had used (2026-12-27). Packages are run as black
# boxes. Data: opt27_ts_data.csv, var_dynamic_data.csv. Run: Rscript <this file>
.libPaths(c("~/.cache/statspai-refs/Rlib", "~/.statspai-rlib-pc-ts1", "~/.statspai-rlib-pc-ts2",
  "~/.statspai-rlib-pc-ts3", .libPaths()))
suppressPackageStartupMessages({ library(jsonlite); library(KFAS); library(rugarch) })
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
setwd(dirname(normalizePath(f)))
D <- read.csv("opt27_ts_data.csv")
pk <- c("KFAS", "rugarch")
out <- list(versions = c(list(R = R.version.string),
  sapply(pk, function(p) as.character(packageVersion(p)), simplify = FALSE)))

# ---- unobserved components: the likelihood of KFAS at given parameters ---------
y <- D$q[1:80]; par <- list(irregular = .8, trend = 1.6, slope = .3, cycle = 2.1, drift = .7)
m0 <- 495; v0 <- 40
like <- function(trend, cycle, irregular, start) {
  two <- trend %in% c("smooth", "lltrend"); kt <- if (two) 2 else 1; p <- c(none = 0, ar1 = 1, ar2 = 2)[[cycle]]
  dr <- trend == "rwdrift"; m <- kt + p + dr; T <- matrix(0, m, m); Q <- P <- matrix(0, m, m); a <- rep(0, m); Z <- matrix(0, 1, m)
  Z[1] <- 1; Q[1, 1] <- par$trend^2; a[1:kt] <- m0; diag(P)[1:kt] <- v0
  if (trend == "smooth") { T[1, 1:2] <- c(2, -1); T[2, 1] <- 1 } else T[1, 1] <- 1
  if (trend == "lltrend") { T[1, 2] <- T[2, 2] <- 1; Q[2, 2] <- par$slope^2; a[2] <- m0 }
  if (dr) { T[1, m] <- T[m, m] <- 1; a[m] <- par$drift }
  if (p) { phi <- if (p == 1) .6 else c(1.1, -.5); i <- kt + 1; Z[i] <- 1; T[i, kt + 1:p] <- phi; Q[i, i] <- par$cycle^2
    if (p == 2) T[i + 1, i] <- 1
    # var(c_t) and cov(c_t, c_{t-1}) from the theoretical autocorrelations
    if (start == "stationary") { r <- ARMAacf(ar = phi, lag.max = 2); g <- par$cycle^2 / (1 - sum(phi * r[2:(p + 1)]))
      P[kt + 1:p, kt + 1:p] <- g * toeplitz(r[1:p]) } }
  # KFAS starts at the first date, the model one period before
  mod <- SSModel(y ~ -1 + SSMcustom(Z = Z, T = T, R = diag(m), Q = Q, a1 = drop(T %*% a), P1 = T %*% P %*% t(T) + Q,
                                    P1inf = matrix(0, m, m)), H = if (irregular) par$irregular^2 else 0)
  as.numeric(logLik(mod)) }
g <- expand.grid(trend = c("rwalk", "rwdrift", "smooth", "lltrend"), cycle = c("none", "ar1", "ar2"),
                 irregular = c(TRUE, FALSE), start = c("stationary", "zero"), stringsAsFactors = FALSE)
g <- g[!(g$cycle == "none" & (g$start == "zero" | !g$irregular)), ]
g$ll <- mapply(like, g$trend, g$cycle, g$irregular, g$start)
out$ucm <- list(par = par, initial = c(m0, v0), rows = g,
  prior = list(phi = sum(dnorm(c(1.1, -.5), c(1, -.3), sqrt(c(.2, .1)), log = TRUE)), drift = dnorm(.7, .5, 2, log = TRUE),
            phi0 = sum(dnorm(c(1.1, -.5), c(0, 0), 1, log = TRUE)), drift0 = dnorm(.7, 0, 5, log = TRUE)))

# ---- ARCH(2) with a regressor: the likelihood given the first two values ----------
r <- D$r1 * 100; x <- as.matrix(D$x1); w <- c(2 / 3, 1 / 3)
arch <- function(dist, k = 1, shape = NULL) {
  fx <- c(list(mu = .05, mxreg1 = -.08, omega = .3 * k, alpha1 = .24 * k, alpha2 = .12 * k), if (!is.null(shape)) list(shape = shape))
  s <- ugarchspec(variance.model = list(model = "sGARCH", garchOrder = c(2, 0)), distribution.model = dist, fixed.pars = fx,
                  mean.model = list(armaOrder = c(0, 0), include.mean = TRUE, external.regressors = x))
  -sum(ugarchfilter(s, r)@filter$log.likelihoods[-(1:2)]) }
# an unscaled t with 5 degrees of freedom has the variance 5/3 times its squared scale
out$arch <- list(weights = w, normal = -arch("norm"), t = -arch("std", 1, 7), t_scale = -arch("std", 5 / 3, 5))
out$garch_prior <- list(
  mean = sum(dnorm(c(.05, -.08), .1, .5, log = TRUE)), mean0 = sum(dnorm(c(.05, -.08), 0, 1e4, log = TRUE)),
  nu = dexp(7 - 2, .3, log = TRUE), nu0 = dexp(7 - 2, .01, log = TRUE), nu_scale = dexp(5, .3, log = TRUE))

# ---- error correction: given beta a regression; beta's kernel and the conditional
# means of the loadings and of the short run, from lm() ----------------------------------
V <- as.matrix(read.csv("var_dynamic_data.csv")[, c("p", "q", "r")]); n <- nrow(V); X <- as.matrix(D[1:n, c("x1", "x2")])
quarter <- 1:n; S4 <- sapply(1:3, function(s) as.numeric((quarter - 1) %% 4 == s - 1) - 1 / 4)
B1 <- cbind(c(1, -.8, .3)); B1b <- cbind(c(1, -.5, .1)); B2 <- cbind(c(1, 0, -.6), c(0, 1, .4)); B2b <- cbind(c(1, 0, -.2), c(0, 1, .1))
vecm <- function(trend, lags, B, extra = NULL, more = 0) {
  dY <- diff(V)[(lags + 1):(n - 1), ]; T <- nrow(dY); at <- (lags + 2):n
  L <- V[at - 1, ]; Z <- if (lags) do.call(cbind, lapply(1:lags, function(j) V[at - j, ] - V[at - j - 1, ]))
  if (!is.null(extra)) Z <- cbind(Z, extra[at, ])
  if (trend %in% c("c", "rt", "ct")) Z <- cbind(Z, rep(1, T)); if (trend == "ct") Z <- cbind(Z, 1:T)
  if (trend == "rc") { L <- cbind(L, 1); B <- rbind(B, more) }; if (trend == "rt") { L <- cbind(L, 1:T - 1); B <- rbind(B, more) }
  W <- cbind(L %*% B, Z); m <- lm(dY ~ W - 1); S <- crossprod(residuals(m)); k <- ncol(W); K <- ncol(dY)
  # sigma, alpha and the short run integrated out under |Sigma|^{-(K + 1) / 2}
  list(ll = -K / 2 * as.numeric(determinant(crossprod(W))$modulus) - (T - k) / 2 * as.numeric(determinant(S)$modulus),
       coef = unname(coef(m)), T = T) }
cases <- list(n = list("n", 1, 1), rc = list("rc", 1, 1), c = list("c", 1, 1), rt = list("rt", 1, 1), ct = list("ct", 1, 1),
  lag3 = list("c", 3, 1), lag0 = list("c", 0, 1), rank2 = list("rc", 2, 2), exog = list("c", 1, 1, X), season = list("c", 1, 1, S4),
  both = list("rt", 2, 2, cbind(X, S4)))
out$vecm <- lapply(cases, function(k) { e <- if (length(k) > 3) k[[4]]; two <- k[[3]] == 2
  a <- vecm(k[[1]], k[[2]], if (two) B2 else B1, e, if (two) c(.2, -.1) else .2)
  b <- vecm(k[[1]], k[[2]], if (two) B2b else B1b, e, if (two) c(.1, .3) else -.1)
  list(gap = a$ll - b$ll, coef = a$coef, T = a$T) })
out$vecm_prior <- list(normal = sum(dnorm(c(-.8, .3), c(-1, 0), sqrt(c(.04, .09)), log = TRUE)) - sum(dnorm(c(-.5, .1), c(-1, 0), sqrt(c(.04, .09)), log = TRUE)))

# ---- the prior of the space centred on given columns: the loadings and the short run
# given beta and Sigma, then beta given them, from the full Kronecker systems ---------------
lags <- 2; dY <- diff(V)[(lags + 1):(n - 1), ]; at <- (lags + 2):n; T <- nrow(dY); L <- cbind(V[at - 1, ], 1)
Z <- do.call(cbind, lapply(1:lags, function(j) V[at - j, ] - V[at - j - 1, ])); H <- cbind(c(1, -1, 0, 0), c(0, 1, -1, 0)); tau <- .2; nu <- 4
PH <- H %*% solve(crossprod(H)) %*% t(H); P <- PH + tau * (diag(4) - PH); Pi1 <- solve(P); s2 <- c(1.5, .7, 1.1); Sg <- diag(s2) + .2
bt <- qr.Q(qr(rbind(B2, c(.2, -.1)))); K <- 3; kz <- ncol(Z)
W <- cbind(L %*% bt, Z); pr <- matrix(0, 2 + kz, 2 + kz); pr[1:2, 1:2] <- t(bt) %*% Pi1 %*% bt / nu; g0 <- c(0, 0, rep(1 / 50, kz))
A <- solve(kronecker(solve(Sg), crossprod(W) + pr) + kronecker(diag(K), diag(g0)), as.numeric(crossprod(W, dY) %*% solve(Sg)))
A <- matrix(A, 2 + kz, K); al <- t(A[1:2, ]); G <- A[-(1:2), ]
e <- eigen(crossprod(al)); As <- al %*% e$vectors %*% diag(1 / sqrt(e$values)) %*% t(e$vectors)
Bs <- solve(kronecker(t(As) %*% solve(Sg) %*% As, crossprod(L) + Pi1 / nu), as.numeric(crossprod(L, dY - Z %*% G) %*% solve(Sg) %*% As))
out$space <- list(center = H, tau = tau, shrink = nu, coef_var = 50, scale = Sg, beta = bt, Gamma = G, Pi = As %*% t(matrix(Bs, 4, 2)))
write(toJSON(out, digits = NA, auto_unbox = TRUE), "opt27_ts_bayes.json")
