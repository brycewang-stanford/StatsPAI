# Priors and starting rules of the Bayesian and state-space time-series tools that
# no comparison had used (2026-12-27). Packages are run as black boxes.
# Data: opt27_ts_data.csv, tvp_var.csv, tvp_var_sv.csv. Run: Rscript <this file>
.libPaths(c("~/.cache/statspai-refs/Rlib", "~/.statspai-rlib-pc-ts1", "~/.statspai-rlib-pc-ts2",
  "~/.statspai-rlib-pc-ts3", .libPaths()))
suppressPackageStartupMessages({ library(jsonlite); library(KFAS); library(bvartools); library(vars) })
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
setwd(dirname(normalizePath(f)))
D <- read.csv("opt27_ts_data.csv")
pk <- c("KFAS", "bvartools", "vars")
out <- list(versions = c(list(R = R.version.string),
  sapply(pk, function(p) as.character(packageVersion(p)), simplify = FALSE)))

# ---- constant coefficients given the error covariance: KFAS, no innovation ----------
T1 <- as.matrix(read.csv("tvp_var.csv")); n <- nrow(T1); X <- cbind(T1[1:(n - 1), ], 1); S0 <- matrix(c(1.5, .4, -.3, .4, 1.2, .2, -.3, .2, 1.9), 3)
Y <- T1[2:n, ]
m <- SSModel(Y ~ -1 + SSMregression(rep(list(~ -1 + X), 3), type = "distinct", Q = matrix(0, 12, 12), a1 = rep(0, 12), P1 = diag(25, 12), P1inf = matrix(0, 12, 12)), H = S0)
k <- KFS(m, filtering = "state", smoothing = "none"); last <- dim(k$a)[1]
out$sigma0 <- list(S0 = S0, C0 = 25, loglik = as.numeric(logLik(m)), coef = matrix(k$a[last, ], 3, 4, byrow = TRUE),
  se = matrix(sqrt(diag(k$P[, , last])), 3, 4, byrow = TRUE), mid = matrix(k$a[61, ], 3, 4, byrow = TRUE))

# ---- spike and slab in units of the least squares standard errors -----------------------
g <- gen_var(ts(D[, c("y1", "y2")]), p = 2, deterministic = "const")
s <- ssvs_prior(g, semiautomatic = c(.05, 20)); out$ssvs <- list(tau0 = as.numeric(s$tau0), tau1 = as.numeric(s$tau1))

# ---- independent normal-Wishart prior: the mean of the coefficients given the error covariance, and the
# probability that a coefficient of the spike and slab prior is in, both composed ----------------------
Y <- as.matrix(D[2:240, c("y1", "y2")]); X <- cbind(as.matrix(D[1:239, c("y1", "y2")]), 1)
v0 <- cbind(c(.01, .02, 5), c(.03, .04, 6)); S <- matrix(c(1.5, .4, .4, .8), 2)
mean_b <- solve(diag(1 / c(v0)) + kronecker(solve(S), crossprod(X)), c(crossprod(X, Y) %*% solve(S)))
dev <- c(-.4, -.05, .02, .3); inn <- .3 * dnorm(dev, 0, .8); off <- .7 * dnorm(dev, 0, .04)
out$bvar <- list(v0 = v0, S = S, mean = unname(mean_b), dev = dev, prob = inn / (inn + off))

# ---- the training sample of the VAR with drifting coefficients and volatility: vars::VAR and lm() ------
V <- read.csv("tvp_var_sv.csv")[1:40, c("x", "z")]; v <- VAR(V, p = 1, type = "const"); n <- nrow(V)
# the second equation with the first variable of the same date in it: its
# coefficient is minus the free element of A
a <- lm(V$z[2:n] ~ V$x[2:n] + V$x[1:(n - 1)] + V$z[1:(n - 1)])
out$training <- list(b = lapply(coef(v), function(u) unname(u[, 1])), vcov = unname(vcov(v)), sigma = unname(summary(v)$covres),
  a = unname(-coef(a)[2]), va = unname(vcov(a))[2, 2], sd2 = summary(a)$sigma)

# ---- ARMA(2, 1) plus noise started from its stationary law, a random walk from a wide prior ----------------
y <- D$y3; phi <- c(.6, .2); th <- .3; ar <- function(P1) SSModel(y ~ -1 + SSMcustom(Z = matrix(c(1, th), 1), T = matrix(c(phi, 1, 0), 2, byrow = TRUE),
    R = matrix(c(1, 0), 2), Q = matrix(.9), a1 = c(0, 0), P1 = P1, P1inf = matrix(0, 2, 2)), H = .4)
r <- ARMAacf(ar = phi, lag.max = 2); g0 <- .9 / (1 - sum(phi * r[2:3])); P <- g0 * toeplitz(r[1:2]); m <- ar(P); k <- KFS(m)
out$stationary <- list(P1 = P, loglik = as.numeric(logLik(m)), filtered = unname(k$att[c(1, 5, 240), ]), smoothed = unname(k$alphahat[c(1, 5, 240), ]))
# sp.kalman_filter puts the prior before the first innovation, KFAS after it: kappa + Q
w <- D$q; out$wide <- lapply(c(k4 = 1e4, k6 = 1e6), function(kp) { m <- SSModel(w ~ -1 + SSMcustom(Z = matrix(1), T = matrix(1), R = matrix(1), Q = matrix(4), a1 = 0, P1 = matrix(kp + 4), P1inf = matrix(0)), H = 25)
  k <- KFS(m); list(loglik = as.numeric(logLik(m)), smoothed = k$alphahat[c(1, 5, 240), 1], filtered = k$att[c(1, 5, 240), 1]) })
write(toJSON(out, digits = NA, auto_unbox = TRUE), "opt27_ts_more.json")
