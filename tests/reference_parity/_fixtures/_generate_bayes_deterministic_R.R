# The parts of the samplers that carry no Monte Carlo error: likelihoods and
# conditional posterior moments at stated parameter values, and the ANOVA
# Bayes factors by cubature.  Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_bayes_deterministic_R.R
# Requires KFAS, mvtnorm, cubature, jsonlite.  Writes bayes_deterministic_R.json.
suppressMessages({library(KFAS); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
rd <- function(f) read.csv(file.path(here, f))
out <- list()

# ---- likelihoods --------------------------------------------------------
d <- rd("bayes_mvn_data.csv")
S3 <- matrix(c(1.1, .4, .2, .4, 1.9, .6, .2, .6, 1.4), 3)
b <- c(1.7, .3, .8)
out$mvn <- list(b = b, S = S3, loglik = sapply(seq_len(nrow(d)), function(i)
  mvtnorm::dmvnorm(as.numeric(d[i, c("y1", "y2", "y3")]), b[1] + b[2] * 0:2 + b[3] * d$x[i], S3, log = TRUE)))

d <- rd("bayes_heckman_data.csv")
b <- c(.6, .5); g <- c(.3, .4, .7); s <- 1.3; r <- .45
mu <- b[1] + b[2] * d$x; zg <- g[1] + g[2] * d$x + g[3] * d$z
out$heckman <- list(b = b, g = g, sigma = s, rho = r, loglik = ifelse(d$s == 1,
  dnorm(d$y, mu, s, log = TRUE) + pnorm((zg + r * (d$y - mu) / s) / sqrt(1 - r^2), log.p = TRUE),
  pnorm(-zg, log.p = TRUE)))

d <- rd("bayes_recurrent_data.csv")
u <- .4 * sin(seq_along(unique(d$id))); v <- 1.35
eta <- -.4 + .6 * d$x + u[match(d$id, unique(d$id))]
gap <- d$stop - d$start; sc <- exp(-eta / v)
out$recurrent <- list(shape = v, eta = eta, loglik = ifelse(d$event == 1,
  dweibull(gap, v, sc, log = TRUE), pweibull(gap, v, sc, lower.tail = FALSE, log.p = TRUE)))

y <- rd("bayes_garch_dem2gbp.csv")$y
th <- c(omega = .03, alpha = .21, beta = .68, nu = 6.4)
h <- numeric(length(y)); e2 <- 0; h0 <- 0
for (t in seq_along(y)) { h[t] <- th[1] + th[2] * e2 + th[3] * h0; e2 <- y[t]^2; h0 <- h[t] }
z <- sqrt(h * (th[4] - 2) / th[4])
out$garch <- list(theta = unname(th), loglik = sum(dt(y / z, th[4], log = TRUE) - log(z)))

raw <- fromJSON(file.path(here, "bayes_gam_data.json"))
eta <- .3 + .5 * sin(4 * raw$x) + .2 * raw$z
out$gam <- list(eta = eta, poisson = dpois(raw$y, exp(eta), log = TRUE),
                binomial = dbinom(raw$b, 1, plogis(eta), log = TRUE))
a <- fromJSON(file.path(here, "bayes_apc_R.json"))$data
eta <- -3 + .1 * sin(a$a) - .05 * a$p
out$apc <- list(eta = eta, loglik = dpois(a$y, a$n * exp(eta), log = TRUE))
x <- sin(1:40); y <- round(1 + .5 * x + .7 * cos(3 * (1:40)), 6)
out$regress <- list(x = x, y = y, b = c(.9, .6), s2 = .5, df = 4,
                    loglik = sum(dt((y - .9 - .6 * x) / sqrt(.5), 4, log = TRUE) - .5 * log(.5)))

# ---- dynamic factor model: smoothed factors at given parameters -------------
set.seed(3); TT <- 30
Y <- round(matrix(rnorm(TT * 5), TT) + outer(sin(1:TT / 4), c(1, .8, .5, .3, .9)), 6)
Y[4, 2] <- NA; Y[11, ] <- NA
Lam <- rbind(c(1, 0), c(.7, 1), c(.4, -.3), c(.2, .5), c(.9, .1))
P1 <- matrix(c(.5, .1, -.2, .4), 2); P2 <- matrix(c(.2, 0, .1, -.1), 2)
s2 <- c(.6, .9, 1.1, .7, .5); q2 <- c(.8, 1.2)
smooth <- function(P1inf, P1) {
  Tm <- rbind(cbind(P1mat, P2), cbind(diag(2), matrix(0, 2, 2)))
  m <- SSModel(Y ~ -1 + SSMcustom(Z = cbind(Lam, matrix(0, 5, 2)), T = Tm, R = rbind(diag(2), matrix(0, 2, 2)),
                                  Q = diag(q2), a1 = rep(0, 4), P1 = P1, P1inf = P1inf), H = diag(s2))
  KFS(m, smoothing = "state")$alphahat[, 1:2]
}
P1mat <- P1
zero <- matrix(0, 4, 4)
out$dfm <- list(Y = Y, Lam = Lam, P1 = P1, P2 = P2, s2 = s2, q2 = q2,
                # factors before the sample fixed at zero: f_1 is its own shock
                zero = unname(smooth(zero, diag(c(q2, 0, 0)))))

# ---- cointegration space: the two normal conditionals -----------------------
set.seed(5); TT <- 60; K <- 3
w <- apply(matrix(rnorm((TT + 2) * K), ncol = K), 2, cumsum); w[, 2] <- w[, 1] + rnorm(TT + 2, sd = .5)
w <- round(w, 6); dw <- diff(w)
dY <- dw[-1, ]; L <- w[2:(TT + 1), ]; Z <- cbind(dw[1:TT, ], 1)
be <- qr.Q(qr(matrix(c(1, -1, .2), 3))); Sg <- crossprod(dY) / TT; Si <- solve(Sg); nu <- 10; gp <- .1
sq <- function(A) { e <- eigen(A, symmetric = TRUE); e$vectors %*% (sqrt(e$values) * t(e$vectors)) }
X <- cbind(L %*% be, Z)
V <- kronecker(Si, crossprod(X)) + diag(rep(c(1 / nu, rep(gp, ncol(Z))), K) * 0)
pr <- matrix(0, ncol(X), ncol(X)); pr[1, 1] <- 1 / nu
V <- kronecker(Si, crossprod(X) + pr) + diag(rep(c(0, rep(gp, ncol(Z))), K))
C <- matrix(solve(V, c(t(X) %*% dY %*% Si)), ncol(X))
al <- t(C[1, , drop = FALSE]); Gam <- C[-1, ]
A <- al %*% solve(sq(crossprod(al)))
W <- kronecker(t(A) %*% Si %*% A, crossprod(L) + diag(K) / nu)
B <- matrix(solve(W, c(t(L) %*% (dY - Z %*% Gam) %*% Si %*% A)), K)
out$vecm <- list(dY = dY, L = L, Z = Z, beta = be, Sigma = Sg, nu = nu, g_prec = gp, Gamma = Gam, Pi = A %*% t(B))

# ---- ANOVA Bayes factors: the g's integrated by cubature ----------------------
tooth <- as.data.frame(fromJSON(file.path(here, "bayes_factor_tests.json"))$tooth)
yc <- tooth$len - mean(tooth$len); N <- length(yc)
fac <- function(f) { Z <- model.matrix(~ 0 + factor(f)); a <- ncol(Z)
  Q <- eigen(diag(a) - 1 / a, symmetric = TRUE)$vectors[, seq_len(a - 1), drop = FALSE]
  X <- Z %*% Q; sweep(X, 2, colMeans(X)) }
cont <- function(v) { v <- v - mean(v); matrix(v / sqrt(mean(v^2)), ncol = 1) }
bf <- function(blocks, scale) {
  XX <- do.call(cbind, blocks); id <- rep(seq_along(blocks), sapply(blocks, ncol))
  f <- function(tm) apply(tm, 2, function(t) {   # t = log g
    M <- crossprod(XX) + diag(exp(-t)[id], ncol(XX))
    ld <- determinant(M)$modulus + sum(t[id])
    q <- sum(yc^2) - sum(crossprod(XX, yc) * solve(M, crossprod(XX, yc)))
    exp(-.5 * ld - (N - 1) / 2 * log(q / sum(yc^2)) - shift +
          sum(log(scale) - .5 * log(2 * pi) - .5 * t - scale^2 / (2 * exp(t))))
  })
  shift <- 0
  k <- length(blocks)
  top <- optim(rep(0, k), function(t) -log(f(matrix(t, k)))); shift <- -top$value
  r <- cubature::hcubature(function(m) matrix(f(m), 1), rep(-12, k), rep(45, k), tol = 1e-9,
                           maxEval = 4e6, vectorInterface = TRUE)
  log(r$integral) + shift
}
A1 <- fac(tooth$supp); A2 <- fac(tooth$dose)
out$anova <- list(supp = bf(list(A1), .5), dose = bf(list(A2), .5), both = bf(list(A1, A2), c(.5, .5)),
                  covariate = bf(list(A1, cont(tooth$dose)), c(.5, sqrt(2) / 4)))
write(toJSON(out, digits = I(17), auto_unbox = TRUE, na = "null"), file.path(here, "bayes_deterministic_R.json"))
