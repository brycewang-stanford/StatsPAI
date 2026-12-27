# Options of the closed-form and diagnostic Bayesian functions of statspai.
# Run from this folder. Step 1 writes the data; step 2 is
#   python _generate_opt27_bayes_closed_draws.py
# (the draws of sp.importance_sampling, on which R then works); step 3 is this
# script again.
.libPaths(c(.libPaths(), "~/.statspai-rlib-pc-bayes1"))
suppressMessages({library(jsonlite); library(mvtnorm); library(loo); library(coda)})
set.seed(41)
n <- 48
d <- data.frame(x = round(rnorm(n), 6), z = round(runif(n), 6), a = rep(c("p", "q", "r"), 16),
                id = rep(1:8, each = 6), fold = rep(c("u", "v", "w", "k"), c(10, 13, 16, 9)))
d$y <- round(.4 + .6 * d$x + .5 * (d$a == "q") + rnorm(8, 0, .5)[d$id] + rnorm(n, 0, .8), 6)
write.csv(d, "opt27_bayes_closed.csv", row.names = FALSE)
out <- list()

# highest-density intervals (coda), medians of absolute deviations
S <- cbind(g = round(rgamma(3000, 2), 6), h = round(rnorm(3000), 6))
write.csv(S, "opt27_bayes_closed_chain.csv", row.names = FALSE)
h <- HPDinterval(mcmc(S), prob = .9)
out$hpd <- list(lower = unname(h[, 1]), upper = unname(h[, 2]))
M <- as.matrix(d[, c("x", "z", "y")])
out$mad <- list(columns = unname(apply(M, 2, mad)), rows = unname(apply(M, 1, mad)), all = mad(c(M)))

# statistics of a posterior predictive check
skew <- function(v) mean((v - mean(v))^3) / mean((v - mean(v))^2)^1.5
fs <- list(max = max, median = median, min = min, var = var, skew = skew)
R <- matrix(S[1:2400, 1], ncol = 48, byrow = TRUE)
out$ppc <- lapply(fs, function(f) list(observed = f(d$y), rows = apply(R, 1, f)))

# marginal likelihood of the conjugate regression: y ~ t_a0(X b0, d0 / a0 (I + X B0 X'))
lml <- function(X, V = 4, a0 = 5, d0 = 3) dmvt(d$y, rep(0, n), d0 / a0 * (diag(n) + V * tcrossprod(X)), df = a0, log = TRUE)
out$conjugate <- list(full = lml(cbind(1, d$x, d$z)), small = lml(cbind(1, d$x)))

# one length scale for two regressors: ML under a zero mean
X <- as.matrix(d[, c("x", "z")]); D2 <- as.matrix(dist(X))^2
ll <- function(u) dmvnorm(d$y, rep(0, n), exp(u[2]) * exp(-.5 * D2 / exp(2 * u[1])) + diag(exp(u[3]), n), log = TRUE)
out$gp_fixed <- ll(log(c(.9, 1.3, .5)))
o <- optim(c(0, 0, 0), ll, control = list(fnscale = -1, reltol = 1e-15, maxit = 5000))
for (i in 1:6) { # Newton steps on numerical derivatives
  g <- numDeriv::grad(ll, o$par); H <- numDeriv::hessian(ll, o$par); o$par <- o$par - drop(solve(H, g)) }
out$gp <- list(length = exp(o$par[1]), signal = exp(o$par[2]), noise = exp(o$par[3]), loglik = ll(o$par), grad = max(abs(numDeriv::grad(ll, o$par))))

# K-fold log score of a least-squares fit under stated folds
e <- numeric(n)
for (f in unique(d$fold)) {
  tr <- d$fold != f; m <- lm(y ~ x + z, d[tr, ])
  e[!tr] <- dnorm(d$y[!tr], predict(m, d[!tr, ]), summary(m)$sigma, log = TRUE)
}
m <- lm(y ~ x + z, d); lp <- dnorm(d$y, fitted(m), summary(m)$sigma, log = TRUE)
out$kfold <- list(elpd = sum(e), se = sqrt(n) * sd(e), p = sum(lp - e))

# analysis of variance with a random factor: Cauchy effects, two scales.
# log BF against the mean-only model, integrated over log g
yc <- d$y - mean(d$y); center <- function(Z) scale(Z, scale = FALSE)
Q <- eigen(diag(3) - 1 / 3)$vectors[, 1:2]             # orthonormal contrasts of the three levels
fixed <- center(model.matrix(~ 0 + factor(d$a)) %*% Q)
ran <- center(model.matrix(~ 0 + factor(d$id)))
ig <- function(u, r) .5 * log(r^2 / 2) - lgamma(.5) - .5 * u - r^2 / 2 * exp(-u)  # inverse gamma(1/2, r^2/2) of g, in u = log g
B <- qr.Q(qr(cbind(fixed, ran[, -1])))                # both factors live in nine directions
by <- drop(crossprod(B, yc)); rest <- sum(yc^2) - sum(by^2)
kern <- function(K) { # -1/2 log|I + K| - (n - 1)/2 log(1 - R^2), by the spectrum of K
  e <- eigen(K, symmetric = TRUE); l <- 1 + pmax(e$values, 0)
  -.5 * sum(log(l)) - (n - 1) / 2 * log((rest + sum(drop(crossprod(e$vectors, by))^2 / l)) / sum(yc^2)) }
KF <- tcrossprod(crossprod(B, fixed)); KR <- tcrossprod(crossprod(B, ran))
two <- function(rf, rr) {
  g <- seq(-14, 30, by = .125)
  one <- function(ur) { v <- sapply(g, function(uf) ig(uf, rf) + kern(exp(uf) * KF + exp(ur) * KR)) + ig(ur, rr); max(v) + log(sum(exp(v - max(v)))) }
  v <- sapply(g, one); max(v) + log(sum(exp(v - max(v)))) + 2 * log(.125) }
single <- function(rr) { g <- seq(-20, 60, by = .05)
  v <- sapply(g, function(u) ig(u, rr) + kern(exp(u) * KR)); max(v) + log(sum(exp(v - max(v)))) + log(.05) }
if (file.exists("opt27_bayes_closed_R.json") && !nzchar(Sys.getenv("ANOVA"))) {
  out$anova <- fromJSON("opt27_bayes_closed_R.json")$anova
} else out$anova <- list(wide = two(.5, 1) - single(1), narrow = two(.5, .3) - single(.3))

# bounded parameter: 7 successes of 20 under a Beta(2, 3) prior on (0, 1)
out$beta <- list(mean = 9 / 25, sd = sqrt(9 * 16 / 25^2 / 26), log_integral = lbeta(9, 16),
                 lower = qbeta(.025, 9, 16), median = qbeta(.5, 9, 16), upper = qbeta(.975, 9, 16))

# one change-point, every position equally likely: normal regimes (mean and
# variance change) and binomial regimes with a number of trials
tr <- 5 + (1:n) %% 4; su <- round(tr * plogis(d$x)); s0 <- d$y + 1.5 * (1:n > 20)
mn <- function(v) dmvt(v, rep(.2, length(v)), 1.5 / 2 * (diag(length(v)) + 1 / .5), df = 4, log = TRUE)  # (mean .2, n0 .5, shape 2, scale 1.5)
bb <- function(k, m) sum(lchoose(m, k)) + lbeta(2 + sum(k), 3 + sum(m - k)) - lbeta(2, 3)
posterior <- function(l, first, second) { p <- exp(l - max(l)); p <- p / sum(p)
  list(lml = max(l) + log(mean(exp(l - max(l)))), prob = p, params = c(sum(p * first), sum(p * second))) }
j <- 2:n # the first period of the new regime
pm <- function(v) (.5 * .2 + sum(v)) / (.5 + length(v))
pb <- function(i) (2 + sum(su[i])) / (5 + sum(tr[i]))
out$change <- list(normal = posterior(sapply(j, function(i) mn(s0[1:(i - 1)]) + mn(s0[i:n])),
                                      sapply(j, function(i) pm(s0[1:(i - 1)])), sapply(j, function(i) pm(s0[i:n]))),
                   binomial = posterior(sapply(j, function(i) bb(su[1:(i - 1)], tr[1:(i - 1)]) + bb(su[i:n], tr[i:n])),
                                        sapply(j, function(i) pb(1:(i - 1))), sapply(j, function(i) pb(i:n))))
out$change$series <- list(normal = s0, successes = su, trials = tr)

# importance sampling: the proposal and the draws are given, R weighs them
lp <- function(th) colSums(dnorm(outer(d$y, rep(1, nrow(th))) - outer(rep(1, n), th[, 1]) - outer(d$x, th[, 2]), 0,
  rep(th[, 3], each = n), log = TRUE)) + dnorm(th[, 1], 0, 5, log = TRUE) + dnorm(th[, 2], 0, 5, log = TRUE) - th[, 3] / 2
if (file.exists("opt27_bayes_closed_is.json")) {
  P <- fromJSON("opt27_bayes_closed_is.json", simplifyMatrix = TRUE)
  out$is <- lapply(P, function(p) {
    th <- p$draws; u <- cbind(th[, 1:2], log(th[, 3])); N <- nrow(u)
    lq <- dmvt(u, p$mean, p$inflate^2 * p$cov, df = p$dof, log = TRUE)
    lr <- lp(th) + u[, 3] - lq
    w <- exp(lr - max(lr)); integral <- max(lr) + log(mean(w)); w <- w / sum(w); raw <- w
    ps <- suppressWarnings(psis(lr, r_eff = 1))
    if (p$smooth) { # the smoothing leaves the body of the weights: the median draw ties the two scales
      w <- c(weights(ps, log = FALSE)); i <- order(lr)[N %/% 2]
      sl <- c(weights(ps, log = TRUE, normalize = FALSE)); sl <- sl - sl[i] + lr[i]
      integral <- max(sl) + log(mean(exp(sl - max(sl)))) }
    m <- colSums(w * th)
    t1 <- pmin(raw, 1 / sqrt(N)); t1 <- t1 / sum(t1); mu <- colSums(t1 * u)
    list(mean = m, sd = sqrt(colSums(w * sweep(th, 2, m)^2)), mcse = sqrt(colSums(w^2 * sweep(th, 2, m)^2)),
         ess = 1 / sum(w^2), k = unname(pareto_k_values(ps)), log_integral = integral,
         next_mean = mu, next_cov = crossprod(sweep(u, 2, mu) * sqrt(t1)))
  })
}
write_json(out, "opt27_bayes_closed_R.json", digits = I(17), auto_unbox = TRUE)
