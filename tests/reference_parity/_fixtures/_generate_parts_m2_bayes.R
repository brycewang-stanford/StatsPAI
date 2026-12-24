# References for the Bayesian outputs left out by the earlier fixtures
# (2026-12-24, line m2): log marginal likelihood, proper normal-inverse-gamma
# prior, posterior probabilities and predictive distributions of the conjugate
# models; limits of agreement; quadrature in three parameters; R-squared of
# count models; leave-one-out linear predictor; replicated shares of eleven
# likelihoods; Savage-Dickey ratio at a value other than zero; ABC distances
# scaled by standard deviations.
#
#   Rscript _generate_parts_m2_bayes.R
#   (jsonlite, extraDistr, rstanarm, loo, bayesics, sn; GPL packages are run as
#   black boxes)
suppressMessages({
  library(jsonlite); library(extraDistr); library(rstanarm); library(loo)
  library(bayesics)
})
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0) here <- "."
d <- read.csv(file.path(here, "bayes1_data.csv"))
out <- list(versions = c(list(R = R.version.string), sapply(
  c("extraDistr", "rstanarm", "loo", "bayesics", "sn"),
  function(p) as.character(packageVersion(p)), simplify = FALSE)))

# ---- conjugate models ------------------------------------------------------
cj <- list()
# successes out of trials: the prior predictive of a sequence of binomials that
# share p is a product of one-step-ahead beta-binomials
seq_lml <- function(step, n) sum(sapply(seq_len(n), step))
a <- 2; b <- 3
cs <- c(0, cumsum(d$succ)); cf <- c(0, cumsum(d$trials - d$succ))
A <- a + sum(d$succ); B <- b + sum(d$trials - d$succ)
cj$binomial <- list(
  lml = seq_lml(function(i) dbbinom(d$succ[i], d$trials[i], a + cs[i],
                                    b + cf[i], log = TRUE), nrow(d)),
  prob = pbeta(0.5, A, B) - pbeta(0.4, A, B),
  prob_above = pbeta(0.45, A, B, lower.tail = FALSE),
  pred_pmf = dbbinom(0:6, 6, A, B), pred_cdf = pbbinom(0:6, 6, A, B))
a <- 2; b <- 4
cs <- c(0, cumsum(d$count)); ce <- c(0, cumsum(d$exposure))
A <- a + sum(d$count); B <- b + sum(d$exposure)
# extraDistr::dgpois(x, shape, rate) at unit exposure; exposure rescales the
# rate: count ~ Poisson(lambda e), lambda ~ Gamma(a, b) => mean e lambda ~
# Gamma(a, b / e)
cj$poisson <- list(
  lml = seq_lml(function(i) dgpois(d$count[i], a + cs[i],
        (b + ce[i]) / d$exposure[i], log = TRUE), nrow(d)),
  prob = pgamma(1.5, A, B) - pgamma(1.2, A, B),
  pred_pmf = dgpois(0:8, A, B / 2.5),
  pred_cdf = pgpois(0:8, A, B / 2.5))
a <- 3; b <- 2
ct <- c(0, cumsum(d$duration)); A <- a + nrow(d); B <- b + sum(d$duration)
cj$exponential <- list(
  lml = seq_lml(function(i) dlomax(d$duration[i], 1 / (b + ct[i]),
                                   a + i - 1, log = TRUE), nrow(d)),
  prob = pgamma(0.6, A, B) - pgamma(0.4, A, B),
  pred_pdf = dlomax(c(0.3, 1, 2.5), 1 / B, A),
  pred_cdf = plomax(c(0.3, 1, 2.5), 1 / B, A))
# known standard deviation, prior N(0.5, 2^2)
s <- 1.3; m <- 0.5; v <- 4; ll <- 0
for (y in d$y) {
  ll <- ll + dnorm(y, m, sqrt(v + s^2), log = TRUE)
  p <- 1 / v + 1 / s^2; m <- (m / v + y / s^2) / p; v <- 1 / p
}
cj$normal_known <- list(lml = ll, prob = pnorm(1.2, m, sqrt(v)) - pnorm(0.9, m, sqrt(v)),
  pred_cdf = pnorm(c(-1, 0.7, 2), m, sqrt(v + s^2)))
# unknown variance: mean | v ~ N(0.4, v / 2), v ~ IG(3, 2.5); one-step-ahead
# predictive densities are location-scale t
m <- 0.4; k <- 2; a <- 3; b <- 2.5; ll <- 0
for (y in d$y) {
  ll <- ll + dlst(y, 2 * a, m, sqrt(b / a * (1 + 1 / k)), log = TRUE)
  b <- b + 0.5 * k / (k + 1) * (y - m)^2
  m <- (k * m + y) / (k + 1); k <- k + 1; a <- a + 0.5
}
q <- c(0.025, 0.5, 0.975); sc <- sqrt(b / (a * k))
cj$normal_unknown <- list(
  lml = ll, parameters = c(m, k, a, b),
  mean = c(m, sc * sqrt(2 * a / (2 * a - 2)), qlst(q, 2 * a, m, sc)),
  variance = c(b / (a - 1), b / ((a - 1) * sqrt(a - 2)), qinvgamma(q, a, b)),
  prob_mean = plst(1.2, 2 * a, m, sc) - plst(0.9, 2 * a, m, sc),
  prob_variance = pinvgamma(1.5, a, b) - pinvgamma(1, a, b),
  pred_pdf = dlst(c(-1, 0.7, 2), 2 * a, m, sqrt(b / a * (1 + 1 / k))),
  pred_cdf = plst(c(-1, 0.7, 2), 2 * a, m, sqrt(b / a * (1 + 1 / k))))
out$conjugate <- cj

# ---- limits of agreement from given draws ----------------------------------
set.seed(7)
S <- 40
g <- data.frame(intercept = rnorm(S, 0.5, 0.2), slope = rnorm(S, 1.1, 0.05),
  sd_subject = sqrt(1 / rgamma(S, 6, 2)), sd_method = sqrt(1 / rgamma(S, 9, 3)),
  sd_reference = sqrt(1 / rgamma(S, 9, 5)), rho = runif(S, -0.2, 0.6))
sdd <- with(g, sqrt(sd_subject^2 + sd_method^2 + sd_reference^2 -
                    2 * rho * sd_method * sd_reference))
agr <- function(v) {
  bias <- with(g, intercept + slope * v - v)
  c(v, mean(bias), quantile(bias, c(0.05, 0.95), names = FALSE),
    mean(bias + qnorm(0.025) * sdd), mean(bias + qnorm(0.975) * sdd))
}
out$agreement <- list(draws = g, table = t(sapply(c(-2, 0, 3.5), agr)))

# ---- quadrature, three parameters -------------------------------------------
# y ~ N(b0 + b1 x1, s^2), b0 ~ N(0, 5^2), b1 ~ N(0, 2^2), s ~ half-Cauchy(0, 2).
# The coefficients integrate out in closed form given s, so every posterior
# quantity is a one-dimensional integral over log s.
X <- cbind(1, d$x1); V0 <- diag(c(25, 4)); y <- d$y; n <- length(y)
at <- function(ls) {
  s2 <- exp(2 * ls)
  P <- crossprod(X) / s2 + solve(V0); C <- solve(P); m <- C %*% crossprod(X, y) / s2
  R <- chol(s2 * diag(n) + X %*% V0 %*% t(X))
  z <- backsolve(R, y, transpose = TRUE)
  lm <- -0.5 * sum(z^2) - sum(log(diag(R))) - n / 2 * log(2 * pi)
  list(l = lm + log(2) + dcauchy(exp(ls), 0, 2, log = TRUE) + ls, m = as.numeric(m), C = C)
}
o <- optimize(function(t) at(t)$l, c(-3, 3), maximum = TRUE, tol = 1e-12)
top <- o$objective
int <- function(f) integrate(function(t) sapply(t, function(u) {
  z <- at(u); exp(z$l - top) * f(u, z) }), o$maximum - 1.2, o$maximum + 1.8,
  rel.tol = 1e-13, abs.tol = 0, subdivisions = 2000)$value
Z <- int(function(u, z) 1)
E <- function(f) int(f) / Z
mb <- sapply(1:2, function(j) E(function(u, z) z$m[j]))
m2 <- sapply(1:2, function(j) E(function(u, z) z$C[j, j] + (z$m[j] - mb[j])^2))
ms <- E(function(u, z) exp(u))
qb <- sapply(1:2, function(j) sapply(q, function(p) uniroot(function(c)
  E(function(u, z) pnorm(c, z$m[j], sqrt(z$C[j, j]))) - p,
  mb[j] + c(-6, 6) * sqrt(m2[j]), tol = 1e-13)$root))
cdf_s <- function(c) integrate(function(t) sapply(t, function(u) exp(at(u)$l - top)),
  o$maximum - 1.2, c, rel.tol = 1e-13, abs.tol = 0, subdivisions = 2000)$value / Z
qs <- exp(sapply(q, function(p) uniroot(function(c) cdf_s(c) - p,
  o$maximum + c(-0.8, 0.8), tol = 1e-14)$root))
# joint mode of (b0, b1, log s), with the Jacobian of s: profile over log s
pm <- optimize(function(t) {
  z <- at(t); b <- z$m
  sum(dnorm(y, X %*% b, exp(t), log = TRUE)) + dnorm(b[1], 0, 5, log = TRUE) +
    dnorm(b[2], 0, 2, log = TRUE) + dcauchy(exp(t), 0, 2, log = TRUE) + t
}, c(-3, 3), maximum = TRUE, tol = 1e-12)$maximum
out$quadrature <- list(
  lml = top + log(Z), mean = c(mb, ms),
  sd = c(sqrt(m2), sqrt(E(function(u, z) (exp(u) - ms)^2))),
  quantiles = rbind(t(qb), qs), mode = c(at(pm)$m, exp(pm)),
  # E[b1 / s], E[exp(b1)], P(b1 > 0.6)
  expect = c(E(function(u, z) z$m[2] / exp(u)),
             E(function(u, z) exp(z$m[2] + z$C[2, 2] / 2)),
             E(function(u, z) pnorm(0.6, z$m[2], sqrt(z$C[2, 2]), lower.tail = FALSE))))

# ---- R-squared of count models ----------------------------------------------
cnt <- function(family) {
  f <- stan_glm(count ~ x1, data = d, family = family, chains = 2, iter = 350,
                warmup = 200, seed = 20261224, refresh = 0)
  dr <- as.matrix(f); ep <- posterior_epred(f)
  list(names = colnames(dr), draws = unname(dr),
       # modelled residual variance of a row: the variance of dpois / dnbinom,
       # summed over the support (rstanarm::bayes_R2 refuses count models)
       bayes_R2 = sapply(seq_len(nrow(dr)), function(s) {
         v <- sapply(ep[s, ], function(m) {
           k <- 0:4000
           p <- if (ncol(dr) == 2) dpois(k, m) else dnbinom(k, size = dr[s, 3], mu = m)
           sum(p * (k - m)^2)
         })
         var(ep[s, ]) / (var(ep[s, ]) + mean(v))
       }),
       refused = inherits(try(rstanarm::bayes_R2(f), silent = TRUE), "try-error"),
       residual = as.numeric(rstantools::bayes_R2(ep, y = d$count)))
}
out$bayes_r2 <- list(poisson = cnt(poisson()), negbin = cnt(neg_binomial_2()))

# ---- leave-one-out linear predictor of a fitted model -----------------------
fp <- out$bayes_r2$poisson$draws
eta <- fp %*% t(X)
ll <- t(apply(eta, 1, function(e) dpois(d$count, exp(e), log = TRUE)))
l <- suppressWarnings(loo(ll, r_eff = rep(1, ncol(ll)), save_psis = TRUE))
el <- function(v) as.numeric(E_loo(v, l$psis_object, type = "mean", log_ratios = -ll)$value)
out$loo <- list(linear = el(eta), mean = el(exp(eta)))

# ---- replicated outcomes: share above c, given the parameters ---------------
# P(Y_i > c) at three parameter values per likelihood, averaged over rows, and
# the sampling variance of the average of independent rows
x <- d$x1; ex <- function(p) c(mean(p), sum(p * (1 - p)) / length(p)^2)
ald <- function(c, m, s, tau) ifelse(c < m, 1 - tau * exp((1 - tau) * (c - m) / s),
                                     (1 - tau) * exp(-tau * (c - m) / s))
up <- function(F, ...) F(..., lower.tail = FALSE)
P <- list(
  normal = list(draws = rbind(c(1, .6, .9), c(1.2, .5, 1.4)), c = 1.5,
    f = function(h, c) up(pnorm, c, h[1] + h[2] * x, sqrt(h[3]))),
  t = list(draws = rbind(c(1, .6, .9), c(1.2, .5, 1.4)), c = 2.5, nu = 4,
    f = function(h, c) up(plst, c, 4, h[1] + h[2] * x, sqrt(h[3]))),
  logit = list(draws = rbind(c(.1, 1.5), c(-.4, .7)), c = 0.5,
    f = function(h, c) plogis(h[1] + h[2] * x)),
  probit = list(draws = rbind(c(.1, 1), c(-.4, .7)), c = 0.5,
    f = function(h, c) pnorm(h[1] + h[2] * x)),
  poisson = list(draws = rbind(c(1, -.1), c(.6, .3)), c = 2,
    f = function(h, c) up(ppois, c, exp(h[1] + h[2] * x))),
  negbin = list(draws = rbind(c(1, -.1, .4), c(.6, .3, 1.5)), c = 2,
    f = function(h, c) up(pnbinom, c, size = 1 / h[3], mu = exp(h[1] + h[2] * x))),
  tobit = list(draws = rbind(c(.4, .6, .9), c(.1, .5, 1.4)), c = 0,
    f = function(h, c) up(pnorm, c, h[1] + h[2] * x, sqrt(h[3]))),
  quantile = list(draws = rbind(c(1, .6, .4), c(1.2, .5, .7)), c = 1.8, tau = 0.3,
    f = function(h, c) ald(c, h[1] + h[2] * x, h[3], 0.3)),
  skewnormal = list(draws = rbind(c(1.5, .7, -.5, .7), c(.3, .5, 1.1, .4)), c = 1,
    f = function(h, c) 1 - sn::psn(c, h[1] + h[2] * x, sqrt(h[3]^2 + h[4]),
                                   h[3] / sqrt(h[4]))),
  oprobit = list(draws = rbind(c(.5, -1.2, .3), c(-.3, -.5, .9)), c = 1,
    f = function(h, c) up(pnorm, h[3] - h[1] * x)),
  ologit = list(draws = rbind(c(1.1, -1.7, .3), c(-.3, -.5, .9)), c = 1,
    f = function(h, c) up(plogis, h[3] - h[1] * x)),
  # adjacent-category logit: P(k) proportional to exp(sum_{j<=k} (x b - cut_j))
  acat = list(draws = rbind(c(.5, -.9, -.3), c(-.3, -.5, .9)), c = 1,
    f = function(h, c) { e <- h[1] * x
      p <- cbind(1, exp(e - h[2]), exp(2 * e - h[2] - h[3])); p[, 3] / rowSums(p) }))
out$ppc <- lapply(P, function(p) c(p[setdiff(names(p), "f")],
  list(share = unname(t(apply(p$draws, 1, function(h) ex(p$f(h, p$c))))))))

# ---- Savage-Dickey ratio at beta_j = value ----------------------------------
# beta_j = v is beta_j - v = 0: shift the response by v x_j and the prior mean
# by v, and read bayesics' ratio at zero
sdr <- function(prec, b0, shape, rate, v) {
  X <- cbind(1, d$x1, d$x2)
  one <- function(j) {
    e <- d; e$y <- d$y - v[j] * X[, j]; m <- b0; m[j] <- m[j] - v[j]
    f <- bayesics::lm_b(y ~ x1 + x2, data = e, prior = "conjugate",
      prior_beta_mean = m, prior_beta_precision = prec,
      prior_var_shape = shape, prior_var_rate = rate)
    as.data.frame(bayes_factors(f))[[2]][j]
  }
  list(prior_mean = b0, prior_var = diag(solve(prec)), shape = shape, rate = rate,
       names = c("Intercept", "x1", "x2"), value = v, bf10 = sapply(1:3, one))
}
out$savage_dickey <- list(
  a = sdr(diag(3) / 25, rep(0, 3), 4, 3, c(1, 0.5, -0.4)),
  b = sdr(diag(c(1 / 100, 1 / 4, 1 / 9)), c(0.5, 0.2, -0.1), 6, 2.5, c(0.8, 0.9, 0.3)))

# ---- ABC rejection with standard-deviation scaling --------------------------
# abc::abc always divides by mad(); the same rule with sd() in base R
sims <- read.csv(file.path(here, "bayes2_abc_sims.csv"))
ss <- as.matrix(sims[, c("s_mean", "s_logsd", "s_median")])
tg <- c(0.8, 0.3, 0.7)
rule <- function(sc) {
  dist <- sqrt(rowSums(sweep(sweep(ss, 2, tg), 2, sc, "/")^2))
  which(dist <= sort(dist)[ceiling(0.05 * length(dist))])
}
keep <- rule(apply(ss, 2, sd))
pr <- as.matrix(sims[keep, c("mu", "sigma")])
out$abc_sd <- list(target = tg, sd = unname(apply(ss, 2, sd)), rows = keep,
  mad_rows = rule(apply(ss, 2, mad)), mean = unname(colMeans(pr)),
  sd_post = unname(apply(pr, 2, sd)))

writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE),
           file.path(here, "parts_m2_bayes_R.json"))
cat("ok\n")
