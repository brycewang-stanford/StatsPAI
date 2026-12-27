# Log likelihoods and log priors of the samplers in statspai.mcmc at stated
# parameter values, one entry per option value. Composed from density functions
# of R: stats, survival (partial likelihood), mvtnorm, extraDistr, brms.
# Run from this folder: Rscript _generate_opt27_bayes_kernels.R
.libPaths(c(.libPaths(), "~/.statspai-rlib-pc-bayes1"))
suppressMessages({library(jsonlite); library(survival); library(extraDistr)})
set.seed(27)
n <- 36
d <- data.frame(x1 = round(rnorm(n), 6), x2 = round(rnorm(n), 6),
                z = round(runif(n, .5, 2), 6), w = round(rexp(n) + .3, 6))
d$y <- round(.4 + .5 * d$x1 + rnorm(n), 6)
d$m <- rpois(n, 5) + 1
d$s <- rbinom(n, d$m, plogis(.3 + .5 * d$x1))
d$o <- findInterval(.6 * d$x1 + rlogis(n), c(-1, .3, 1.4))
d$count <- rpois(n, exp(.5 + .3 * d$x1))
# survival data with ties, delayed entry and strata
d$entry <- round(runif(n, 0, .4), 1)
d$stop <- round(d$entry + rexp(n) + .2, 1)
d$ev <- rbinom(n, 1, .75)
d$g <- rep(1:2, n / 2)
# repeated events: four intervals per subject
d$id <- rep(1:9, each = 4)
gap <- round(rexp(n) + .05, 4)
d$t1 <- ave(gap, d$id, FUN = cumsum)
d$t0 <- d$t1 - gap
d$tt <- 1:n
write.csv(d, "opt27_bayes_kernels.csv", row.names = FALSE)
d <- read.csv("opt27_bayes_kernels.csv")

X <- cbind(1, d$x1, d$x2)
b <- c(.3, .5, -.2); s2 <- .8
mu <- drop(X %*% b)
ln <- function(...) dnorm(..., log = TRUE)
lt <- function(x, df, loc, sc) dt((x - loc) / sc, df, log = TRUE) - log(sc)
lig <- function(x, a, b) dinvgamma(x, a, b, log = TRUE)
out <- list(b = b, s2 = s2)
flat10 <- sum(ln(b, 0, sqrt(10)))
ig <- lig(s2, 2, 1.5)
put <- function(name, ll, lp) out[[name]] <<- list(ll = ll, lp = lp)

# ---- linear model -------------------------------------------------------
put("coef_prior", sum(lt(d$y, 4, mu, sqrt(s2))),
    ln(b[1], 0, sqrt(10)) + lt(b[2], 3, .1, .5) + dlaplace(b[3], 0, .3, log = TRUE) + ig)
pm <- c(.1, .2, .3)
put("constraint", sum(ln(d$y, mu, sqrt(s2))),
    sum(ln(b, pm, sqrt(10))) - pnorm(.2, pm[2], sqrt(10), lower.tail = FALSE, log.p = TRUE) + ig)
put("constraint_sum", sum(ln(d$y, mu, sqrt(s2))),
    sum(ln(b, pm, sqrt(10))) - pnorm(0, sum(pm[2:3]), sqrt(20), lower.tail = FALSE, log.p = TRUE) + ig)
g <- .4
put("variance_exp", sum(ln(d$y, mu, sqrt(s2 * exp(d$z * g) / d$w))),
    flat10 + ig + ln(g, 0, .5))
put("variance_square", sum(ln(d$y, mu, sqrt(s2 * (1 + d$z * g)^2 / d$w))),
    flat10 + ig + ln(g, 0, .5))
put("variance_flat", sum(ln(d$y, mu, sqrt(s2 * exp(d$z * g) / d$w))), flat10 + ig)
th <- .45
V <- s2 * toeplitz(c(1 + th^2, th, rep(0, n - 2)))
put("ma", mvtnorm::dmvnorm(d$y, mu, V, log = TRUE), flat10 + ig - log(2))
put("tobit", sum(ifelse(d$y <= -.5, pnorm(-.5, mu, sqrt(s2), log.p = TRUE),
    ifelse(d$y >= 1, pnorm(1, mu, sqrt(s2), lower.tail = FALSE, log.p = TRUE),
           ln(d$y, mu, sqrt(s2))))), flat10 + ig)
put("quantile", sum(brms::dasym_laplace(d$y, mu, .7, .3, log = TRUE)), flat10)
put("trials", sum(dbinom(d$s, d$m, plogis(mu), log = TRUE)), sum(ln(b, 0, 2)))

# ---- ordered models -----------------------------------------------------
cuts <- c(-.9, .2, 1.3)
eta <- drop(X[, 2:3] %*% b[2:3])
cum <- function(F) {
  P <- cbind(0, sapply(cuts, function(c) F(c - eta)), 1)
  sum(log(P[cbind(1:n, d$o + 2)] - P[cbind(1:n, d$o + 1)]))
}
sl <- sum(ln(b[2:3], 0, sqrt(10)))
ld <- log(diff(cuts))
out$cuts <- cuts
# priors as densities of the cutpoints
put("cut_prior_var", cum(plogis), sl + ln(-cuts[1], 0, sqrt(10)) + sum(ln(ld, 0, sqrt(.5)) - ld))
put("cut_prior_gap", cum(plogis),
    sl + ln(cuts[1], 0, 1) + sum(dgamma(diff(cuts), 5, scale = .2, log = TRUE)))
# three independent normals cut to increasing order: mass 1/6
put("cut_prior_all", cum(pnorm), sl + sum(ln(cuts, 0, 2)) + log(6))
put("acat", local({
  S <- sapply(0:3, function(j) j * eta - c(0, cumsum(cuts))[j + 1])
  sum(S[cbind(1:n, d$o + 1)] - log(rowSums(exp(S))))
}), sl + ln(cuts[1], .5, 1) + lt(cuts[2], 4, 0, 2) + dlaplace(cuts[3], 0, 1, log = TRUE))

# ---- proportional hazards ------------------------------------------------
bc <- c(.4, -.3); r <- bc[1] * d$x1 + bc[2] * d$x2
pl <- function(ties, form) coxph(form, d, init = bc, ties = ties,
                                 control = coxph.control(iter.max = 0))$loglik[2]
out$bc <- bc
full <- Surv(entry, stop, ev) ~ x1 + x2 + strata(g)
put("cox_coef_prior", pl("efron", full), lt(bc[1], 5, 0, 1) + dcauchy(bc[2], .1, .5, log = TRUE))
put("cox_constraint", pl("breslow", Surv(stop, ev) ~ x1 + x2),
    sum(ln(bc, .2, 1)) - pnorm(0, .2, 1, lower.tail = FALSE, log.p = TRUE))
# constant hazard on (0, 1], (1, 2], (2, Inf): the gamma(2, 3) levels are
# integrated out one by one; regressors in deviations from their means
rc <- r - mean(r); at <- c(0, 1, 2, Inf)
ex <- sapply(1:3, function(j) pmax(0, pmin(d$stop, at[j + 1]) - at[j]))
wh <- findInterval(d$stop, at, left.open = TRUE)
put("cox_piecewise", sum(rc[d$ev == 1]) + sum(sapply(1:3, function(j) {
  k <- sum(d$ev[wh == j]); E <- sum(exp(rc) * ex[, j])
  f <- function(u) exp(k * u - E * exp(u) + dgamma(exp(u), 2, 3, log = TRUE) + u)
  log(integrate(f, -12, 5, rel.tol = 1e-12, subdivisions = 2000)$value)
})), sum(ln(bc, 0, 10)))

# ---- repeated events -----------------------------------------------------
br <- c(-.4, .6); v <- 1.35; er <- br[1] + br[2] * d$x1; sc <- exp(-er / v)
H <- function(t) pweibull(t, v, sc, lower.tail = FALSE, log.p = TRUE)
out$br <- br; out$shape <- v
out$recurrent <- list(
  calendar = d$ev * (dweibull(d$t1, v, sc, log = TRUE) - H(d$t1)) + H(d$t1) - H(d$t0),
  exponential = ifelse(d$ev == 1, dexp(d$t1 - d$t0, exp(er), log = TRUE),
                       pexp(d$t1 - d$t0, exp(er), lower.tail = FALSE, log.p = TRUE)),
  piecewise = local({  # constant on (0, .8], (.8, 2], (2, Inf) of the gap
    lh <- c(-.5, -.2, .3); a <- c(0, .8, 2, Inf); t <- d$t1 - d$t0
    e <- sapply(1:3, function(j) pmax(0, pmin(t, a[j + 1]) - a[j]))
    d$ev * (lh[findInterval(t, a, left.open = TRUE)] + br[2] * d$x1) -
      drop(e %*% exp(lh)) * exp(br[2] * d$x1)
  }))

# ---- nonlinear regression and user-written densities ---------------------
m <- 1.2 * exp(-.4 * d$z)
put("nl_t", sum(brms::dstudent_t(d$y, 3, m, .9, log = TRUE)),
    ln(1.2, 1, 2) + dgamma(.4, 2, 1, log = TRUE) + log(2) + dcauchy(.9, 0, 1, log = TRUE))
# at .6 in every case; the last three are cut by bounds=
q <- .6
out$priors <- c(
  normal = ln(q, 1, 2), t = lt(q, 4, .2, 1.5), cauchy = dcauchy(q, .2, 1.5, log = TRUE),
  laplace = dlaplace(q, .2, 1.5, log = TRUE), uniform = dunif(q, 0, 3, log = TRUE),
  gamma = dgamma(q, 2, rate = 3, log = TRUE), invgamma = lig(q, 2, 3),
  exponential = dexp(q, 1 / 2, log = TRUE), beta = dbeta(q, 2, 3, log = TRUE),
  lognormal = dlnorm(q, .3, .8, log = TRUE), half_normal = dhnorm(q, 1.5, log = TRUE),
  half_cauchy = dhcauchy(q, 1.5, log = TRUE), half_t = dht(q, 4, 1.5, log = TRUE),
  cut_normal = dtnorm(q, 1, 2, 0, 2, log = TRUE),
  cut_gamma = dgamma(q, 2, rate = 3, log = TRUE) - log(diff(pgamma(c(.5, 4), 2, rate = 3))),
  cut_t = lt(q, 4, .2, 1.5) - log(diff(pt((c(0, 1) - .2) / 1.5, 4))))
out$priors <- as.list(out$priors)

# ---- ARMA(1, 1) of the first difference, exact likelihood -----------------
ph <- .5; te <- .3; const <- .1; sv <- 1.4; k <- n - 1
g0 <- sv * (1 + 2 * ph * te + te^2) / (1 - ph^2)
put("arima", mvtnorm::dmvnorm(diff(d$y), rep(const, k),
    g0 * toeplitz(ARMAacf(ph, te, lag.max = k - 1)), log = TRUE),
    ln(const, 0, .5) + ln(ph, .2, .3) + dexp(sv, 1, log = TRUE))

# ---- latent gaussian models ----------------------------------------------
eg <- .2 + .3 * d$x1 - .1 * d$x2; off <- .5 * d$x2
out$gam <- list(eta = eg,
  nbinomial = dnbinom(d$count, size = 1.7, mu = d$w * exp(eg + off), log = TRUE),
  trials = dbinom(d$s, d$m, plogis(eg), log = TRUE))


# priors of the additive model: basis and penalty from mgcv; the penalized
# part has unit average variance over the sample at sd one, the straight line
# and the parametric terms the scale prior_scale * sd(y)
sy <- sd(d$y); scl <- 1.7 * sy; sdf <- .8 * sy
hp <- function(sd, f) f(sd) + log(sd / 2)   # density of log(1 / sd^2)
sm <- mgcv::smoothCon(mgcv::s(x1, bs = "ps", k = 6, m = c(2, 2)), d, absorb.cons = TRUE)[[1]]
B <- sm$X; ev <- eigen(sm$S[[1]], symmetric = TRUE); nz <- ev$values > 1e-9 * ev$values[1]
G <- ev$vectors[, nz] %*% (t(ev$vectors[, nz]) / ev$values[nz])
N <- ev$vectors[, !nz, drop = FALSE]
P <- N %*% crossprod(B %*% N) %*% t(N) / n / scl^2
Q <- sm$S[[1]] * mean(rowSums((B %*% G) * B)) / sdf^2 + P
out$gam_prior <- list(sd = sdf, sigma = .9, cov = B %*% solve(Q, t(B)),
  coef_sd = scl / sd(d$x2),
  smooth = hp(sdf, function(s) dhcauchy(s, 1.5 * sy, log = TRUE)),
  family = hp(.9, function(s) dhnorm(s, .7 * sy, log = TRUE)))

# age-period-cohort model: random walks of order one or two
na <- 6; np <- 5
cell <- expand.grid(p = 1:np, a = 1:na)
cell$c <- cell$p - cell$a; cell$xx <- round(rnorm(nrow(cell)), 6)
cell$pop <- 200 + rpois(nrow(cell), 40)
cell$n <- rbinom(nrow(cell), cell$pop, plogis(-2 + .1 * cell$a))
write.csv(cell, "opt27_bayes_apc.csv", row.names = FALSE)
walk <- function(u, sd, k) {
  D <- diff(diag(length(u)), differences = k)
  sum(ln(drop(D %*% u), 0, sd)) + .5 * determinant(tcrossprod(D))$modulus[1]
}
sds <- c(age = .3, period = .2, cohort = .5, over = .4)
trend <- function(m) { v <- 1:m - (m + 1) / 2; v / sqrt(sum(v^2)) }
ua <- .2 * sin(1:na); up <- cos(1:np); uc <- sin(2 * 1:(na + np - 1))
up <- up - mean(up); uc <- uc - mean(uc)
uo <- .3 * cos(1:nrow(cell)); bx <- .25
pc <- function(sd, u, a) hp(sd, function(s) dexp(s, -log(a) / u, log = TRUE))
apc <- function(k, drift, over) {
  if (k == 2 && drift == "cohort") up <- up - sum(up * trend(np)) * trend(np)
  if (k == 2 && drift == "period") uc <- uc - sum(uc * trend(length(uc))) * trend(length(uc))
  eta <- ua[cell$a] + up[cell$p] + uc[cell$c + na] + bx * cell$xx + (if (over) uo else 0)
  list(period = up, cohort = uc,
    field = ln(bx, 0, sqrt(.5)) + walk(ua, sds[1], k) + walk(up, sds[2], k) +
      walk(uc, sds[3], k) + (if (over) sum(ln(uo, 0, sds[4])) else 0),
    hyper = sum(sapply(sds[1:(3 + over)], pc, u = .5, a = .1)),
    ll = dbinom(cell$n, cell$pop, plogis(eta), log = TRUE))
}
out$apc <- list(sds = unname(sds), age = ua, over = uo, x = bx,
  order1 = apc(1, "cohort", FALSE), cohort = apc(2, "cohort", FALSE),
  period = apc(2, "period", FALSE), over_period = apc(2, "period", TRUE))

write_json(out, "opt27_bayes_kernels_R.json", digits = I(17), auto_unbox = TRUE)
