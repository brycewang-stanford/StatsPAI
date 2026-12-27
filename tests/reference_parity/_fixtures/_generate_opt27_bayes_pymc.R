# Log joint densities of the PyMC models of statspai.bayes at stated parameter
# values, one entry per setting of the priors and model options. Composed from
# the density functions of base R and extraDistr (half-normal, Dirichlet).
# The scales carry a decimal (3.1, not 3): PyMC takes the logarithm of a scale that
# single precision holds exactly in single precision, a constant of the density
# that no draw sees.
# Run from this folder: Rscript _generate_opt27_bayes_pymc.R
.libPaths(c(.libPaths(), "~/.statspai-rlib-pc-bayes1"))
suppressMessages({library(jsonlite); library(extraDistr)})
set.seed(2027)
n <- 60
d <- data.frame(id = rep(1:15, each = 4), t = rep(1:4, 15),
                x = round(rnorm(n), 6), z = round(rnorm(n), 6), z2 = round(rnorm(n), 6))
d$treat <- (d$id <= 8) * 1; d$post <- (d$t >= 3) * 1
d$cohort <- ifelse(d$id <= 4, 1, ifelse(d$id <= 8, 2, 0))
d$c <- round(.8 * d$z + rnorm(n), 6); d$D <- (d$z + .4 * d$x + rnorm(n) > 0) * 1
d$run <- round(runif(n, -1, 1), 6); d$up <- (runif(n) < .2 + .6 * (d$run >= .1)) * 1
d$y <- round(1 + .5 * d$c + .3 * d$x + rnorm(n), 6); d$clock <- cumsum(rpois(n, 1) + 1)
write.csv(d, "opt27_bayes_pymc.csv", row.names = FALSE)
N <- function(x, m, s) sum(dnorm(x, m, s, log = TRUE))
H <- function(x, s) sum(dhnorm(x, s, log = TRUE))
out <- list()
put <- function(name, at, logp) out[[name]] <<- list(at = at, logp = logp)

# ---- bayes_did ----------------------------------------------------------
# prior_ate = (.3, 2.1), unit 3.1, time 4.1, noise 6.1, covariates 7.1
b <- list(intercept = .4, beta_treat = -.2, beta_post = .3, tau = .5, beta_cov = I(.25), sigma = .9)
DID <- d$treat * d$post
put("did_plain", b, N(c(b$intercept, b$beta_treat, b$beta_post, b$beta_cov), 0, 7.1) + N(b$tau, .3, 2.1) +
  H(b$sigma, 6.1) + N(d$y, b$intercept + b$beta_treat * d$treat + b$beta_post * d$post + b$tau * DID + b$beta_cov * d$x, b$sigma))
b <- list(intercept = .4, beta_treat = -.2, sigma_unit = .6, alpha_unit = round(sin(1:15), 6),
          sigma_time = .4, gamma_time = round(cos(1:4), 6), tau_cohort = c(-.1, .5, .8), sigma = .9)
# row by row the cohort's own effect; the never treated have a label of their own
co <- b$tau_cohort[match(d$cohort, c(0, 1, 2))]
put("did_panel", b, N(c(b$intercept, b$beta_treat), 0, 7.1) + H(b$sigma_unit, 3.1) + N(b$alpha_unit, 0, b$sigma_unit) +
  H(b$sigma_time, 4.1) + N(b$gamma_time, 0, b$sigma_time) + N(b$tau_cohort, .3, 2.1) + H(b$sigma, 6.1) +
  N(d$y, b$intercept + b$beta_treat * d$treat + b$alpha_unit[d$id] + b$gamma_time[d$t] + co * DID, b$sigma))

# ---- bayes_its: level (.2, 3.1), slope 2.1, trend 4.1, noise 6.1, break at row 31 --
b <- list(alpha = .6, beta_trend = .02, tau_level = .4, tau_slope = -.03, sigma = 1.1)
after <- 1:n >= 31
put("its", b, N(c(b$alpha, b$beta_trend), 0, 4.1) + N(b$tau_level, .2, 3.1) + N(b$tau_slope, 0, 2.1) + H(b$sigma, 6.1) +
  N(d$y, b$alpha + b$beta_trend * (d$clock - mean(d$clock)) + after * (b$tau_level + b$tau_slope * (d$clock - d$clock[31])), b$sigma))

# ---- regression discontinuity: cutoff .1, bandwidth .8, quadratic ---------
w <- d[abs(d$run - .1) <= .8, ]; r <- w$run - .1; s <- (r >= 0) * 1
curve <- function(k) k[1] * r + k[2] * r^2 + s * (k[3] * r + k[4] * r^2)
out$rd_columns <- list(r = r, r2 = r^2, sr = s * r, sr2 = s * r^2)
k <- c(.3, -.2, .1, .4)
b <- list(alpha = .5, tau = .6, k = k, sigma = 1.1)
put("rd", b, N(c(b$alpha, k), 0, 4.1) + N(b$tau, .2, 3.1) + H(b$sigma, 6.1) + N(w$y, b$alpha + b$tau * s + curve(k), b$sigma))
k2 <- c(.2, .1, -.3, .2)
b <- list(a_Y = .5, itt_Y = .3, a_D = .25, itt_D = .5, k = k, k2 = k2, lambda_YD = .4, sigma_Y = 1.1, sigma_D = .45)
muD <- b$a_D + b$itt_D * s + curve(k2)
joint <- N(c(b$a_Y, b$a_D, b$itt_D, b$itt_Y, k, k2, b$lambda_YD), 0, 4.1) + H(c(b$sigma_Y, b$sigma_D), 6.1) +
  N(w$up, muD, b$sigma_D) + N(w$y, b$a_Y + b$itt_Y * s + curve(k) + b$lambda_YD * (w$up - muD), b$sigma_Y)
put("fuzzy", b, joint)
# the prior on the ratio, as a density of (late, itt_D)
b$late <- b$itt_Y / b$itt_D; b$itt_Y <- NULL
put("fuzzy_late", b, joint + N(b$late, .8, .3) + log(abs(b$itt_D)))

# ---- instrumental variables: late (.3, 2.1), first stage 3.1, coef 7.1, noise 6.1 --
Z <- cbind(d$z, d$z2)
b <- list(pi_intercept = .1, pi_Z = c(.7, .2), pi_X = I(.15), sigma_v = .9, alpha = .8, late = .45,
          rho_cf = -.2, beta_X = I(.3), sigma_eps = 1.05)
fs <- b$pi_intercept + drop(Z %*% b$pi_Z) + b$pi_X * d$x
put("iv", b, N(c(b$pi_intercept, b$pi_Z, b$pi_X), 0, 3.1) + H(c(b$sigma_v, b$sigma_eps), 6.1) + N(d$c, fs, b$sigma_v) +
  N(c(b$alpha, b$rho_cf, b$beta_X), 0, 7.1) + N(b$late, .3, 2.1) +
  N(d$y, b$alpha + b$late * d$c + b$rho_cf * (d$c - fs) + b$beta_X * d$x, b$sigma_eps))
# heterogeneous effects in z2, modifier sd 1.6, one instrument
b <- list(pi_intercept = .1, pi_Z = I(.7), pi_X = I(.15), sigma_v = .9, alpha = .8, tau_0 = .45, tau_hte = I(.2),
          rho_cf = -.2, beta_X = I(.3), sigma_eps = 1.05)
fs <- b$pi_intercept + b$pi_Z * d$z + b$pi_X * d$x
put("hte_iv", b, N(c(b$pi_intercept, b$pi_Z, b$pi_X, b$alpha, b$rho_cf, b$beta_X), 0, 7.1) + H(c(b$sigma_v, b$sigma_eps), 6.1) +
  N(d$c, fs, b$sigma_v) + N(b$tau_0, .3, 2.1) + N(b$tau_hte, 0, 1.6) +
  N(d$y, b$alpha + (b$tau_0 + b$tau_hte * (d$z2 - mean(d$z2))) * d$c + b$rho_cf * (d$c - fs) + b$beta_X * d$x, b$sigma_eps))

# ---- marginal treatment effects: coef 7.1, mte 2.1, noise 6.1 -------------------
p <- unname(fitted(glm(D ~ z + x, binomial, d, epsilon = 1e-14)))
base <- list(alpha = .8, beta_X = I(.3), sigma_eps = 1.05)
prior <- function(b) N(c(b$alpha, b$beta_X), 0, 7.1) + H(b$sigma_eps, 6.1)
lik <- function(b, m) N(d$y, b$alpha + m + b$beta_X * d$x, b$sigma_eps)
b <- c(base, list(b_mte = c(.5, -.3, .2, .1)))
put("mte_plugin", b, prior(b) + N(b$b_mte, 0, 2.1) + lik(b, sapply(p, function(q)
  integrate(function(u) b$b_mte[1] + b$b_mte[2] * u + b$b_mte[3] * u^2 + b$b_mte[4] * u^3, 0, q, rel.tol = 1e-12)$value)))
j <- list(pi_intercept = .1, pi_Z = I(.9), pi_X = I(.35))
p <- plogis(j$pi_intercept + j$pi_Z * d$z + j$pi_X * d$x)
first <- N(unlist(j), 0, 7.1) + sum(dbinom(d$D, 1, p, log = TRUE))
b <- c(base, j, list(b_mte = c(.5, -.3, .2)))
put("mte_joint_normal", b, prior(b) + first + N(b$b_mte, 0, 2.1) + lik(b, sapply(p, function(q)
  integrate(function(v) (b$b_mte[1] + b$b_mte[2] * v + b$b_mte[3] * v^2) * dnorm(v), -Inf, qnorm(q), rel.tol = 1e-12)$value)))
b <- c(base, j, list(beta_D = .5, sigma_0V = .2, sigma_1V = -.3))
v <- qnorm(p)
put("mte_bivariate", b, prior(b) + first + N(c(b$beta_D, b$sigma_0V, b$sigma_1V), 0, 2.1) +
  lik(b, ifelse(d$D == 1, b$beta_D - b$sigma_1V * dnorm(v) / p, b$sigma_0V * dnorm(v) / (1 - p))))
u0 <- round((1:n - .5) / n, 6)
b <- c(base, j, list(b_mte = c(.5, -.3, .2), b_sel = c(.15, -.1), raw_U = u0))
latent <- function(b, scale, m1, m2) {
  a <- scale(ifelse(d$D == 1, u0 * p, p + u0 * (1 - p)))
  prior(b) + first + N(c(b$b_mte, b$b_sel), 0, 2.1) + lik(b, d$D * (b$b_mte[1] + b$b_mte[2] * a + b$b_mte[3] * a^2) +
    b$b_sel[1] * (a - m1) + b$b_sel[2] * (a^2 - m2))
}
put("mte_latent_uniform", b, latent(b, identity, 1 / 2, 1 / 3))
put("mte_latent_normal", b, latent(b, qnorm, 0, 1))

# ---- synthetic control: concentration .6, noise 6.1; units 2, 5, 9 for unit 1 --
W <- matrix(d$y, 4); wt <- c(.2, .5, .3)
b <- list(w = wt, sigma = .8, post_noise_mean = .1)
put("synth", b, ddirichlet(wt, rep(.6, 3), log = TRUE) + H(b$sigma, 6.1) + N(.1, 0, b$sigma / sqrt(1)) +
  N(W[1:3, 1], drop(W[1:3, c(2, 5, 9)] %*% wt), b$sigma))

# ---- highest-density intervals and the region of practical equivalence -----
dr <- round(c(rgamma(4000, 2), rnorm(1001, 1)), 6)
write.csv(data.frame(draw = dr), "opt27_bayes_draws.csv", row.names = FALSE)
hd <- function(l) unname(unlist(HDInterval::hdi(dr, l)))
out$hdi <- list("0.8" = hd(.8), "0.95" = hd(.95), rope = mean(dr > -.2 & dr < 1.3),
                mean = mean(dr), sd = sd(dr))
write_json(out, "opt27_bayes_pymc_R.json", digits = I(17), auto_unbox = TRUE)
