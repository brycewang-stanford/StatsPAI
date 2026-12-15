# Posterior moments of Bayesian time-series models from R packages, for
# tests/reference_parity/test_bayes_macro_parity.py.
#
# Run from the repository root after _generate_bayes_macro_data.py:
#   Rscript tests/reference_parity/_fixtures/_generate_bayes_macro_R.R
#
# bvartools: SSVS-VAR, VAR with stochastic volatility, dynamic factor model,
# vector error correction with a prior on the cointegrating space.
# bayesGARCH: GARCH(1, 1) with Student-t errors on its DEM/GBP data.
# Every entry has the posterior mean, the standard deviation and the Monte
# Carlo standard error of the mean.
suppressMessages({library(bvartools); library(bayesGARCH); library(coda)})
options(bvartools.transition.messages = FALSE)
dir <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(dir, "bayes_macro_data.csv"))
moments <- function(x, names) {
  x <- as.matrix(x)
  ess <- pmin(effectiveSize(mcmc(x)), nrow(x))
  data.frame(name = names, mean = colMeans(x), sd = apply(x, 2, sd),
             mcse = apply(x, 2, sd) / sqrt(pmax(ess, 1)))
}
out <- list()

## 1. SSVS, Sigma ~ IW(4, I)
set.seed(101)
Y <- as.matrix(d[, c("a", "b")]); n <- nrow(Y)
y <- t(Y[3:n, ]); x <- rbind(t(Y[2:(n - 1), ]), t(Y[1:(n - 2), ]), 1)
tt <- ncol(y); k <- 2; m <- k * nrow(x)
ols <- y %*% t(x) %*% solve(x %*% t(x)); u <- y - ols %*% x
se <- sqrt(diag(kronecker(solve(x %*% t(x)), u %*% t(u) / (tt - nrow(x)))))
tau0 <- matrix(0.1 * se); tau1 <- matrix(10 * se)
lag <- 1:(m - k); prob <- matrix(0.5, m)
v <- c(tau1); Si <- solve(u %*% t(u) / tt)
R <- 60000; B <- 2000; A <- matrix(NA, R, m); G <- A; Sg <- matrix(NA, R, 3)
for (it in 1:(R + B)) {
  a <- post_normal(y, x, Si, matrix(0, m), diag(1 / v^2, m))
  g <- ssvs(a, tau0, tau1, prob, include = matrix(lag))
  lam <- c(g$lambda); v <- ifelse(lam == 1, c(tau1), c(tau0))
  u <- y - matrix(a, k) %*% x
  Si <- matrix(rWishart(1, tt + 4, solve(diag(k) + u %*% t(u))), k)
  if (it > B) {
    A[it - B, ] <- a; G[it - B, ] <- lam
    Sg[it - B, ] <- solve(Si)[c(1, 2, 4)]
  }
}
rn <- c("L1.a", "L1.b", "L2.a", "L2.b", "_cons")
nm <- c(outer(c("a", "b"), rn, function(e, r) paste(r, e, sep = "|")))
out$ssvs <- moments(A, nm)
out$ssvs_inclusion <- moments(G[, lag], nm[lag])
out$ssvs_sigma <- moments(Sg, c("a|a", "a|b", "b|b"))

## 2. VAR(1) with stochastic volatility and a constant covariance matrix
set.seed(102)
model <- gen_var(ts(Y), p = 1, deterministic = "const", sv = TRUE,
                 iterations = 60000, burnin = 5000)
model <- add_priors(model, coef = list(v_i = 1, v_i_det = 1),
  sigma = list(shape = 3, rate = 0.02, mu = 0, v_i = 0.1, sigma_h = 0.05,
               constant = 1e-6, covar = TRUE))
stopifnot(model$priors$psi$v_i == 1)
o <- bvarpost(model)
out$sv_coef <- moments(cbind(o$A, o$C),
  c("L1.a|a", "L1.a|b", "L1.b|a", "L1.b|b", "_cons|a", "_cons|b"))
at <- c(1, 80, 159)
vols <- do.call(cbind, lapply(at, function(t) sqrt(as.matrix(o$Sigma[[t]])[, c(1, 4)])))
out$sv_sd <- moments(vols, c(t(outer(at, c("a", "b"), paste, sep = "|"))))
out$sv_var <- moments(as.matrix(o$Sigma_sigma)[, c(1, 4)], c("a", "b"))

## 3. dynamic factor model, standardised series
set.seed(103)
X <- as.matrix(d[, paste0("x", 1:6)])
f <- gen_dfm(ts(X), p = 1, n = 1, iterations = 60000, burnin = 5000)
f <- add_priors(f, lambda = list(v_i = 0.1), sigma_u = list(shape = 5, rate = 4),
                a = list(v_i = 1), sigma_v = list(shape = 5, rate = 4))
o <- dfmpost(f)
out$dfm <- rbind(
  moments(as.matrix(o$lambda)[, -1], paste0("loading[x", 2:6, ",f1]")),
  moments(o$a, "phi[f1,L1.f1]"),
  moments(sqrt(as.matrix(o$sigma_u)), paste0("sigma[x", 1:6, "]")),
  moments(sqrt(as.matrix(o$sigma_v)), "sigma_factor[f1]"))
out$dfm_factor <- moments(as.matrix(o$factor)[, c(1, 50, 160)], c("1", "50", "160"))

## 4. cointegration: uniform prior on the space, rank 1, one lagged difference
set.seed(104)
C <- as.matrix(d[, c("c1", "c2", "c3")]); dC <- diff(C)
y <- t(dC[2:nrow(dC), ]); w <- t(C[2:(nrow(C) - 1), ])
z <- rbind(t(dC[1:(nrow(dC) - 1), ]), 1); tt <- ncol(y); k <- 3; r <- 1; nu <- 10
beta <- matrix(c(1, -1, 0) / sqrt(2)); Si <- diag(k)
R <- 60000; B <- 2000; P <- matrix(NA, R, 9); Bn <- matrix(NA, R, 2); Sg <- matrix(NA, R, 3)
kz <- k * nrow(z)
for (it in 1:(R + B)) {
  s <- post_coint_kls(y = y, beta = beta, w = w, x = z, sigma_i = Si, v_i = 1 / nu,
                      p_tau_i = diag(k), g_i = Si, gamma_mu_prior = matrix(0, kz),
                      gamma_v_i_prior = diag(0.01, kz))
  beta <- s$beta; alpha <- s$alpha; gam <- matrix(s$Gamma, k)
  u <- y - alpha %*% t(beta) %*% w - gam %*% z
  # alpha has the prior variance nu Sigma, so it enters the draw of Sigma
  S <- diag(k) + u %*% t(u) + alpha %*% (t(beta) %*% beta) %*% t(alpha) / nu
  Si <- matrix(rWishart(1, tt + 5 + r, solve(S)), k)
  if (it > B) {
    P[it - B, ] <- alpha %*% t(beta); Bn[it - B, ] <- beta[2:3] / beta[1]
    Sg[it - B, ] <- diag(solve(Si))
  }
}
pn <- c(outer(1:3, 1:3, function(i, j) paste0("D_c", i, "|c", j)))
out$vecm_pi <- moments(P, pn)
out$vecm_beta <- data.frame(name = c("c2", "c3"), median = apply(Bn, 2, median),
  lower = apply(Bn, 2, quantile, 0.025), upper = apply(Bn, 2, quantile, 0.975))
out$vecm_sigma <- moments(Sg, c("c1", "c2", "c3"))

## 5. GARCH(1, 1) with Student-t errors
set.seed(105)
data(dem2gbp); g <- dem2gbp[1:750]
write.csv(data.frame(y = g), file.path(dir, "bayes_garch_dem2gbp.csv"), row.names = FALSE)
res <- bayesGARCH(g, control = list(n.chain = 2, l.chain = 50000, refresh = 0))
dr <- do.call(rbind, lapply(res, function(v) as.matrix(v)[-(1:5000), ]))
out$garch <- moments(dr, c("omega", "alpha[1]", "beta[1]", "nu"))

out$versions <- list(R = R.version.string, bvartools = as.character(packageVersion("bvartools")),
                     bayesGARCH = as.character(packageVersion("bayesGARCH")))
writeLines(jsonlite::toJSON(out, digits = 8, auto_unbox = TRUE, pretty = TRUE),
           file.path(dir, "bayes_macro_R.json"))
