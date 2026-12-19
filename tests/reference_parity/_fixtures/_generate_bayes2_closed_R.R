# Reference numbers for the deterministic comparisons of the 2026-12-20
# parity round (package bayes2). Reads the CSV files written by
# _generate_bayes2_closed_data.py and writes bayes2_closed_R.json.
#
#   R_LIBS=~/.statspai-rlib-pc-bayes2 Rscript _generate_bayes2_closed_R.R
#
# sirt, abc, DirichletReg, extraDistr, cubature and loo are GPL: they are run as
# black boxes, never read.
suppressMessages({
  library(jsonlite); library(sirt); library(abc); library(DirichletReg)
  library(extraDistr); library(loo)
})
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
out <- list(versions = list(
  R = R.version.string,
  sirt = as.character(packageVersion("sirt")),
  abc = as.character(packageVersion("abc")),
  DirichletReg = as.character(packageVersion("DirichletReg")),
  extraDistr = as.character(packageVersion("extraDistr")),
  loo = as.character(packageVersion("loo"))))

# ---- Dirichlet maximum likelihood ----------------------------------------
comp <- read.csv(file.path(here, "bayes2_dirichlet_comp.csv"))
x <- as.matrix(comp[, c("s1", "s2", "s3", "s4")])
mle <- function(w) {
  f <- sirt::dirichlet.mle(x, weights = w, eps = 0, convcrit = 1e-14,
                           maxit = 100000)
  d <- comp; d$Y <- DR_data(x)
  # common parametrisation: log(alpha_k) = intercept_k; delta method to alpha
  g <- if (is.null(w)) DirichReg(Y ~ 1, d, control = list(tol1 = 1e-12, tol2 = 1e-14))
       else DirichReg(Y ~ 1, d, weights = w, control = list(tol1 = 1e-12, tol2 = 1e-14))
  a <- exp(unname(unlist(coef(g))))
  list(alpha = unname(f$alpha), alpha0 = f$alpha0, xsi = unname(f$xsi),
       dirichreg_alpha = a,
       dirichreg_se = a * sqrt(diag(vcov(g))),
       dirichreg_vcov = unname(diag(a) %*% vcov(g) %*% diag(a)),
       dirichreg_loglik = as.numeric(logLik(g)))
}
out$dirichlet_mle <- list(unweighted = mle(NULL), weighted = mle(comp$w))

# ---- Dirichlet-multinomial conjugate posterior ---------------------------
counts <- c(12, 0, 7, 3, 1)
dm <- function(prior, level) {
  post <- prior + counts; A <- sum(post); lo <- (1 - level) / 2
  new <- c(2, 1, 0, 1, 0)
  list(prior = prior, level = level,
       lower = qbeta(lo, post, A - post), median = qbeta(0.5, post, A - post),
       upper = qbeta(1 - lo, post, A - post),
       mean = post / A,
       # sd of the Beta marginal by numerical integration, not by formula
       sd = sapply(seq_along(post), function(k) {
         m <- post[k] / A
         sqrt(integrate(function(p) (p - m)^2 * dbeta(p, post[k], A - post[k]),
                        0, 1, rel.tol = 1e-13, subdivisions = 2000L)$value)
       }),
       new = new,
       # posterior predictive of a count vector: Dirichlet-multinomial pmf
       predictive = extraDistr::ddirmnom(new, sum(new), post),
       # prior predictive pmf of the observed counts (with the multinomial
       # coefficient) and of the observed sequence (without it)
       log_ml_counts = extraDistr::ddirmnom(counts, sum(counts), prior, log = TRUE),
       log_ml_sequence = extraDistr::ddirmnom(counts, sum(counts), prior, log = TRUE) -
         (lgamma(sum(counts) + 1) - sum(lgamma(counts + 1))))
}
out$dirichlet_multinomial <- list(counts = counts,
  jeffreys = dm(rep(0.5, 5), 0.9), informative = dm(c(2, 1, 4, 0.3, 1.5), 0.95))

# ---- ABC: rejection and local linear regression adjustment ---------------
sims <- read.csv(file.path(here, "bayes2_abc_sims.csv"))
param <- as.matrix(sims[, c("mu", "sigma")])
ss <- as.matrix(sims[, c("s_mean", "s_logsd", "s_median")])
target <- c(s_mean = 0.8, s_logsd = 0.3, s_median = 0.7)
tol <- 0.05
rej <- abc(target = target, param = param, sumstat = ss, tol = tol,
           method = "rejection")
lin <- abc(target = target, param = param, sumstat = ss, tol = tol,
           method = "loclinear", hcorr = FALSE, transf = "none")
wmean <- function(v, w) sum(v * w) / sum(w)
out$abc <- list(target = unname(target), tol = tol,
  accepted_rows = which(rej$region),
  n_accepted = sum(rej$region),
  # abc scales by mad() = 1.4826 x the median absolute deviation
  mad = unname(apply(ss, 2, mad)),
  dist_max = max(rej$dist[rej$region]),
  unadj = unname(rej$unadj.values),
  unadj_mean = unname(colMeans(rej$unadj.values)),
  unadj_sd = unname(apply(rej$unadj.values, 2, sd)),
  adj = unname(lin$adj.values),
  weights = unname(lin$weights),
  adj_wmean = unname(apply(lin$adj.values, 2, wmean, w = lin$weights)))

# ---- leave-one-out expectations ------------------------------------------
ll <- as.matrix(read.csv(file.path(here, "bayes2_loo_loglik.csv")))
pred <- as.matrix(read.csv(file.path(here, "bayes2_loo_pred.csv")))
eloo <- function(r_eff) {
  l <- suppressWarnings(loo(ll, r_eff = r_eff, save_psis = TRUE))
  e <- E_loo(pred, l$psis_object, type = "mean", log_ratios = -ll)
  list(r_eff = r_eff, value = unname(e$value),
       pareto_k = unname(l$diagnostics$pareto_k),
       elpd = unname(l$pointwise[, "elpd_loo"]))
}
out$loo_predict <- list(one = eloo(rep(1, ncol(ll))),
                        varying = eloo(seq(0.4, 0.95, length.out = ncol(ll))))

# ---- posterior of a normal mean and sd by adaptive cubature ---------------
# y ~ N(mu, sigma^2), mu ~ N(0, 5^2), sigma ~ half-Cauchy(0, 2); the density
# is integrated over (mu, log sigma) with cubature::hcubature and the
# quantiles come from the marginal distribution functions by uniroot.
yq <- read.csv(file.path(here, "bayes2_seedmc_data.csv"))$x1
nq <- length(yq); ybar <- mean(yq); ssq <- sum((yq - ybar)^2)
# vectorised over the columns of a 2 x N matrix of (mu, log sigma); the
# normal likelihood through its sufficient statistics
lpost <- function(mu, ls) {
  s <- exp(ls)
  -nq * ls - 0.5 * (ssq + nq * (ybar - mu)^2) / s^2 - 0.5 * nq * log(2 * pi) +
    dnorm(mu, 0, 5, log = TRUE) + log(2) + dcauchy(s, 0, 2, log = TRUE) + ls
}
shift <- lpost(mean(yq), log(sd(yq)))
box <- list(lo = c(mean(yq) - 2.5, log(sd(yq)) - 1.5),
            hi = c(mean(yq) + 2.5, log(sd(yq)) + 1.5))
int <- function(f, lo = box$lo, hi = box$hi)
  cubature::hcubature(function(v) matrix(exp(lpost(v[1, ], v[2, ]) - shift) *
                                         f(v[1, ], exp(v[2, ])), nrow = 1),
                      lo, hi, tol = 1e-12, maxEval = 2e7,
                      vectorInterface = TRUE)$integral
z0 <- int(function(m, s) 1 + 0 * m)
mom <- function(f) int(f) / z0
m_mu <- mom(function(m, s) m); m_s <- mom(function(m, s) s)
cdf <- function(q, which) {
  hi <- box$hi; hi[which] <- if (which == 1) q else log(q)
  int(function(m, s) 1 + 0 * m, hi = hi) / z0
}
qtl <- function(p, which, range)
  uniroot(function(q) cdf(q, which) - p, range, tol = 1e-13)$root
out$bayes_quadrature <- list(
  cubature = as.character(packageVersion("cubature")),
  log_marginal_likelihood = log(z0) + shift,
  mean = c(m_mu, m_s),
  sd = c(sqrt(mom(function(m, s) (m - m_mu)^2)), sqrt(mom(function(m, s) (s - m_s)^2))),
  lower = c(qtl(0.025, 1, c(-1, 0.5)), qtl(0.025, 2, c(0.6, 1.8))),
  median = c(qtl(0.5, 1, c(-1, 0.5)), qtl(0.5, 2, c(0.6, 1.8))),
  upper = c(qtl(0.975, 1, c(-1, 0.5)), qtl(0.975, 2, c(0.6, 1.8))),
  e_mu_sigma = mom(function(m, s) m * s))

writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           file.path(here, "bayes2_closed_R.json"))
