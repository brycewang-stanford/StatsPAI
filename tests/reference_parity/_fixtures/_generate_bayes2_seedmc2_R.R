# Second seed-replication study, R side (parity round 2026-12-20, package
# bayes2): bayesm (multivariate probit) and pomp (bootstrap particle
# filter). Seeds 1e5 apart.
#
#   R_LIBS=~/.statspai-rlib-pc-bayes2 Rscript _generate_bayes2_seedmc2_R.R
#
# bayesm and pomp are GPL: run as black boxes, never read.
suppressMessages({library(bayesm); library(pomp); library(jsonlite)})
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
K <- 20
quiet <- function(e) { sink(tempfile()); on.exit(sink()); suppressWarnings(e) }
d2 <- read.csv(file.path(here, "bayes2_seedmc2_data.csv"))

run <- function(fit, names) {
  mean <- sd <- matrix(NA, K, length(names))
  for (k in 1:K) {
    set.seed(100000 * k)
    m <- fit()
    mean[k, ] <- colMeans(m); sd[k, ] <- apply(m, 2, sd)
  }
  list(names = names, mean = mean, sd = sd)
}

# ---- multivariate probit, bayesm's default prior --------------------------
# beta ~ N(0, 100 I), Sigma ~ InvWishart(p + 3, (p + 3) I); identified
# quantities: coefficients over the error sd, and the correlation
mvp <- function() {
  n <- nrow(d2); Xi <- cbind(1, d2$x)
  X <- matrix(0, 2 * n, 4); y <- integer(2 * n)
  X[seq(1, 2 * n, 2), 1:2] <- Xi; X[seq(2, 2 * n, 2), 3:4] <- Xi
  y[seq(1, 2 * n, 2)] <- d2$y1; y[seq(2, 2 * n, 2)] <- d2$y2
  o <- quiet(rmvpGibbs(Data = list(p = 2, y = y, X = X),
                       Mcmc = list(R = 11000, keep = 1, nprint = 0)))
  S <- o$sigmadraw; b <- o$betadraw
  cbind(b[, 1:2] / sqrt(S[, 1]), b[, 3:4] / sqrt(S[, 4]),
        S[, 2] / sqrt(S[, 1] * S[, 4]))[-(1:1000), ]
}
# ---- bootstrap particle filter: 600 likelihood estimates -------------------
obs <- d2$obs[1:100]
pf <- pomp(data = data.frame(t = 1:100, y = obs), times = "t", t0 = 0,
  rinit = function(...) c(x = rnorm(1, 0, 0.5 / sqrt(1 - 0.64))),
  rprocess = discrete_time(function(x, ...) c(x = 0.8 * x + rnorm(1, 0, 0.5)),
                           delta.t = 1),
  dmeasure = function(y, x, ..., log) dnorm(y, x, 1, log = log),
  statenames = "x")
KPF <- 600; NP <- 200
set.seed(100000)
ll <- replicate(KPF, logLik(pfilter(pf, Np = NP)))

out <- list(
  versions = list(R = R.version.string,
                  bayesm = as.character(packageVersion("bayesm")),
                  pomp = as.character(packageVersion("pomp"))),
  design = list(K = K, seeds = 100000 * (1:K)),
  mvp = run(mvp, c("y1:Intercept", "y1:x", "y2:Intercept", "y2:x", "corr(y1,y2)")),
  pf = list(K = KPF, n_particles = NP, loglik = ll))
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           file.path(here, "bayes2_seedmc2_R.json"))
