# Seed-replication study, R side (parity round 2026-12-20, package bayes2).
# K = 20 chains of bayesm per model on committed data, seeds 1e5 apart;
# posterior mean and sd of every parameter per chain.
#
#   R_LIBS=~/.statspai-rlib-pc-bayes2 Rscript _generate_bayes2_seedmc_R.R
#
# bayesm is GPL: run as a black box, never read.
suppressMessages({library(bayesm); library(jsonlite)})
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
K <- 20; R <- 11000; burn <- 1000
quiet <- function(e) { sink(tempfile()); on.exit(sink()); e }
iv <- read.csv(file.path(here, "bayes_choice_iv.csv"))
g <- read.csv(file.path(here, "bayes_choice_groups.csv"))

run <- function(fit, names) {
  mean <- sd <- matrix(NA, K, length(names))
  for (k in 1:K) {
    set.seed(100000 * k)
    m <- fit()[-(1:burn), , drop = FALSE]
    mean[k, ] <- colMeans(m); sd[k, ] <- apply(m, 2, sd)
  }
  list(names = names, mean = mean, sd = sd)
}

# ---- SUR: beta ~ N(0, 100 I), Sigma ~ InvWishart(5, 5 I) ------------------
# (bayesm's default nu = m + 3, V = nu I; passing V= stops rsurGibbs 3.1.7
# with "object 'V' not found", so the default is used and matched in Python)
sur <- function() {
  reg <- list(list(y = iv$y, X = cbind(1, iv$w, iv$z1)),
              list(y = iv$d, X = cbind(1, iv$w, iv$z2)))
  o <- quiet(rsurGibbs(Data = list(regdata = reg),
    Prior = list(betabar = rep(0, 6), A = diag(6) / 100),
    Mcmc = list(R = R, keep = 1, nprint = 0)))
  S <- o$Sigmadraw
  cbind(o$betadraw, S[, 1], S[, 4], S[, 2], S[, 2] / sqrt(S[, 1] * S[, 4]))
}
# ---- IV: coefficients N(0, 100 I), Sigma ~ InvWishart(3, I) ---------------
ivg <- function() {
  o <- quiet(rivGibbs(
    Data = list(y = iv$y, x = iv$d, w = cbind(1, iv$w),
                z = cbind(1, iv$w, iv$z1, iv$z2)),
    Prior = list(md = rep(0, 4), Ad = diag(4) / 100, mbg = rep(0, 3),
                 Abg = diag(3) / 100, nu = 3, V = diag(2)),
    Mcmc = list(R = R, keep = 1, nprint = 0)))
  S <- o$Sigmadraw  # errors ordered (first stage, structural equation)
  cbind(o$gammadraw, o$betadraw, S[, 2] / sqrt(S[, 1] * S[, 4]), S[, 4], S[, 1],
        o$deltadraw)
}
# ---- hierarchical linear model, bayesm's default prior --------------------
hlm <- function() {
  reg <- lapply(0:24, function(i) { s <- g$g == i
    list(y = g$y[s], X = cbind(1, g$x[s])) })
  ZZ <- cbind(1, g$z[!duplicated(g$g)])
  o <- quiet(rhierLinearModel(Data = list(regdata = reg, Z = ZZ),
                              Mcmc = list(R = R, keep = 1, nprint = 0)))
  V <- o$Vbetadraw
  cbind(o$Deltadraw, V[, c(1, 4, 2)])
}
out <- list(
  versions = list(R = R.version.string,
                  bayesm = as.character(packageVersion("bayesm"))),
  design = list(K = K, draws = R - burn, burnin = burn, seeds = 100000 * (1:K)),
  sur = run(sur, c("y:Intercept", "y:w", "y:z1", "d:Intercept", "d:w", "d:z2",
                   "var(y)", "var(d)", "cov(y,d)", "corr(y,d)")),
  iv = run(ivg, c("Intercept", "w", "d", "rho", "sigma2_y", "sigma2_d",
                  "fs:Intercept", "fs:w", "fs:z1", "fs:z2")),
  hlm = run(hlm, c("Intercept", "z", "x", "x:z", "var(Intercept)", "var(x)",
                   "cov(Intercept,x)")))
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           file.path(here, "bayes2_seedmc_R.json"))
