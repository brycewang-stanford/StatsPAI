# Reference for tests/reference_parity/test_causal_kalman_parity.py.
#
# The local-level state-space model
#     theta_t = theta_{t-1} + w_t,  w_t ~ N(0, Q)
#     y_t     = theta_t + e_t,      e_t ~ N(0, se_t^2)   (se_t known)
# filtered by two independent R implementations, run as black boxes:
#   * dlm::dlmFilter (time-varying V through JV / X; prior m0, C0 on theta_0);
#   * KFAS::KFS (time-varying H; a1 = m0 and P1 = C0 + Q, because KFAS
#     states its prior on theta_1 before the first observation).
# Recorded per configuration: filtered means and variances, the one-step
# forecast of each observation, and normal quantile intervals.
#
# The pipeline case fits lm(y ~ d + x) on each batch of
# causal_kalman_batches.csv, takes the coefficient of d and its classical
# standard error, and filters that stream.
#
#   Rscript tests/reference_parity/_fixtures/_generate_causal_kalman_R.R
suppressMessages({library(dlm); library(KFAS); library(jsonlite)})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0) here <- "."

run_dlm <- function(y, se, m0, C0, Q) {
  mod <- dlm(FF = 1, V = 1, GG = 1, W = Q, m0 = m0, C0 = C0,
             JV = 1, X = matrix(se^2, ncol = 1))
  f <- dlmFilter(y, mod)
  C <- unlist(dlmSvd2var(f$U.C, f$D.C))
  list(mean = as.numeric(f$m)[-1], var = as.numeric(C)[-1],
       forecast = as.numeric(f$f))
}
run_kfas <- function(y, se, m0, C0, Q) {
  n <- length(y)
  mod <- SSModel(y ~ -1 + SSMcustom(Z = 1, T = 1, R = 1, Q = Q, a1 = m0,
                                    P1 = C0 + Q, P1inf = 0),
                 H = array(se^2, c(1, 1, n)))
  k <- KFS(mod, filtering = "state", smoothing = "none")
  list(mean = as.numeric(k$att), var = as.numeric(k$Ptt),
       forecast = as.numeric(k$a)[1:n])
}
one <- function(name, y, se, m0, C0, Q, alpha) {
  a <- run_dlm(y, se, m0, C0, Q)
  b <- run_kfas(y, se, m0, C0, Q)
  z <- qnorm(1 - alpha / 2)
  list(name = name, prior_mean = m0, prior_var = C0, process_var = Q,
       alpha = alpha, estimate = y, se = se,
       dlm = c(a, list(ci_lower = a$mean - z * sqrt(a$var),
                       ci_upper = a$mean + z * sqrt(a$var))),
       kfas = c(b, list(ci_lower = b$mean - z * sqrt(b$var),
                        ci_upper = b$mean + z * sqrt(b$var))))
}

s <- read.csv(file.path(here, "causal_kalman_stream.csv"))
configs <- list(
  list("static", 0, 1, 0, 0.05), list("static", 0.3, 4, 0, 0.10),
  list("static", 0, 1, 0.01, 0.05), list("drift", 0, 1, 0.0025, 0.05),
  list("drift", 0.2, 0.25, 0.04, 0.01), list("drift", 0, 100, 0, 0.05),
  list("short", 0, 1, 0, 0.05), list("short", -2, 0.5, 0.09, 0.05))
cases <- lapply(configs, function(g) {
  d <- s[s$case == g[[1]], ]
  d <- d[order(d$t), ]
  c(list(case = g[[1]]),
    one(paste(g[[1]], g[[2]], g[[3]], g[[4]], g[[5]], sep = "|"),
        d$estimate, d$se, g[[2]], g[[3]], g[[4]], g[[5]]))
})

b <- read.csv(file.path(here, "causal_kalman_batches.csv"))
est <- t(sapply(sort(unique(b$batch)), function(k) {
  fit <- summary(lm(y ~ d + x, data = b[b$batch == k, ]))$coefficients
  c(fit["d", "Estimate"], fit["d", "Std. Error"])
}))
pipeline <- list(
  one("pipeline|0|1|0|0.05", est[, 1], est[, 2], 0, 1, 0, 0.05),
  one("pipeline|0|1|0.002|0.05", est[, 1], est[, 2], 0, 1, 0.002, 0.05))

write_json(list(R = R.version.string,
                dlm = as.character(packageVersion("dlm")),
                KFAS = as.character(packageVersion("KFAS")),
                cases = cases, pipeline = pipeline),
           file.path(here, "causal_kalman_R.json"),
           digits = NA, auto_unbox = TRUE, pretty = TRUE)
