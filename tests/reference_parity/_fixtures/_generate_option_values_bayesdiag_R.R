# Reference values for test_option_values_bayesdiag_R_parity.py
# Run inside this folder: Rscript _generate_option_values_bayesdiag_R.R
suppressMessages({library(coda); library(loo); library(jsonlite)})
set.seed(20261225)
S <- 400
chains <- lapply(1:3, function(k) {
  e <- matrix(rnorm(2 * S), S, 2)
  cbind(as.numeric(arima.sim(list(ar = .6), S)) + .1 * k, e[, 1] * .8 + e[, 2])
})
write.csv(data.frame(chain = rep(1:3, each = S), do.call(rbind, chains)),
          "option_values_bayesdiag_chains.csv", row.names = FALSE)
halves <- unlist(lapply(chains, function(x)
  list(x[1:(S / 2), ], x[(S / 2 + 1):S, ])), recursive = FALSE)
g <- gelman.diag(as.mcmc.list(lapply(halves, mcmc)), autoburnin = FALSE)
lr <- sapply(c(.3, .8, 1.6), function(s) s * rexp(1200) - .2 * rnorm(1200))
write.csv(lr, "option_values_bayesdiag_ratios.csv", row.names = FALSE)
r_eff <- c(.25, .6, 1)
p <- suppressWarnings(psis(lr, r_eff = r_eff))
out <- list(
  versions = list(R = R.version.string, coda = as.character(packageVersion("coda")),
                  loo = as.character(packageVersion("loo"))),
  split_psrf = unname(g$psrf), split_mpsrf = g$mpsrf,
  r_eff = r_eff, k = p$diagnostics$pareto_k, n_eff = p$diagnostics$n_eff,
  tail = attr(p, "tail_len"),
  lw = unname(weights(p, log = TRUE, normalize = TRUE)[1:60, ]))
write_json(out, "option_values_bayesdiag_R.json", digits = NA, auto_unbox = TRUE)
