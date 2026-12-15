# Reference values for tests/reference_parity/test_bayes_changepoint_parity.py
# Run inside this folder: Rscript _generate_bayes_changepoint.R
suppressMessages({library(MCMCpack); library(jsonlite)})
set.seed(20261214)
# yearly counts of a series with two level shifts, simulated
y <- c(rpois(25, 3.2), rpois(20, 1.1), rpois(25, 2.4))
out <- list(versions = list(R = R.version.string,
                            MCMCpack = as.character(packageVersion("MCMCpack"))),
            y = y, fits = list())
for (m in 1:2) {
  f <- MCMCpoissonChange(y ~ 1, m = m, lambda.mu = NA, c0 = 2, d0 = 1,
                         a = 4, b = 1, burnin = 4000, mcmc = 200000, thin = 10,
                         seed = 10 + m, marginal.likelihood = "Chib95")
  st <- attr(f, "prob.state")
  s <- summary(f)$statistics
  out$fits[[m]] <- list(changes = m, mean = s[, "Mean"], sd = s[, "SD"],
                        se = s[, "Time-series SE"],
                        logmarglike = as.numeric(attr(f, "logmarglike")),
                        prob_state = st)
}
write_json(out, "bayes_changepoint.json", digits = 10, auto_unbox = TRUE)
