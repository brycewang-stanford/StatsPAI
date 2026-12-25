# DiD option values that no comparison had used (2026-12-25): didimputation
# with clusters of several units, and the panel that the Stata file reads.
#   Rscript tests/reference_parity/_fixtures/_generate_option_values_did_R.R
suppressPackageStartupMessages({library(didimputation); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
set.seed(20261225)
n <- 240; nt <- 8
u <- data.frame(id = 1:n, g = rep(c(0, 4, 5, 7), length.out = n),
                region = sample(1:3, n, TRUE), state = (0:(n - 1)) %% 24 + 1,
                a = rnorm(n), xc = rnorm(n))
d <- merge(u, data.frame(t = 1:nt))
d <- d[order(d$id, d$t), ]
d$treat <- as.integer(d$g > 0 & d$t >= d$g)
d$x1 <- 0.4 * d$a + 0.1 * d$t + rnorm(nrow(d))
d$y <- d$a + 0.2 * d$t + 0.3 * d$xc + d$treat * (0.5 + 0.25 * d$region) + rnorm(nrow(d), sd = 0.6)
eta <- -0.6 + 0.4 * d$a + 0.1 * d$t + 0.5 * d$treat
d$yb <- as.integer(runif(nrow(d)) < plogis(eta))
d$yc <- rpois(nrow(d), exp(0.5 * eta + 0.5))
# clusters of unequal size
d <- d[!(d$id %% 7 == 0 & d$region == 1), ]
write.csv(d[, c("id", "t", "g", "region", "state", "xc", "x1", "treat", "y", "yb", "yc")],
          file.path(fx, "option_values_did.csv"), row.names = FALSE)
d <- read.csv(file.path(fx, "option_values_did.csv"))
out <- list()
fit <- function(...) {
  e <- as.data.frame(did_imputation(d, "y", "g", "t", "id", ...))
  list(b = e$estimate, se = e$std.error)
}
out$unit <- fit()
out$state <- fit(cluster_var = "state")
out$state_h <- fit(cluster_var = "state", horizon = 0:2)
out$versions <- list(didimputation = as.character(packageVersion("didimputation")),
                     R = R.version.string)
write_json(out, file.path(fx, "option_values_did_R.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
