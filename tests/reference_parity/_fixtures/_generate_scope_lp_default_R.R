# The default call of sp.local_projections (one lag of outcome and shock,
# Newey-West with one truncation lag at every horizon) in lpirfs 0.2.5, run as
# a black box, for test_scope_timeseries_parity.py.
# Rscript _generate_scope_lp_default_R.R   (from this directory)
suppressMessages({library(lpirfs); library(jsonlite)})
d <- read.csv("scope_ts_data.csv")
one <- function(...) {
  f <- lp_lin_iv(endog_data = d[, c("y1", "g")], shock = d[, "g", drop = FALSE],
                 lags_endog_lin = 1, trend = 0, confint = 1, use_nw = TRUE,
                 nw_prewhite = FALSE, adjust_se = FALSE, ...)
  list(irf = f$irf_lin_mean[1, ], se = f$irf_lin_up[1, ] - f$irf_lin_mean[1, ])
}
# sp default truncation: round(1.5 H), H = 4 -> 6
out <- list(default = one(hor = 5, nw_lag = 6),
            nw2 = one(hor = 5, nw_lag = 2),
            control = one(hor = 5, nw_lag = 6, contemp_data = d[, "w", drop = FALSE]))
write(toJSON(out, digits = I(17)), "scope_lp_default_R.json")
