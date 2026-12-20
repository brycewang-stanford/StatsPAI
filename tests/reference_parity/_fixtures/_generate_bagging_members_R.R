#!/usr/bin/env Rscript
# R side of Part 3 of test_bootstrap_series_mbb_equivalence.py (the plan is
# there, written before this script was run), and forecast::ets on the series
# R drew, with R's likelihood code evaluated at the parameters of sp.ets
# (bagging_members_py.json, written first).
#
#   Rscript tests/reference_parity/_fixtures/_generate_bagging_members_R.R
suppressMessages({library(forecast); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
s <- read.csv(file.path(here, "forecasting_series.csv"))
series <- function(k) { d <- s[s$series == k, ]; ts(d$y, frequency = d$period[1]) }
H <- 8
out <- list(R = R.version.string, forecast = as.character(packageVersion("forecast")))

draws <- fromJSON(file.path(here, "mbb_seed_study_R.json"))$quarterly$draws
sp <- fromJSON(file.path(here, "bagging_members_py.json"))$ets
fits <- lapply(seq_len(nrow(draws)), function(i)
  ets(ts(draws[i, ], frequency = 4), model = "MAM", damped = FALSE))
out$ets <- list(
  loglik = sapply(fits, function(f) f$loglik),
  loglik_at_sp_params = sapply(seq_along(fits), function(i) {
    p <- sp$params[i, ]
    -0.5 * forecast:::pegelsresid.C(ts(draws[i, ], frequency = 4), 4, sp$initial_state[i, ],
                                    "M", "A", "M", FALSE, p[1], p[2], p[3], NULL, 3)$lik
  }),
  forecast = t(sapply(fits, function(f) as.numeric(forecast(f, h = H, PI = FALSE)$mean))))

# rwf() and snaive() refuse the one-dimensional arrays that
# bld.mbb.bootstrap returns: rebuild a plain series
plain <- function(y) ts(as.numeric(y), frequency = frequency(y))
bag <- function(k, fn) {
  y <- series(k)
  runs <- sapply(1000 + 100000 * seq_len(200), function(z) {
    set.seed(z); b <- baggedModel(y, fn = fn)
    stopifnot(length(b$models) == 100)
    f <- sapply(b$models, function(m) as.numeric(m$mean))
    c(rowMeans(f), apply(f, 1, sd))
  })
  list(forecast = t(runs[1:H, ]), member_sd = t(runs[H + 1:H, ]))
}
out$trend_arima <- bag("trend", function(y, ...) forecast(Arima(y, order = c(1, 1, 0)), h = H))
out$trend_drift <- bag("trend", function(y, ...) rwf(plain(y), h = H, drift = TRUE))
out$quarterly_snaive <- bag("quarterly", function(y, ...) snaive(plain(y), h = H))
write_json(out, file.path(here, "bagging_members_R.json"), digits = I(15), auto_unbox = TRUE)
