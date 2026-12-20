#!/usr/bin/env Rscript
# R side of the study of sp.bootstrap_series and sp.bagged_forecast against
# forecast::bld.mbb.bootstrap and forecast::baggedModel. Plan, margins and
# seeds: test_bootstrap_series_mbb_equivalence.py (written before this script
# was run). forecast is GPL: run as a black box, never read.
#
#   Rscript tests/reference_parity/_fixtures/_generate_mbb_seed_study_R.R
suppressMessages({library(forecast); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
s <- read.csv(file.path(here, "forecasting_series.csv"))
series <- function(k) { d <- s[s$series == k, ]; ts(d$y, frequency = d$period[1]) }
K <- 40; DRAWS <- 1000; BAGS <- 60; H <- 8
seeds <- function(n) 1000 + 100000 * seq_len(n)

out <- list(versions = list(R = R.version.string,
                            forecast = as.character(packageVersion("forecast"))),
            design = list(seeds = K, draws = DRAWS, bags = BAGS, horizon = H))
# ---- bld.mbb.bootstrap ----------------------------------------------------
for (k in c("quarterly", "monthly", "trend")) {
  y <- series(k)
  stats <- sapply(seeds(K), function(z) {
    set.seed(z)
    b <- sapply(bld.mbb.bootstrap(y, DRAWS + 1)[-1], as.numeric)  # n x DRAWS
    c(rowMeans(b), log(apply(b, 1, sd)), log(apply(diff(b), 1, sd)))
  })
  o <- list(mean = rowMeans(stats), sd = apply(stats, 1, sd))
  lambda <- BoxCox.lambda(y, lower = 0, upper = 1)
  o$lambda <- lambda
  if (frequency(y) > 1) {
    dec <- stl(ts(as.numeric(BoxCox(y, lambda)), frequency = frequency(y)), "per")$time.series
    o$smooth <- as.numeric(dec[, "trend"] + dec[, "seasonal"])
    o$remainder <- as.numeric(dec[, "remainder"])
  }
  set.seed(7)
  o$draws <- t(sapply(bld.mbb.bootstrap(y, 41)[-1], as.numeric))
  out[[k]] <- o
  cat(k, "done\n")
}
# ---- baggedModel ----------------------------------------------------------
bag <- function(k, ...) {
  y <- series(k)
  runs <- sapply(seeds(BAGS), function(z) {
    set.seed(z); b <- baggedModel(y, fn = ets, ...)
    f <- sapply(b$models, function(m) as.numeric(forecast(m, h = H)$mean))
    stopifnot(isTRUE(all.equal(rowMeans(f), as.numeric(forecast(b, h = H)$mean))))
    c(rowMeans(f), apply(f, 1, sd))
  })
  list(forecast = t(runs[1:H, ]), member_sd = t(runs[H + 1:H, ]))
}
out$bag_trend <- bag("trend")
cat("bag_trend done\n")
out$bag_quarterly <- bag("quarterly", model = "MAM", damped = FALSE)
cat("bag_quarterly done\n")
write_json(out, file.path(here, "mbb_seed_study_R.json"), digits = I(15), auto_unbox = TRUE)
