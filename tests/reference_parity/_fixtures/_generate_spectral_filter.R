# astsa::LagReg and astsa::SigExtract on simulated series.
#   Rscript tests/reference_parity/_fixtures/_generate_spectral_filter.R
suppressMessages({library(astsa); library(jsonlite)})
options(digits = 17)
wd <- setwd(tempdir())  # the functions open graphics devices
quiet <- function(e) { capture.output(r <- e); graphics.off(); r }
set.seed(20261214)
x <- round(as.numeric(arima.sim(list(ar = .5), 200)) + 2, 6)
y <- round(as.numeric(stats::filter(x, c(0, 0, 1, .5), sides = 1)), 6)
x <- x[5:200]; y <- round(y[5:200] + .5 * rnorm(196), 6)
lag <- function(...) {
  r <- quiet(LagReg(...))
  f <- as.matrix(unclass(r$fit))
  list(lag = r$betas[, 1], beta = r$betas[, 2], n_fit = nrow(f),
       fit = unname(f[, 2]), output = unname(f[, 1]))
}
sig <- function(...) {
  r <- quiet(SigExtract(...))
  list(s = r$filter[, 1], a = r$filter[, 2], filtered = as.numeric(r$series.filt))
}
out <- list(
  versions = list(R = R.version.string, astsa = as.character(packageVersion("astsa"))),
  data = list(x = x, y = y),
  lag = list(all = lag(ts(x), ts(y), L = c(3, 3), M = 20),
             cut = lag(ts(x), ts(y), L = 9, M = 24, threshold = .2)),
  signal = list(low = sig(ts(y), M = 20, max.freq = .11),
                wide = sig(ts(y), M = 50, max.freq = .25)))
graphics.off(); setwd(wd)
write_json(out, "tests/reference_parity/_fixtures/spectral_filter_astsa.json",
           digits = NA, auto_unbox = TRUE)
