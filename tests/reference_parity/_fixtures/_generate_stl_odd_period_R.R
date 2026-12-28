# STL with an odd period and with windows of every size: stats::stl and
# forecast::mstl (2026-12-28).
#   Rscript tests/reference_parity/_fixtures/_generate_stl_odd_period_R.R
suppressMessages({library(jsonlite); library(forecast)})
set.seed(20261228)
n <- 180; t <- seq_len(n)
y <- round(20 + 0.05 * t + cumsum(rnorm(n, 0, .3)) + 3 * sin(2 * pi * t / 7) +
           2 * cos(2 * pi * t / 15) + rnorm(n), 6)
y[c(40, 111)] <- y[c(40, 111)] + 15
one <- function(m, ...) {
  a <- list(...); k <- if (is.null(a$n)) n else a$n; a$n <- NULL
  if (is.null(a$s.window)) a$s.window <- 11
  z <- do.call(stats::stl, c(list(ts(y[seq_len(k)], frequency = m)), a))
  list(seasonal = as.numeric(z$time.series[, 1]), trend = as.numeric(z$time.series[, 2]),
       windows = as.numeric(z$win), jumps = as.numeric(z$jump))
}
two <- function(p, ...) {
  z <- unclass(mstl(msts(y, seasonal.periods = p), ...))
  list(trend = as.numeric(z[, "Trend"]),
       seasonal = lapply(p, function(k) as.numeric(z[, paste0("Seasonal", k)])))
}
# The scale behind the robustness weights, w = (1 - (r / c)^2)^2, over its
# definition, 6 times the median of |remainder|. For an even length R's stl()
# misses the median in about one series of ten (31 of 300 simulated, none of 300
# with an odd length; R 4.5.2).
scale_ratio <- function(k) {
  fit <- function(o) stats::stl(ts(y[seq_len(k)], frequency = 12), s.window = 11, robust = TRUE,
                                inner = 1, outer = o, s.jump = 1, t.jump = 1, l.jump = 1)
  r <- abs(as.numeric(fit(0)$time.series[, 3])); w <- fit(1)$weights
  i <- which(w > .05 & w < .95)
  median(r[i] / sqrt(1 - sqrt(w[i]))) / (6 * median(r))
}
out <- list(
  y = y,
  one = list(
    p3 = one(3), p5 = one(5), p7 = one(7), p15 = one(15),
    p7_short = one(7, n = 17),
    p7_periodic = one(7, s.window = "periodic"),
    p7_robust = one(7, n = 179, robust = TRUE),
    p15_periodic_robust = one(15, n = 179, s.window = "periodic", robust = TRUE),
    p7_exact = one(7, s.window = 7, s.jump = 1, t.jump = 1, l.jump = 1),
    p7_degrees = one(7, s.degree = 1, t.degree = 0, l.degree = 0),
    p7_l5 = one(7, l.window = 5), p7_l21 = one(7, l.window = 21),
    p7_t5 = one(7, t.window = 5),
    p12_l3 = one(12, l.window = 3), p12_t7 = one(12, t.window = 7)
  ),
  mstl = list(p7 = two(7), p7_15 = two(c(7, 15)), p7_30 = two(c(7, 30), iterate = 3)),
  scale = list(n179 = scale_ratio(179), n180 = scale_ratio(180)),
  version = paste(R.version.string, "forecast", packageVersion("forecast"))
)
write_json(out, "tests/reference_parity/_fixtures/stl_odd_period_R.json", digits = NA, auto_unbox = TRUE)
