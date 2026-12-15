# Reference for sp.smoothed_gph, sp.arfima_simulate and sp.rescaled_range_test:
# fracdiff 1.5.3 (fdSperio, fracdiff.sim) and urca (ur.kpss, whose denominator
# is the long-run variance of Lo's statistic). Run in this folder, before
# _generate_long_memory.do:   Rscript _generate_long_memory.R
suppressMessages({library(fracdiff); library(urca); library(jsonlite)})
set.seed(20260101)
e <- round(rnorm(200), 6)
sim <- lapply(c(a = 0.4, b = -0.3), function(d)
  fracdiff.sim(200, d = d, innov = e, n.start = 0)$series)
x <- list(nile = as.numeric(Nile), e = e,
          ar = round(as.numeric(filter(e, 0.6, "recursive")), 6),
          fd = round(sim$a, 6))
opts <- list(c(.5, .9), c(.5, .6), c(.7, .9), c(.8, .75))
sperio <- lapply(x, function(v) lapply(opts, function(o)
  c(o, unlist(fdSperio(v, bandw.exp = o[1], beta = o[2])))))
kpss <- lapply(x, function(v) lapply(c(0, 1, 5, 12), function(q) {
  s <- cumsum(v - mean(v))
  # statistic = sum(S^2) / (n^2 * long-run variance)
  c(q, sum(s^2) / length(v)^2 / ur.kpss(v, type = "mu", use.lag = q)@teststat)
}))
write_json(list(fracdiff = as.character(packageVersion("fracdiff")),
                urca = as.character(packageVersion("urca")),
                series = x, sim = sim, sperio = sperio, lrvar = kpss),
           "long_memory_r.json", digits = NA, auto_unbox = TRUE)
write.csv(data.frame(e = x$e, ar = x$ar, fd = x$fd), "long_memory_series.csv",
          row.names = FALSE)
