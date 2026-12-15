# HEGY statistics of uroot::hegy.test on R's UKgas and AirPassengers (logs),
# and the null distribution of the same statistics by brute force.
#   Rscript tests/reference_parity/_fixtures/_generate_hegy.R
suppressMessages({library(uroot); library(jsonlite)})
options(digits = 17)
trends <- list(c = c(1, 0, 0), ct = c(1, 1, 0), cs = c(1, 0, 1), cts = c(1, 1, 1))
series <- list(ukgas = log(UKgas), air = log(AirPassengers))
fits <- list()
for (nm in names(series)) for (tr in names(trends)) for (p in c(0, 3)) {
  h <- hegy.test(series[[nm]], deterministic = trends[[tr]],
                 lag.method = "fixed", maxlag = p)
  fits[[paste(nm, tr, p, sep = "_")]] <- list(
    labels = names(h$statistics), statistic = unname(h$statistics),
    rs_pvalue = unname(h$pvalues), nobs = nobs(h$fitted.model),
    pi = unname(coef(h$fitted.model)[seq_len(frequency(series[[nm]]))]))
}
set.seed(20261214)
B <- 4000; n <- 108
probs <- c(.01, .05, .5, .9, .95, .99)
null <- lapply(trends[c("cs", "ct")], function(d) {
  s <- t(replicate(B, {
    y <- ts(as.vector(t(apply(rbind(0, matrix(rnorm(n - 4), ncol = 4)), 2, cumsum))),
            frequency = 4)  # starting values of zero
    hegy.test(y, deterministic = d, pvalue = "raw")$statistics
  }))
  unname(apply(s, 2, quantile, probs))
})
aic <- sapply(trends, function(d)
  hegy.test(series$ukgas, deterministic = d, lag.method = "AIC", maxlag = 8,
            pvalue = "raw")$lag.order)
out <- list(
  versions = list(R = R.version.string, uroot = as.character(packageVersion("uroot"))),
  data = list(ukgas = as.numeric(series$ukgas), air = as.numeric(series$air)),
  fits = fits, aic_order = as.list(aic),
  null = list(B = B, n = n, probs = probs, quantiles = null))
write_json(out, "tests/reference_parity/_fixtures/hegy_uroot.json", digits = NA,
           auto_unbox = TRUE)
