# Schmidt-Phillips statistics and table critical values of urca::ur.sp.
#   Rscript tests/reference_parity/_fixtures/_generate_schmidt_phillips.R
suppressMessages({library(urca); library(jsonlite)})
options(digits = 17)
set.seed(20261214)
y <- round(cumsum(0.2 + as.numeric(arima.sim(list(ar = .5), n = 120))), 6)
fits <- list()
for (p in 1:4) {
  a <- ur.sp(y, type = "tau", pol.deg = p)
  b <- ur.sp(y, type = "rho", pol.deg = p)
  fits[[paste0("degree", p)]] <- c(tau = a@teststat, rho = b@teststat)
}
tables <- list()
for (n in c(25, 50, 100, 200)) for (p in 1:4) for (ty in c("tau", "rho"))
  tables[[paste(n, p, ty, sep = "_")]] <- sapply(c(.01, .05, .1), function(a)
    ur.sp(cumsum(rnorm(n)), type = ty, pol.deg = p, signif = a)@cval)
write_json(list(versions = list(R = R.version.string,
                                urca = as.character(packageVersion("urca"))),
                y = y, fits = lapply(fits, as.list), tables = tables),
           "tests/reference_parity/_fixtures/schmidt_phillips_urca.json",
           digits = NA, auto_unbox = TRUE)
