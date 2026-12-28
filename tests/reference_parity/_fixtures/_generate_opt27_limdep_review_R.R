# sp.qcount with offset= / exposure= (2026-12-28), R side.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_limdep_review_R.R
# Qtools::rq.counts(M = 2) draws its noise as runif(n, 0, B), sample by sample,
# from R's generator: the same seed gives the noise that is stored here.
suppressMessages({library(Qtools); library(jsonlite)})
fx <- Sys.getenv("FX", "tests/reference_parity/_fixtures")
d <- read.csv(file.path(fx, "opt27_limdep_data.csv"))
d <- d[complete.cases(d[c("yp", "x1", "z", "off", "expo")]), ]
# an odd number of rows and no indicator among the regressors: the quantile
# regression has one solution, not a segment of them
if (nrow(d) %% 2 == 0) d <- d[-1, ]
B <- 0.999
set.seed(20261228)
U <- matrix(runif(2 * nrow(d), 0, B), ncol = 2)
out <- list(R = R.version.string, Qtools = as.character(packageVersion("Qtools")),
            row = d$row, noise = t(U))
for (tau in c(0.5, 0.75)) for (o in c("off", "expo")) {
  set.seed(20261228)
  fit <- suppressWarnings(rq.counts(yp ~ x1 + z, data = d, tau = tau, M = 2, B = B,
    offset = if (o == "off") d$off else log(d$expo), method = "br"))
  out[[paste0(o, 100 * tau)]] <- unname(coef(fit))
}
write_json(out, file.path(fx, "opt27_limdep_review_R.json"), digits = I(17), auto_unbox = TRUE)
