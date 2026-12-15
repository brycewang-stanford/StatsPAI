# Robust covariance references: robustbase, rrcov, MASS.
# Writes robust_cov_parity.json beside this file.
suppressMessages({library(robustbase); library(rrcov); library(MASS); library(jsonlite)})
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE)))
n <- function(v) as.numeric(unlist(v))
set.seed(3)
x <- round(mvrnorm(48, c(1, -1), matrix(c(2, .8, .8, 1), 2)), 6)
x[1:6, ] <- round(x[1:6, ] + matrix(c(6, -7), 6, 2, byrow = TRUE), 6)
out <- list(x = x)
m <- covMcd(x, nsamp = "exact")
out$mcd <- list(raw_center = n(m$raw.center), raw_cov = n(m$raw.cov), center = n(m$center),
                cov = n(m$cov), crit = m$crit, weights = n(m$mcd.wt))
for (a in c(.75)) {
  m <- covMcd(x, alpha = a, nsamp = "exact")
  out$mcd75 <- list(raw_cov = n(m$raw.cov), cov = n(m$cov), crit = m$crit)
}
o <- covOGK(x, sigmamu = scaleTau2, weight.fn = hard.rejection)
out$ogk <- list(raw_center = n(o$center), raw_cov = n(o$cov),
                center = n(o$wcenter), cov = n(o$wcov))
s <- CovSest(x, method = "sdet"); out$s <- list(center = n(s@center), cov = n(s@cov))
k <- CovMMest(x); out$mm <- list(center = n(k@center), cov = n(k@cov))
r <- CovMest(x, eps = 1e-12); out$m <- list(center = n(r@center), cov = n(r@cov))
t <- cov.trob(x, nu = 5, maxit = 5000, tol = 1e-14)
out$t <- list(center = n(t$center), cov = n(t$cov))
out$versions <- sapply(c("robustbase", "rrcov", "MASS"),
                       function(k) as.character(packageVersion(k)))
write_json(out, file.path(here, "robust_cov_parity.json"), digits = 15, auto_unbox = TRUE)
