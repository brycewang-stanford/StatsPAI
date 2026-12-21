# Full-precision reference for sp.power_rd's robust bias-corrected mode:
# R rdpower 3.0 (Cattaneo, Titiunik and Vazquez-Bare), run on data.
#
#   cd tests/reference_parity/_fixtures && Rscript _generate_power_rd_R.R
#
# rdpower 3.0 without data stops with "object 'Vl.cl' not found" (so does a
# call with data whose variance= is given: the conventional variance is then
# never set). With data and variance= left to rdrobust it returns the robust
# variances Vl.rb / Vr.rb it estimated, the sample sizes, the bandwidths and
# se.rbc / power.rbc in double precision: the same map from (tau, alpha,
# variances, bandwidths, sample sizes) to power that sp.power_rd evaluates
# from user-supplied quantities, checked here on a second implementation.
# Each setting runs twice: once with the default sampsi (the observations
# inside samph, recorded as N_h), then with sampsi= given.
suppressPackageStartupMessages({ library(rdpower); library(jsonlite) })

set.seed(20261222)
n <- 2000
x <- runif(n, -1, 1)
y <- 0.5 + x + 0.6 * x^2 + 0.4 * (x >= 0) + rnorm(n, sd = 0.8)
set.seed(7)
x2 <- rbeta(1200, 2, 2) * 2 - 1
y2 <- -0.3 * x2 + 0.25 * (x2 >= 0) + rnorm(1200, sd = 1.3)
d1 <- cbind(y, x); d2 <- cbind(y2, x2)

settings <- list(
  d1_default  = list(data = "d1", tau = 0.3),
  d1_samph    = list(data = "d1", tau = 0.2, samph = c(0.35, 0.5)),
  d1_alpha10  = list(data = "d1", tau = -0.25, alpha = 0.1, samph = c(0.3, 0.3)),
  d2_default  = list(data = "d2", tau = 0.5),
  d2_samph    = list(data = "d2", tau = 0.4, samph = c(0.6, 0.4), alpha = 0.01)
)
SAMPSI <- c(150, 220)
keys <- c("power.rbc", "se.rbc", "sampsi.l", "sampsi.r", "samph.l", "samph.r",
          "Vl.rb", "Vr.rb", "N.l", "N.r", "tau", "alpha")
out <- list()
for (nm in names(settings)) {
  s <- settings[[nm]]
  dat <- if (s$data == "d1") d1 else d2
  args <- s[setdiff(names(s), "data")]
  invisible(capture.output(r0 <- do.call(rdpower, c(list(data = dat), args))))
  invisible(capture.output(r1 <- do.call(rdpower, c(list(data = dat, sampsi = SAMPSI), args))))
  out[[nm]] <- list(default = r0[keys], sampsi = r1[keys])
}
out$`_provenance` <- list(rdpower = as.character(packageVersion("rdpower")),
                          rdrobust = as.character(packageVersion("rdrobust")),
                          R = R.version.string)
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE), "power_rd_R.json")
