# Extreme-value bounds under attrition, with and without a follow-up sample:
# experiment::ATEbounds (Bonferroni intervals) and the attrition package of
# Coppock (estimator_ev, estimator_ds), run as black boxes.
#   Rscript _generate_attrition_bounds.R   (in this folder)
suppressMessages({library(experiment); library(attrition); library(jsonlite)})
set.seed(3); n <- 240
d <- data.frame(z = rep(0:1, c(130, 110)), s = rep(1:2, length = n))
full <- round(rbeta(n, 2, 3) + .15 * d$z * rbinom(n, 1, .5), 4)
d$r1 <- rbinom(n, 1, .6 + .1 * d$z)
d$at <- ifelse(d$r1 == 1, 0, rbinom(n, 1, .5))
d$r2 <- ifelse(d$at == 1, rbinom(n, 1, .75), 0)
d$y <- ifelse(d$r1 == 1 | d$r2 == 1, full, NA)
d$y1 <- ifelse(d$r1 == 1, full, NA)
write.csv(d, "attrition_bounds_data.csv", row.names = FALSE, na = "")
# ATEbounds reports level 0 minus level 1, so the arms are swapped
d$arm <- 1 - d$z
bonf <- function(...) {
  r <- unclass(ATEbounds(y1 ~ factor(arm), data = d, ...))
  list(bounds = as.numeric(r$bounds), ci = as.numeric(r$bonf.ci))
}
vec <- function(r) as.numeric(unclass(r))
out <- list(
  ate = bonf(minY = 0, maxY = 1.2),
  ate_10 = bonf(minY = 0, maxY = 1.2, alpha = .1),
  ate_default = bonf(),
  ev = vec(estimator_ev(Y = y1, Z = z, R = r1, minY = 0, maxY = 1.2, data = d)),
  ds = vec(estimator_ds(Y = y, Z = z, R1 = r1, Attempt = at, R2 = r2,
                        minY = 0, maxY = 1.2, data = d)),
  ds_10 = vec(estimator_ds(Y = y, Z = z, R1 = r1, Attempt = at, R2 = r2,
                           minY = 0, maxY = 1.2, alpha = .1, data = d)),
  ds_strata = vec(estimator_ds(Y = y, Z = z, R1 = r1, Attempt = at, R2 = r2,
                               minY = 0, maxY = 1.2, strata = s, data = d)),
  versions = list(R = R.version.string,
                  experiment = format(packageVersion("experiment")),
                  attrition = format(packageVersion("attrition"))))
writeLines(toJSON(out, digits = 15, auto_unbox = TRUE, pretty = TRUE),
           "attrition_bounds_R.json")
