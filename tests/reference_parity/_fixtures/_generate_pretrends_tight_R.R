# R pretrends 0.1.0 (MIT, github.com/jonathandroth/pretrends) as shipped and
# with its two numerical approximations removed, on the two inputs of
# test_pretrends_power_parity.py and test_pretrends_from_moments_stata.py.
#
# "shipped": pretrends() and slope_for_power() untouched. mvtnorm::pmvnorm
#   integrates by randomised quasi Monte Carlo (GenzBretz, abseps 1e-3) and
#   slope_for_power solves with uniroot's default tolerance (1.2e-4).
# "tight": the same package functions, with pmvnorm run by Miwa's
#   deterministic algorithm on 4,097 steps and uniroot at 1e-14. The package's
#   own code, including its cutoff of 1.96, is unchanged.
# "tight_z": the same rectangle at qnorm(0.975), the cutoff Stata's port uses.
#
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_pretrends_tight_R.R
suppressMessages({library(pretrends); library(mvtnorm); library(jsonlite)})
dir <- "tests/reference_parity/_fixtures"
inp <- fromJSON(file.path(dir, "pretrends_tight_input.json"))

grid <- function(x, slope) {
  s <- as.matrix(x$sigma)
  r <- pretrends(betahat = x$beta, sigma = s, tVec = x$times,
                 deltatrue = slope * (x$times + 1), referencePeriod = -1)$df_power
  list(slope = slope, power = r$Power, bayes = r$Bayes.Factor, lr = r$Likelihood.Ratio)
}
solve_slope <- function(x, p)
  slope_for_power(sigma = as.matrix(x$sigma), targetPower = p, tVec = x$times,
                  referencePeriod = -1)
run <- function() lapply(inp, function(x) list(
  power = lapply(x$slopes, function(s) grid(x, s)),
  slope = lapply(x$targets, function(p) list(target = p, slope = solve_slope(x, p)))))

set.seed(1)
shipped <- run()

override <- function(pkg, name, value) {
  ns <- asNamespace(pkg)
  unlockBinding(name, ns); assign(name, value, envir = ns); lockBinding(name, ns)
}
pmv <- mvtnorm::pmvnorm
uni <- stats::uniroot
miwa <- function(...) pmv(..., algorithm = Miwa(steps = 4097))
override("mvtnorm", "pmvnorm", miwa)
override("stats", "uniroot", function(...) uni(..., tol = 1e-14))
tight <- run()

rect <- function(x, slope, z = qnorm(0.975)) {
  k <- x$times < -1
  s <- as.matrix(x$sigma)[k, k]
  ub <- z * sqrt(diag(s))
  1 - as.numeric(miwa(lower = -ub, upper = ub, mean = slope * (x$times[k] + 1), sigma = s))
}
tight_z <- lapply(inp, function(x) list(
  power = lapply(x$slopes, function(s) list(
    slope = s, power = rect(x, s), bayes = (1 - rect(x, s)) / (1 - rect(x, 0)))),
  slope = lapply(x$targets, function(p) list(
    target = p, slope = uni(function(s) rect(x, s) - p, c(0, 1), tol = 1e-14)$root))))

write_json(
  list(versions = list(R = R.version.string,
                       pretrends = as.character(packageVersion("pretrends")),
                       mvtnorm = as.character(packageVersion("mvtnorm"))),
       shipped = shipped, tight = tight, tight_z = tight_z),
  file.path(dir, "pretrends_tight_R.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
