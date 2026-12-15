# Age-period-cohort model of sp.bayes_apc in R-INLA (full Laplace marginals):
# second-order random walks on age (free), period (sum and linear trend
# removed) and cohort (sum removed); rankdef = 2 because the trend that is
# removed is in the null space of the walk already (by default R-INLA counts
# the extra constraint again),, gamma(1, 0.05) priors on the precisions.
suppressPackageStartupMessages(library(INLA))
inla.setOption(num.threads = "2:1")
set.seed(81)
d <- expand.grid(p = 1:8, a = 1:9)
d$c <- d$p - d$a + 9
d$n <- round(exp(runif(nrow(d), 5.5, 8)))
eta <- -5 + 0.45 * d$a - 0.02 * d$a^2 + 0.12 * sin(d$p) + 0.5 * sin(d$c / 4)
d$y <- rpois(nrow(d), d$n * exp(eta))
h <- list(prec = list(prior = "loggamma", param = c(1, 0.05)))
tr <- (1:8) - 4.5
f <- inla(y ~ -1 + f(a, model = "rw2", constr = FALSE, hyper = h) +
    f(p, model = "rw2", constr = TRUE, extraconstr = list(A = matrix(tr, 1), e = 0),
      rankdef = 2, hyper = h) +
    f(c, model = "rw2", constr = TRUE, hyper = h),
  data = d, E = n, family = "poisson",
  control.inla = list(strategy = "laplace", int.strategy = "grid", dz = 0.5),
  control.compute = list(return.marginals = TRUE))
pick <- function(s) as.matrix(s[, c("mean", "sd", "0.025quant", "0.5quant", "0.975quant")])
sds <- t(sapply(f$marginals.hyperpar, function(m) {
  q <- inla.qmarginal(c(0.975, 0.5, 0.025), m)
  c(inla.emarginal(function(x) 1 / sqrt(x), m), 1 / sqrt(q))
}))
out <- list(versions = list(R = R.version.string, INLA = as.character(packageVersion("INLA"))),
  data = d, age = pick(f$summary.random$a), period = pick(f$summary.random$p),
  cohort = pick(f$summary.random$c), sds = unname(sds))
writeLines(jsonlite::toJSON(lapply(out, function(v) if (is.matrix(v)) unname(v) else v),
  digits = 10, auto_unbox = TRUE, dataframe = "columns"), "bayes_apc_R.json")
