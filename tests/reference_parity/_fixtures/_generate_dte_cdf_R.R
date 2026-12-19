# Reference for sp.distributional_te (tests/reference_parity/
# test_dte_cdf_parity.py) on dq_iv.csv (treatment d, covariates x1, x2):
# stats::glm for the propensity score and the distribution regressions,
# stats::ecdf and spatstat.univar::ewcdf for the (weighted) distribution
# functions and their quantiles. The doubly robust combination is the formula
# of the docstring written out; no R package estimates this counterfactual
# distribution by reweighting on a grid.
#   Rscript _generate_dte_cdf_R.R <fixture dir>
suppressMessages({library(spatstat.univar); library(jsonlite)})
dir <- commandArgs(TRUE)[1]
d <- read.csv(file.path(dir, "dq_iv.csv"))
Y <- d$y; D <- d$d
taus <- c(0.1, 0.25, 0.5, 0.75, 0.9)
y1 <- Y[D == 1]; y0 <- Y[D == 0]
margin <- 0.01 * diff(range(y1))
grid <- seq(min(y1) - margin, max(y1) + margin, length.out = 100)
out <- list(versions = list(R = R.version.string,
                            spatstat.univar = as.character(packageVersion("spatstat.univar"))),
            taus = taus, grid = grid, cdf_treated = ecdf(y1)(grid),
            q_treated = unname(quantile(y1, taus, type = 1)))
ps <- pmin(pmax(fitted(glm(d ~ x1 + x2, family = binomial, data = d,
                           control = glm.control(epsilon = 1e-14, maxit = 100))), 0.01), 0.99)
cf <- function(w) {
  f <- ewcdf(y0, w)
  list(cdf = f(grid), q = unname(quantile(f, taus)))
}
out$ipw_nocov <- cf(rep(1, length(y0)))
out$ipw <- cf((ps / (1 - ps))[D == 0])
out$ps_first <- unname(ps[1:5])

# doubly robust: distribution regression on the controls, one logit per point
X <- d[, c("x1", "x2")]
mu <- sapply(grid, function(g) {
  ind <- as.integer(y0 <= g)
  if (min(ind) == max(ind)) return(rep(ind[1], nrow(d)))
  m <- suppressWarnings(glm(ind ~ x1 + x2, family = binomial, data = X[D == 0, ],
                            control = glm.control(epsilon = 1e-14, maxit = 200)))
  plogis(pmin(pmax(predict(m, newdata = X), -30), 30))
})
mu <- t(apply(mu, 1, sort))
r <- ps / (1 - ps)
raw <- sapply(seq_along(grid), function(j)
  (sum((1 - D) * r * (Y <= grid[j])) + sum(D * mu[, j] - (1 - D) * r * mu[, j])) / sum(D))
out$dr <- list(cdf = cummax(pmin(pmax(raw, 0), 1)))
write(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
      file.path(dir, "dte_cdf_R.json"))
