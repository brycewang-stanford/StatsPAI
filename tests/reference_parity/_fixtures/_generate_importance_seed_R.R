#!/usr/bin/env Rscript
# Exact posterior of a small logistic regression, the second target of the
# sp.importance_sampling seed study (the first, a normal mean and standard
# deviation, is `bayes_quadrature` in bayes2_closed_R.json). Plan and margins:
# test_importance_sampling_cubature_equivalence.py (written before this ran).
#
# b_i ~ Bernoulli(logit^-1(a + g x2_i)), i = 1..25 (first rows of
# bayes2_seedmc_data.csv), a and g ~ Cauchy(0, 2.5): skewed, with tails
# heavier than a normal. Integrals by cubature::hcubature over [-L, L]^2, the
# marginal quantiles by uniroot; L = 25 and L = 40 must agree to 1e-9, so the
# truncation is immaterial.
#
#   Rscript tests/reference_parity/_fixtures/_generate_importance_seed_R.R
suppressMessages({library(cubature); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "bayes2_seedmc_data.csv"))[1:25, ]
start <- glm(b ~ x2, binomial, d)
lpost <- function(a, g) {
  eta <- outer(rep(1, nrow(d)), a) + outer(d$x2, g)
  colSums(d$b * eta - pmax(eta, 0) - log1p(exp(-abs(eta)))) +
    dcauchy(a, 0, 2.5, log = TRUE) + dcauchy(g, 0, 2.5, log = TRUE)
}
shift <- lpost(coef(start)[1], coef(start)[2])
solve_box <- function(L, quantiles = FALSE) {
  # the box is split at the maximum likelihood estimate, where the mass is
  int <- function(f, hi = c(L, L)) {
    cut <- coef(start); total <- 0
    for (i in 1:2) for (j in 1:2) {
      lo2 <- c(if (i == 1) -L else cut[1], if (j == 1) -L else cut[2])
      hi2 <- pmin(c(if (i == 1) cut[1] else L, if (j == 1) cut[2] else L), hi)
      if (all(hi2 > lo2)) total <- total + hcubature(
        function(v) matrix(exp(lpost(v[1, ], v[2, ]) - shift) * f(v[1, ], v[2, ]), nrow = 1),
        lo2, hi2, tol = 1e-11, maxEval = 5e6, vectorInterface = TRUE)$integral
    }
    total
  }
  one <- function(a, g) 1 + 0 * a
  z <- int(one); mom <- function(f) int(f) / z
  m <- c(mom(function(a, g) a), mom(function(a, g) g))
  o <- list(log_marginal_likelihood = log(z) + shift, mean = m,
            sd = c(sqrt(mom(function(a, g) (a - m[1])^2)), sqrt(mom(function(a, g) (g - m[2])^2))),
            prob = mom(function(a, g) plogis(a + g)))
  if (quantiles) {
    q <- function(p, k) uniroot(function(x) {
      hi <- c(L, L); hi[k] <- x; int(one, hi) / z - p
    }, c(-5, 6), tol = 1e-9)$root
    for (n in c("lower", "median", "upper"))
      o[[n]] <- c(q(c(lower = 0.025, median = 0.5, upper = 0.975)[[n]], 1),
                  q(c(lower = 0.025, median = 0.5, upper = 0.975)[[n]], 2))
  }
  o
}
a <- solve_box(25, TRUE); b <- solve_box(40)
stopifnot(max(abs(unlist(a[names(b)]) - unlist(b))) < 1e-9)
out <- c(list(versions = list(R = R.version.string,
                              cubature = as.character(packageVersion("cubature")))), a)
write_json(out, file.path(here, "importance_seed_R.json"), digits = I(17), auto_unbox = TRUE)
print(a)
