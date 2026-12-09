#!/usr/bin/env Rscript
# R's predict() for models with poly() / ns() terms, fitted on the training
# rows of b6_formula_fit_state_data.csv and evaluated on the held-out rows
# and on two rows outside the range of the data. predict.poly re-evaluates
# the orthogonal polynomials from attr(, "coefs"); ns() from its knots.
#   python tests/reference_parity/_fixtures/_generate_b6_formula_fit_state_data.py
#   Rscript tests/reference_parity/_fixtures/_generate_b6_formula_fit_state_R.R
suppressMessages({library(splines); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "b6_formula_fit_state_data.csv"))
d$hi <- as.integer(d$mpg > median(d$mpg))
tr <- d[d$train == 1, ]
te <- d[d$train == 0, ]
far <- data.frame(hp = c(30, 320), wt = c(2000, 7000), origin = c(1, 3), year = c(70, 82))
models <- list(
  poly2 = lm(mpg ~ poly(hp, 2), data = tr),
  ns_poly_factor = lm(mpg ~ ns(hp, df = 4) + poly(wt, 3) + factor(origin), data = tr),
  poly_by_year = lm(mpg ~ poly(hp, 2) * year, data = tr),
  logit_poly_ns = glm(hi ~ poly(hp, 2) + ns(wt, df = 3), family = binomial, data = tr,
                      control = glm.control(epsilon = 1e-14, maxit = 100))
)
out <- list(meta = list(R = R.version.string,
                        splines = as.character(packageVersion("splines"))))
for (m in names(models)) {
  f <- models[[m]]
  out[[m]] <- list(coef = unname(coef(f)),
                   test = unname(predict(f, te, type = "response")),
                   far = unname(predict(f, far, type = "response")))
}
# the state predict.poly / predict(ns) read: the recurrence coefficients
# of poly(hp, 2) and the knots of ns(hp, df = 4) on the training rows
coefs <- attr(poly(tr$hp, 2), "coefs")
basis <- ns(tr$hp, df = 4)
out$state <- list(poly_alpha = unname(coefs$alpha), poly_norm2 = unname(coefs$norm2),
                  ns_knots = unname(attr(basis, "knots")),
                  ns_boundary = unname(attr(basis, "Boundary.knots")))
write_json(out, file.path(here, "b6_formula_fit_state_R.json"), digits = I(17),
           auto_unbox = TRUE)
