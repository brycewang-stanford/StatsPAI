# Reference values for sp.probit / sp.cloglog(information="expected")
# checked in tests/reference_parity/test_binary_information_parity.py.
# Run from this folder:  Rscript _generate_binary_information_R.R
# binary_information.csv is synthetic (600 rows), made by
#   rng = np.random.default_rng(20261216); x1 = rng.normal(size=n);
#   x2 = rng.binomial(1, 0.4, n); eta = -0.7 + 0.6 x1 - 0.5 x2;
#   y = uniform < 1 - exp(-exp(eta)); x1 rounded to 6 places
# glm() inverts the expected information for every link; the sandwich
# (HC0, HC1) uses the same bread.
suppressMessages({library(sandwich); library(jsonlite)})
d <- read.csv("binary_information.csv")
out <- list()
for (lk in c("probit", "cloglog")) {
  m <- glm(y ~ x1 + x2, data = d, family = binomial(link = lk),
           control = glm.control(epsilon = 1e-14, maxit = 100))
  out[[lk]] <- list(
    coef = unname(coef(m)),
    se = unname(sqrt(diag(vcov(m)))),
    se_hc0 = unname(sqrt(diag(vcovHC(m, type = "HC0")))),
    se_hc1 = unname(sqrt(diag(vcovHC(m, type = "HC1"))))
  )
}
out$versions <- list(R = R.version.string,
                     sandwich = as.character(packageVersion("sandwich")))
write_json(out, "binary_information_R.json", digits = NA, auto_unbox = TRUE, pretty = TRUE)
