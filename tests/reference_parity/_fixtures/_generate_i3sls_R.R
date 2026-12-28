# Reference numbers of tests/reference_parity/test_i3sls_parity.py.
# R systemfit: iterated 3SLS with either divisor, and its first iterations.
# Run in this folder: Rscript _generate_i3sls_R.R
suppressMessages({library(systemfit); library(jsonlite)})
d <- na.omit(read.csv("i3sls_data.csv"))
eqs <- list(a = y1 ~ y2 + x1 + x2, b = y2 ~ y1 + y3 + x2 + w1,
            c = y3 ~ y1 + x1 + w2 + w3)
fit <- function(maxit, tol, cov, ...) {
  m <- suppressWarnings(systemfit(eqs, "3SLS", inst = ~ x1 + x2 + w1 + w2 + w3,
    data = d, maxit = maxit, tol = tol, methodResidCov = cov, ...))
  list(term = names(coef(m)), b = unname(coef(m)), se = unname(sqrt(diag(vcov(m)))),
       iter = m$iter)
}
out <- list(
  plain = fit(1000, 1e-14, "noDfCor"), dfk = fit(1000, 1e-14, "geomean"),
  con = fit(1000, 1e-14, "noDfCor", restrict.matrix = "a_x2 + b_x2 = 0"),
  iter1 = fit(1, 1e-300, "noDfCor"), iter2 = fit(2, 1e-300, "noDfCor"),
  iter3 = fit(3, 1e-300, "noDfCor"),
  versions = list(R = as.character(getRversion()),
                  systemfit = as.character(packageVersion("systemfit"))))
write_json(out, "i3sls_R.json", digits = I(17), auto_unbox = TRUE, pretty = TRUE)
