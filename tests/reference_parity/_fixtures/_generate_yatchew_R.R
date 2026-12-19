# Reference numbers for tests/reference_parity/test_yatchew_parity.py
# R YatchewTest::yatchew_test (de Chaisemartin, D'Haultfoeuille, Ciccia, Knau
# and Sow), used as a black box. Run from this directory:
#   Rscript _generate_yatchew_R.R
suppressPackageStartupMessages({
  library(YatchewTest)
  library(jsonlite)
})
d <- read.csv("yatchew_data.csv")
out <- list(`_meta` = list(
  R = R.version.string,
  YatchewTest = as.character(packageVersion("YatchewTest")),
  data = "yatchew_data.csv", n = nrow(d)
))
for (yv in c("y_lin", "y_quad", "y_flat")) {
  for (ord in 0:2) {
    for (hr in c(FALSE, TRUE)) {
      r <- yatchew_test(d, yv, "x", het_robust = hr, order = ord)$results
      out[[sprintf("%s|order%d|hr%d", yv, ord, as.integer(hr))]] <- list(
        s2_lin = r[1, 1], s2_diff = r[1, 2], statistic = r[1, 3],
        pvalue = r[1, 4], n = r[1, 5]
      )
    }
  }
}
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE), "yatchew_R.json")
