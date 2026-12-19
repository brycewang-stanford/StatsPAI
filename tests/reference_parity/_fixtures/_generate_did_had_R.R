# Reference numbers for tests/reference_parity/test_did_had_family_parity.py
# R DIDHAD::did_had (de Chaisemartin, Ciccia, D'Haultfoeuille and Knau), the
# authors' R implementation, used as a black box on the committed panel that
# the Stata reference (tests/stata_parity/option_parity/87_did_had.do) reads.
# Run from this directory: Rscript _generate_did_had_R.R
suppressPackageStartupMessages({
  library(DIDHAD)
  library(jsonlite)
})
d <- read.csv("../../stata_parity/option_parity/data_87_did_had.csv")
r <- did_had(d, "y", "g", "t", "d",
  effects = 3, placebo = 2, yatchew = TRUE, graph_off = TRUE
)$results
m <- r$resmat
y <- r$yatchew_test
out <- list(`_meta` = list(
  R = R.version.string,
  DIDHAD = as.character(packageVersion("DIDHAD")),
  nprobust = as.character(packageVersion("nprobust")),
  YatchewTest = as.character(packageVersion("YatchewTest")),
  data = "tests/stata_parity/option_parity/data_87_did_had.csv",
  call = "did_had(d, 'y', 'g', 't', 'd', effects = 3, placebo = 2, yatchew = TRUE)"
))
for (i in seq_len(nrow(m))) {
  nm <- rownames(m)[i]
  out[[nm]] <- list(
    estimate = m[i, 1], se = m[i, 2], ci_lo = m[i, 3], ci_hi = m[i, 4],
    n_groups = m[i, 5], bw = m[i, 6], n_in_bw = m[i, 7],
    qug_t = if (is.na(m[i, 8])) NULL else m[i, 8],
    qug_p = if (is.na(m[i, 9])) NULL else m[i, 9],
    rel_time = m[i, 10],
    yatchew_s2_lin = y[nm, 1], yatchew_s2_diff = y[nm, 2],
    yatchew_t = y[nm, 3], yatchew_p = y[nm, 4], yatchew_n = y[nm, 5]
  )
}
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE), "did_had_R.json")
