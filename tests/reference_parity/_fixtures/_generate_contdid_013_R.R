# R reference for tests/reference_parity/test_cgs_continuous_parity.py:
# contdid::cont_did (contdid >= 0.1.3, CRAN) on
# _fixtures/contdid_two_period_panel.csv, three spline specifications.
# contdid 0.1.3 evaluates the reported ATT(d) / ACRT(d) on the basis the
# dose regression was fitted with (its NEWS, #16); 0.1.1 re-anchored the
# basis at the ends of the dose grid. Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_contdid_013_R.R
suppressPackageStartupMessages({ library(contdid); library(jsonlite) })
if (packageVersion("contdid") < "0.1.3") stop("needs contdid >= 0.1.3")
df <- read.csv("tests/reference_parity/_fixtures/contdid_two_period_panel.csv")
grid <- c(1, 31, 61, 90)  # 1-based; the test uses 0, 30, 60, 89
out <- list()
for (spec in list(c(1, 0), c(3, 0), c(3, 2))) {
  res <- suppressWarnings(cont_did(
    yname = "Y", tname = "time_period", idname = "id", dname = "D",
    data = df, gname = "G", target_parameter = "slope",
    aggregation = "dose", treatment_type = "continuous",
    dose_est_method = "parametric", control_group = "nevertreated",
    degree = spec[1], num_knots = spec[2], bstrap = FALSE, cband = FALSE
  ))
  out[[sprintf("d%dk%d", spec[1], spec[2])]] <- list(
    att_d = res$att.d[grid], acrt_d = res$acrt.d[grid],
    overall_att = res$overall_att, overall_acrt = res$overall_acrt
  )
}
out$R <- R.version.string
out$contdid_version <- as.character(packageVersion("contdid"))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           "tests/reference_parity/_fixtures/contdid_013_R.json")
