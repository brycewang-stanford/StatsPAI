# R reference for test_cic_exact_rank_parity.py: qte >= 2.1.0.
#
# qte 2.1.0 (CRAN, November 2026) replaced CiC() with cic() and compares
# the counterfactual rank with a tolerance, so it no longer takes the next
# order statistic when k / n00 * n01 rounds up. This fixture runs it on the
# two data sets the test uses:
#   * _fixtures/cic_identity.csv (true ATT and QTEs exactly 0);
#   * tests/r_parity/data/74_cic.csv (Track A module 74).
# The Track A golden 74_cic_R.json stays at qte 2.0.0, the version pinned in
# tests/r_parity/renv.lock: qte 2.1.0 needs BMisc >= 1.4.11 and
# ptetools >= 1.1.0, and BMisc also backs did / DRDID / did2s.
#
# Run from the repository root with a library holding qte >= 2.1.0:
#   R_LIBS=/path/to/lib Rscript tests/reference_parity/_fixtures/_generate_cic_qte21_R.R
suppressPackageStartupMessages({ library(qte); library(jsonlite) })
if (packageVersion("qte") < "2.1.0") stop("needs qte >= 2.1.0")

probs <- seq(0.1, 0.9, 0.1)

run <- function(path) {
  df <- read.csv(path, colClasses = c(y = "numeric"))
  df$G <- ifelse(df$treat == 1, 2, 0)
  fit <- function(...) suppressWarnings(cic(
    yname = "y", gname = "G", tname = "t", idname = "id", data = df,
    biters = 2, ...
  ))
  att <- fit()
  qtt <- fit(gt_type = "qtt", probs = probs)
  list(att = att$attgt_results$att, qtt = qtt$overall$qtt)
}

writeLines(toJSON(list(
  identity = run("tests/reference_parity/_fixtures/cic_identity.csv"),
  track_a_74 = run("tests/r_parity/data/74_cic.csv"),
  probs = probs,
  R = R.version.string,
  qte_version = as.character(packageVersion("qte")),
  BMisc_version = as.character(packageVersion("BMisc")),
  ptetools_version = as.character(packageVersion("ptetools"))
), digits = NA, auto_unbox = TRUE, pretty = TRUE),
"tests/reference_parity/_fixtures/cic_qte21_R.json")
