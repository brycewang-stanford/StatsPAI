# R reference for tests/reference_parity/test_cic_qte_parity.py:
# qte::cic (qte >= 2.1.0) on _fixtures/cic_qte_panel.csv, ATT and deciles.
# qte 2.1.0 replaced CiC() with cic(); the treated group is coded by its
# first treated period (2), the controls by 0. Point estimates only, so the
# bootstrap draws (biters) do not enter. Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_cic_qte_panel_R.R
suppressPackageStartupMessages({ library(qte); library(jsonlite) })
if (packageVersion("qte") < "2.1.0") stop("needs qte >= 2.1.0")
probs <- seq(0.1, 0.9, 0.1)
df <- read.csv("tests/reference_parity/_fixtures/cic_qte_panel.csv",
               colClasses = c(y = "numeric"))
df$G <- ifelse(df$treat == 1, 2, 0)
fit <- function(...) suppressWarnings(cic(
  yname = "y", gname = "G", tname = "t", idname = "id", data = df,
  biters = 2, ...
))
writeLines(toJSON(list(
  att = fit()$attgt_results$att,
  qtt = fit(gt_type = "qtt", probs = probs)$overall$qtt,
  probs = probs,
  R = R.version.string,
  qte_version = as.character(packageVersion("qte"))
), digits = NA, auto_unbox = TRUE, pretty = TRUE),
"tests/reference_parity/_fixtures/cic_qte_panel_R.json")
