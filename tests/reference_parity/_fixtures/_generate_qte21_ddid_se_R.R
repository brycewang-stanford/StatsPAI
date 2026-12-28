#!/usr/bin/env Rscript
# =====================================================================
#  Bootstrap standard errors of qte 2.1.0 ddid() (Callaway, Li and Oka
#  2018) for sp.qdid(method = "ddid2"). Same data and coding as
#  _generate_qte21_ddid_R.R. Both programs draw at random, so the test
#  compares two estimates of the same standard error.
#
#  Run from the repository root (about a minute):
#    Rscript tests/reference_parity/_fixtures/_generate_qte21_ddid_se_R.R
# =====================================================================
suppressPackageStartupMessages({ library(qte); library(jsonlite) })
if (packageVersion("qte") < "2.1.0") stop("needs qte >= 2.1.0")
FIX <- "tests/reference_parity/_fixtures"
PROBS <- c(0.1, 0.25, 0.5, 0.75, 0.9)
BITERS <- 2000
syn <- read.csv(file.path(FIX, "qte21_synth_panel.csv"))
two <- syn[syn$per %in% c(2, 3), ]
two$t <- ifelse(two$per == 3, 2, 1)
two$G <- ifelse(two$treat == 1, 2, 0)
set.seed(20261229)
r <- suppressWarnings(ddid(yname = "y", gname = "G", tname = "t",
                           idname = "id", data = two, biters = BITERS,
                           gt_type = "qtt", probs = PROBS))
o <- r$overall
out <- list(
  probs = PROBS, biters = BITERS, qtt = o$qtt, se = o$se,
  lower = o$lower_pw, upper = o$upper_pw,
  `_meta` = list(
    generated_by = "_generate_qte21_ddid_se_R.R",
    r_version = R.version.string,
    qte_version = as.character(packageVersion("qte")),
    csv = "qte21_synth_panel.csv", t = 3, tmin1 = 2
  )
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           file.path(FIX, "qte21_ddid_se_R.json"))
