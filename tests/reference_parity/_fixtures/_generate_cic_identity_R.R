# R reference for tests/reference_parity/test_cic_exact_rank_parity.py.
# cic_identity.csv: balanced panel, 312 control and 312 treated units; the
# treated units' period-1 outcomes equal the controls' and their period-2
# outcomes follow the controls' map y -> 0.5 + 1.3 y, so the true ATT and
# every QTE are 0. Needs qte 2.0.0 (CiC() was removed in 2.1.0): the
# fixture records the old rounding, see _generate_cic_qte21_R.R for 2.1.0.
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_cic_identity_R.R
suppressPackageStartupMessages({ library(qte); library(jsonlite) })
df <- read.csv("tests/reference_parity/_fixtures/cic_identity.csv")
r <- suppressWarnings(CiC(y ~ treat, t = 2, tmin1 = 1, tname = "t", idname = "id",
         data = df, panel = TRUE, se = FALSE, probs = seq(0.1, 0.9, 0.1)))
writeLines(toJSON(list(ate = r$ate, qte = unname(r$qte),
                       R = R.version.string,
                       qte_version = as.character(packageVersion("qte"))),
                  digits = NA, auto_unbox = TRUE, pretty = TRUE),
           "tests/reference_parity/_fixtures/cic_identity_R.json")
