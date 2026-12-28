#!/usr/bin/env Rscript
# =====================================================================
#  R reference for sp.qdid(method = "ddid2", quantile_type = 1):
#  qte 2.1.0 ddid(), the distributional DiD of Callaway, Li and Oka
#  (2018). qte 2.0.0 renamed ddid2() to ddid(); 2.1.0 removed ddid2().
#
#  Same data and coding as _generate_qte21_R.R (kept separate so that
#  qte21_R.json is not regenerated): two periods pre -> t = 1,
#  post -> t = 2, treated G = 2, control G = 0, no covariates,
#  gt_type = "qtt", the curve is $overall$qtt and the ATT $att$overall$att.
#  Point estimates are deterministic; biters only drives the standard
#  errors, which this fixture does not record.
#
#  Run from the repository root:
#    Rscript tests/reference_parity/_fixtures/_generate_qte21_ddid_R.R
#  Environment: R 4.5.2 / qte 2.1.0 (see _meta in the output).
# =====================================================================
suppressPackageStartupMessages({ library(qte); library(jsonlite) })
if (packageVersion("qte") < "2.1.0") stop("needs qte >= 2.1.0")

FIX <- "tests/reference_parity/_fixtures"
PROBS <- seq(0.05, 0.95, 0.05)

fit <- function(df, pre, post) {
  two <- df[df$per %in% c(pre, post), ]
  two$t <- ifelse(two$per == post, 2, 1)
  two$G <- ifelse(two$treat == 1, 2, 0)
  r <- suppressWarnings(ddid(yname = "y", gname = "G", tname = "t",
                             idname = "id", data = two, biters = 2,
                             gt_type = "qtt", probs = PROBS))
  list(qtt = as.numeric(r$overall$qtt), att = r$att$overall$att)
}

lal <- read.csv(file.path(FIX, "qte_lalonde_panel.csv"))
lal <- data.frame(id = lal$id, per = lal$year, y = lal$re, treat = lal$treat)
syn <- read.csv(file.path(FIX, "qte21_synth_panel.csv"))

out <- list(
  probs = PROBS,
  lalonde = fit(lal, pre = 1975, post = 1978),
  synth = fit(syn, pre = 2, post = 3),
  `_meta` = list(
    generated_by = "_generate_qte21_ddid_R.R",
    r_version = R.version.string,
    qte_version = as.character(packageVersion("qte")),
    BMisc_version = as.character(packageVersion("BMisc")),
    ptetools_version = as.character(packageVersion("ptetools")),
    lalonde = list(csv = "qte_lalonde_panel.csv", t = 1978, tmin1 = 1975),
    synth = list(csv = "qte21_synth_panel.csv", t = 3, tmin1 = 2)
  )
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           file.path(FIX, "qte21_ddid_R.json"))
cat("wrote qte21_ddid_R.json\n")
