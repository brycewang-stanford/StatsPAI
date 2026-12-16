#!/usr/bin/env Rscript
# =====================================================================
#  R reference for test_qte21_parity.py: qte >= 2.1.0 (CRAN, November
#  2026; the version in tests/r_parity/renv.lock since 2026-12-16).
#
#  qte 2.1.0 replaced the two-period API (QDiD / MDiD / panel.qtet) that
#  _generate_qte_panel_R.R and _generate_qte_panel_qtet_R.R call with the
#  group-time API of ptetools. Those older fixtures stay frozen at qte
#  1.3.1. This script records the 2.1.0 point estimates that
#  sp.qdid(quantile_type=1) and sp.panel_qtet(quantile_type=1) reproduce.
#
#  Mapping from the old calls (no covariates, gt_type = "qtt",
#  the curve is $overall$qtt):
#    two periods   pre -> t = 1, post -> t = 2; treated G = 2, control G = 0
#                  qdid(...) / mdid(...)
#    three periods t-2, t-1, t -> t = 1, 2, 3; treated G = 3, control G = 0
#                  panel_qtt(...)
#  Point estimates are deterministic; biters only drives the standard
#  errors, which this fixture does not record.
#
#  Two data sets, both read from committed CSV bytes:
#    lalonde  qte_lalonde_panel.csv (qte::lalonde.psid.panel; years 1974,
#             1975, 1978). Earnings with many zeros, so the type-1 and
#             type-7 conventions part by up to ~3e3 at low quantiles.
#    synth    qte21_synth_panel.csv, written here once from a fixed seed
#             (continuous outcome, unequal arm sizes, a scale effect), so
#             the test is not only about mass points.
#
#  Run from the repository root:
#    Rscript tests/reference_parity/_fixtures/_generate_qte21_R.R
#  Environment: R 4.5.2 / qte 2.1.0 (see _meta in the output).
# =====================================================================
suppressPackageStartupMessages({ library(qte); library(jsonlite) })
if (packageVersion("qte") < "2.1.0") stop("needs qte >= 2.1.0")

FIX <- "tests/reference_parity/_fixtures"
PROBS <- seq(0.05, 0.95, 0.05)

# ---- synthetic continuous panel (written once, then read back) -------
synth_path <- file.path(FIX, "qte21_synth_panel.csv")
if (!file.exists(synth_path)) {
  set.seed(20261216)
  n1 <- 140; n0 <- 260; n <- n1 + n0
  a <- rnorm(n)
  rows <- list()
  for (per in 1:3) {
    y0 <- exp(0.5 * (a + rnorm(n) + 0.3 * per))
    treat <- as.integer(seq_len(n) > n0)
    y <- ifelse(treat == 1 & per == 3, 1.5 * y0 + 0.2, y0)
    rows[[per]] <- data.frame(id = seq_len(n), per = per,
                              y = round(y, 6), treat = treat)
  }
  write.csv(do.call(rbind, rows), synth_path, row.names = FALSE)
}

fit <- function(fn, df) {
  r <- suppressWarnings(fn(yname = "y", gname = "G", tname = "t",
                           idname = "id", data = df, biters = 2,
                           gt_type = "qtt", probs = PROBS))
  as.numeric(r$overall$qtt)
}

run <- function(df, pre, post, prepre) {
  two <- df[df$per %in% c(pre, post), ]
  two$t <- ifelse(two$per == post, 2, 1)
  two$G <- ifelse(two$treat == 1, 2, 0)
  three <- df[df$per %in% c(prepre, pre, post), ]
  three$t <- match(three$per, c(prepre, pre, post))
  three$G <- ifelse(three$treat == 1, 3, 0)
  list(qdid = fit(qdid, two), mdid = fit(mdid, two),
       panel_qtt = fit(panel_qtt, three))
}

lal <- read.csv(file.path(FIX, "qte_lalonde_panel.csv"))
lal <- data.frame(id = lal$id, per = lal$year, y = lal$re, treat = lal$treat)
syn <- read.csv(synth_path)

out <- list(
  probs = PROBS,
  lalonde = run(lal, pre = 1975, post = 1978, prepre = 1974),
  synth = run(syn, pre = 2, post = 3, prepre = 1),
  `_meta` = list(
    generated_by = "_generate_qte21_R.R",
    r_version = R.version.string,
    qte_version = as.character(packageVersion("qte")),
    BMisc_version = as.character(packageVersion("BMisc")),
    ptetools_version = as.character(packageVersion("ptetools")),
    lalonde = list(csv = "qte_lalonde_panel.csv", t = 1978, tmin1 = 1975,
                   tmin2 = 1974),
    synth = list(csv = "qte21_synth_panel.csv", t = 3, tmin1 = 2, tmin2 = 1)
  )
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           file.path(FIX, "qte21_R.json"))
cat("wrote qte21_R.json\n")
