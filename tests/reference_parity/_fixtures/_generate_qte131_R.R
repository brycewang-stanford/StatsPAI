#!/usr/bin/env Rscript
# =====================================================================
#  R reference for sp.qdid(quantile_type = 7) against qte 1.3.1 itself:
#    ddid2  qte 1.3.1 ddid2() (Callaway, Li and Oka 2018), no covariates
#    mdid   qte 1.3.1 MDiD(), no covariates (see the trick below)
#  on qte_lalonde_panel.csv (1975 -> 1978) and qte21_synth_panel.csv
#  (period 2 -> 3).
#
#  qte 1.3.1 is not the default library version (that is 2.1.0, which
#  removed these functions). Install it into a private library and point
#  QTE131_LIB at it (default ~/.statspai-rlib-qte131):
#    install.packages(
#      "https://cran.r-project.org/src/contrib/Archive/qte/qte_1.3.1.tar.gz",
#      repos = NULL, type = "source", lib = "~/.statspai-rlib-qte131")
#  It loads with the current BMisc (1.4.11), recorded in _meta.
#
#  MDiD without covariates fails in qte 1.3.1 (and 1.3.0): xformla = NULL
#  stops with "object 'x' not found", xformla = ~1 with "undefined columns
#  selected", and a constant covariate gives NA outcomes. That is why
#  qte_panel_R.json has mdid_cov but no mdid_nocov. MDiD with covariates
#  residualises the outcome on a linear model in group-time dummies and the
#  covariates (its help page). So this script passes one time-invariant
#  covariate x0 whose OLS coefficient is zero by construction: x0 is 0 for
#  every unit except four control units, where it is a null vector of
#  (y_pre, y_post, 1) on those units. Then x0 sums to zero inside each
#  control cell and is orthogonal to y there, so it is orthogonal to every
#  group-time dummy and to the outcome, and lm() gives it a coefficient of
#  zero up to rounding (recorded as x0_coef). MDiD(xformla = ~x0) is then
#  MDiD without covariates up to x0_coef * x0.
#
#  Point estimates only (se = FALSE); they are deterministic.
#
#  Run from the repository root:
#    QTE131_LIB=~/.statspai-rlib-qte131 \
#      Rscript tests/reference_parity/_fixtures/_generate_qte131_R.R
# =====================================================================
LIB <- Sys.getenv("QTE131_LIB", "~/.statspai-rlib-qte131")
.libPaths(c(path.expand(LIB), .libPaths()))
suppressPackageStartupMessages({ library(qte); library(jsonlite) })
if (packageVersion("qte") != "1.3.1") stop("needs qte 1.3.1 in QTE131_LIB")

FIX <- "tests/reference_parity/_fixtures"
PROBS <- seq(0.05, 0.95, 0.05)

run <- function(df, pre, post) {
  two <- df[df$per %in% c(pre, post), ]
  d <- suppressWarnings(ddid2(y ~ treat, t = post, tmin1 = pre, tname = "per",
                              data = two, panel = TRUE, idname = "id",
                              probs = PROBS, se = FALSE))
  # zero-coefficient covariate on the first four control units (by id)
  ids <- sort(unique(two$id[two$treat == 0]))[1:4]
  ypre <- two$y[two$per == pre][match(ids, two$id[two$per == pre])]
  ypost <- two$y[two$per == post][match(ids, two$id[two$per == post])]
  x4 <- MASS::Null(t(rbind(ypre, ypost, 1)))[, 1]
  x4 <- x4 / max(abs(x4))
  two$x0 <- 0
  for (k in 1:4) two$x0[two$id == ids[k]] <- x4[k]
  coef_x0 <- unname(coef(lm(y ~ factor(per) * treat + x0, data = two))["x0"])
  m <- suppressWarnings(MDiD(y ~ treat, xformla = ~x0, t = post, tmin1 = pre,
                             tname = "per", data = two, panel = TRUE,
                             idname = "id", probs = PROBS, se = FALSE))
  list(ddid2 = list(qte = as.numeric(d$qte), ate = d$ate),
       mdid = list(qte = as.numeric(m$qte), ate = m$ate,
                   x0_ids = ids, x0_values = x4, x0_coef = coef_x0))
}

lal <- read.csv(file.path(FIX, "qte_lalonde_panel.csv"))
lal <- data.frame(id = lal$id, per = lal$year, y = lal$re, treat = lal$treat)
syn <- read.csv(file.path(FIX, "qte21_synth_panel.csv"))

out <- list(
  probs = PROBS,
  lalonde = run(lal, pre = 1975, post = 1978),
  synth = run(syn, pre = 2, post = 3),
  `_meta` = list(
    generated_by = "_generate_qte131_R.R",
    r_version = R.version.string,
    qte_version = as.character(packageVersion("qte")),
    BMisc_version = as.character(packageVersion("BMisc")),
    lalonde = list(csv = "qte_lalonde_panel.csv", t = 1978, tmin1 = 1975),
    synth = list(csv = "qte21_synth_panel.csv", t = 3, tmin1 = 2)
  )
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           file.path(FIX, "qte131_R.json"))
cat("wrote qte131_R.json\n")
