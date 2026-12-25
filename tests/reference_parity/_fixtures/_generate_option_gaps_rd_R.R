# Options of the older RD functions that no comparison had used (2026-12-25).
# Data: rd_iv_hte.csv. Run: Rscript _generate_option_gaps_rd_R.R
# rdrobust 4.0.0, rdhte 0.2.0, rddensity 2.6, rdlocrand 2.0 as black boxes.
suppressMessages({
  library(rdrobust); library(rdhte); library(rddensity)
  library(rdlocrand); library(jsonlite)
})
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f))
d <- read.csv(file.path(here, "rd_iv_hte.csv"))
y <- d$y; x <- d$x
quiet <- function(e) { r <- NULL; invisible(capture.output(r <- suppressWarnings(e))); r }
flat <- function(m) unname(as.numeric(t(m)))
out <- list()

for (b in c("msetwo", "msesum", "msecomb1", "msecomb2", "cerrd", "certwo",
            "cersum", "cercomb1", "cercomb2")) {
  for (m in c("z", "zb")) {
    r <- quiet(rdhte(y = y, x = x, covs.hte = d[[m]], bwselect = b))
    out$rdhte[[paste(m, b, sep = "_")]] <- list(coef = unname(r$Estimate),
      se = unname(r$se.rb), h = flat(r$h))
    w <- quiet(rdbwhte(y = y, x = x, covs.hte = d[[m]], bwselect = b))
    out$rdbwhte[[paste(m, b, sep = "_")]] <- flat(w$h)
  }
}

rob <- function(...) {
  r <- quiet(rdrobust(...))
  list(est = r$coef[1], bc = r$coef[2], se = r$se[1], se_rb = r$se[3], p = r$pv[1],
       p_rb = r$pv[3], ci = unname(r$ci[1, ]), ci_rb = unname(r$ci[3, ]),
       h = unname(r$bws[1, ]), b = unname(r$bws[2, ]))
}
for (v in c("nn", "hc0", "hc1", "hc2", "hc3")) {
  out$balance[[v]] <- lapply(c(z = "z", zb = "zb"), function(m)
    rob(d[[m]], x, c = 0.1, vce = v, level = 90))
  out$summary[[v]] <- rob(y, x, vce = v, level = 90)
  out$sensitivity[[v]] <- lapply(c(0.3, 0.5), function(h)
    rob(y, x, h = h, vce = v, level = 90))
  # a placebo cutoff uses the units of its own side of the true cutoff only
  for (k in c("tri", "epa", "uni"))
    out$placebo[[paste(k, v, sep = "_")]] <- list(
      left = rob(y[x < 0.05], x[x < 0.05], c = -0.4, kernel = k, vce = v, level = 90),
      right = rob(y[x >= 0.05], x[x >= 0.05], c = 0.5, kernel = k, vce = v, level = 90),
      true = rob(y, x, c = 0.05, kernel = k, vce = v, level = 90),
      left_all = rob(y, x, c = -0.4, kernel = k, vce = v, level = 90))
}
for (k in c("tri", "epa", "uni")) for (b in c("mserd", "cerrd", "msetwo"))
  for (p in 1:2)
    out$table[[paste(k, b, p, sep = "_")]] <- rob(y, x, kernel = k, bwselect = b,
      p = p, vce = "hc2", level = 90)

for (n in c(20, 35)) {
  r <- quiet(rddensity(x, binoN = n, binoNW = 6, binoP = 0.4))
  out$density[[paste0("n", n)]] <- list(left = unname(r$bino$LeftWindow),
    right = unname(r$bino$RightWindow), nl = unname(r$bino$LeftN),
    nr = unname(r$bino$RightN), p = unname(r$bino$pval))
}

# the permutation p-value is random; statistic and asymptotic p are not
for (k in c("uniform", "triangular", "epan")) for (p in 0:1) {
  r <- quiet(rdrandinf(y, x, wl = -0.2, wr = 0.2, p = p, kernel = k, reps = 50,
                       seed = 1))
  out$randinf[[paste(k, p, sep = "_")]] <- list(stat = unname(r$obs.stat),
    p = unname(r$asy.pvalue), n = unname(r$sumstats[2, ]))
}
out[["_meta"]] <- list(R = R.version.string,
  rdrobust = as.character(packageVersion("rdrobust")),
  rdhte = as.character(packageVersion("rdhte")),
  rddensity = as.character(packageVersion("rddensity")),
  rdlocrand = as.character(packageVersion("rdlocrand")))
write_json(out, file.path(here, "option_gaps_rd_R.json"), auto_unbox = TRUE,
           digits = NA, pretty = TRUE)
