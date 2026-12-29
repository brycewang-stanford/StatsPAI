# R references for sp.lpbwselect_ce_dpi, for bwselect='ce-dpi' of sp.lprobust
# and for bandwidth='ce-dpi' of sp.did_had.
#   cd tests/reference_parity/_fixtures && Rscript _generate_ce_dpi_R.R
# Writes ce_dpi_R.csv (one row per evaluation point) and ce_dpi_R.json.
# nprobust (GPL-3) and DIDHAD are run as black boxes; their code was not read.
suppressPackageStartupMessages({library(nprobust); library(DIDHAD); library(jsonlite)})
options(digits = 17, warn = 1)
d <- read.csv("ce_dpi_data.csv", na.strings = "")
ev <- c(0, 0.05, 0.7, 1, 2)
out <- NULL
one <- function(case, y, x, eval = ev, ...) {
  a <- list(y = y, x = x, eval = eval, ...)
  ce <- do.call(lpbwselect, c(a, list(bwselect = "ce-dpi")))$bws
  a$interior <- NULL
  mse <- do.call(lpbwselect, c(a, list(bwselect = "mse-dpi")))$bws
  out <<- rbind(out, data.frame(case = case, eval = eval,
    h = ce[, "h"], b = ce[, "b"], h_mse = mse[, "h"]))
}
for (k in c("epa", "tri", "uni", "gau"))
  for (o in list(c(1, 0), c(3, 0), c(2, 1), c(3, 2)))
    for (i in c(FALSE, TRUE))
      one(paste(k, o[1], o[2], i, "nn"), d$y, d$x, kernel = k, p = o[1], deriv = o[2], interior = i)
for (v in c("hc0", "hc1", "hc2", "hc3")) for (p in c(1, 3))
  one(paste("epa", p, 0, FALSE, v), d$y, d$x, p = p, vce = v)
for (v in c("cr1", "cr2", "cr3")) for (p in c(1, 3))
  one(paste("epa", p, 0, FALSE, v), d$y, d$x, p = p, vce = v, cluster = d$g)
one("nnmatch5", d$y, d$x, nnmatch = 5)
one("bwregul0", d$y, d$x, bwregul = 0)
one("bwcheck90", d$y, d$x, bwcheck = 90)
one("ties", d$y, d$xt)
one("missing", d$ym, d$x)
one("missing_cluster", d$ym, d$x, vce = "cr1", cluster = d$gm)
# The programs fit raw powers of x to the whole sample. Moving the origin of x
# must not change a bandwidth; how much it does is their rounding.
for (s in c(0, -1, 3, 30)) for (p in c(1, 3, 5))
  suppressWarnings(one(paste("origin", s, p), d$y, d$x + s, eval = ev + s, p = p))
# Where the objective reaches zero the line search stops within its tolerance,
# on a side that depends on rounding: R gives two answers for one data set.
for (s in c(0, 0.5))
  one(paste("kink", s), d$y, d$x + s, eval = 0.05 + s, p = 3, kernel = "uni", interior = TRUE)
# x between 0 and 0.01: the line search keeps its absolute tolerance of 1.2e-4,
# which is then coarse, and the bandwidth is not the exact minimum.
for (k in c("epa", "tri", "uni", "gau")) for (o in list(c(1, 0), c(3, 0), c(2, 1))) for (i in c(FALSE, TRUE))
  one(paste("small", k, o[1], o[2], i, "nn"), d$y, d$x / 200, eval = ev / 200, kernel = k, p = o[1], deriv = o[2], interior = i)
for (v in c("hc1", "hc2", "hc3"))
  one(paste("small epa 1 0 FALSE", v), d$y, d$x / 200, eval = ev / 200, vce = v)
one("small epa 1 0 FALSE cr1", d$y, d$x / 200, eval = ev / 200, vce = "cr1", cluster = d$g)
# The criterion for (c x, y / sqrt(c)) is the one for (x, y): the same problem
# searched with a tolerance c times finer.
for (c in c(20, 200)) for (k in c("epa", "gau")) for (i in c(FALSE, TRUE))
  one(paste("finer", c, k, i), d$y / sqrt(c), d$x * c, eval = ev * c, kernel = k, interior = i)
# A constant added to y changes no bandwidth; how much it does is rounding.
for (a in c(0, 1e5)) one(paste("level", a), d$y + a, d$x)
num <- sapply(out, is.numeric)
out[num] <- lapply(out[num], function(v) sprintf("%.17g", v))
write.csv(out, "ce_dpi_R.csv", row.names = FALSE, quote = FALSE)

fit <- function(...) {
  e <- lprobust(d$y, d$x, eval = ev, bwselect = "ce-dpi", ...)$Estimate
  setNames(lapply(colnames(e), function(k) unname(e[, k])), gsub(".", "_", colnames(e), fixed = TRUE))
}
h <- read.csv("../../stata_parity/option_parity/data_87_did_had.csv")
small <- h
small$d <- h$d / 50
# lprobust widens every bandwidth, h and b, to the bwcheck-th nearest row.
wide <- function(...) {
  e <- lprobust(d$y, d$x, eval = ev, bwcheck = 150, ...)$Estimate
  setNames(lapply(colnames(e), function(k) unname(e[, k])), gsub(".", "_", colnames(e), fixed = TRUE))
}
had <- function(..., data = h) {
  r <- did_had(data, "y", "g", "t", "d", effects = 3, placebo = 2, graph_off = TRUE, ...)$results$resmat
  setNames(lapply(rownames(r), function(i) list(estimate = r[i, 1], se = r[i, 2],
    ci_lo = r[i, 3], ci_hi = r[i, 4], bw = r[i, 6], n_in_bw = r[i, 7])), rownames(r))
}
res <- list(
  meta = list(R = R.version.string, nprobust = as.character(packageVersion("nprobust")),
    DIDHAD = as.character(packageVersion("DIDHAD"))),
  eval = ev,
  lprobust = list(default = fit(), triangular = fit(kernel = "tri"), p2d1 = fit(p = 2, deriv = 1)),
  bwcheck150 = list("ce-dpi" = wide(bwselect = "ce-dpi"), "ce-rot" = wide(bwselect = "ce-rot"),
    "mse-dpi" = wide(bwselect = "mse-dpi"), "mse-rot" = wide(bwselect = "mse-rot"),
    "imse-dpi" = wide(bwselect = "imse-dpi"), "imse-rot" = wide(bwselect = "imse-rot"),
    "ce-dpi rho 0.5" = wide(bwselect = "ce-dpi", rho = 0.5), "ce-dpi rho 2" = wide(bwselect = "ce-dpi", rho = 2),
    "h 0.1" = wide(h = 0.1), "h 0.6 b 0.2" = wide(h = 0.6, b = 0.2)),
  did_had = list(epanechnikov = had(bw_method = "ce-dpi"),
    triangular = had(bw_method = "ce-dpi", kernel = "tri"),
    uniform = had(bw_method = "ce-dpi", kernel = "uni")),
  did_had_small_doses = list(epanechnikov = had(bw_method = "ce-dpi", data = small),
    triangular = had(bw_method = "ce-dpi", kernel = "tri", data = small),
    gaussian = had(bw_method = "ce-dpi", kernel = "gau", data = small)),
  # 40 groups: two of the five bandwidths hold fewer than 21 of them
  did_had_few_groups = had(bw_method = "ce-dpi", data = h[h$g > 200 & h$g <= 240, ]))
r <- did_had(h, "y", "g", "t", "d", effects = 1, graph_off = TRUE, bw_method = "ce-dpi", yatchew = TRUE)$results$resmat
res$did_had$effects1 <- list(Effect_1 = list(estimate = r[1, 1], se = r[1, 2], ci_lo = r[1, 3], ci_hi = r[1, 4], bw = r[1, 6], n_in_bw = r[1, 7]))
writeLines(toJSON(res, auto_unbox = TRUE, digits = NA, pretty = TRUE), "ce_dpi_R.json")
