# R references for sp.rdsummary with clusters and with a fuzzy treatment
# (2026-12-24): rdrobust at every step of the summary, rddensity, rdpower and
# rdbwselect, on rd_closure.csv. Writes parts_m2_rd_R.json.
#
#   Rscript tests/reference_parity/_fixtures/_generate_parts_m2_rd.R
.libPaths(c(path.expand("~/.statspai-rlib-rd411"), .libPaths()))
suppressPackageStartupMessages({
  library(rdrobust); library(rddensity); library(RDHonest); library(rdpower); library(jsonlite)
})
.f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
if (length(.f)) setwd(dirname(normalizePath(.f)))
d <- read.csv("rd_closure.csv")
i <- seq_len(nrow(d))
d$g <- (i - 1) %/% 12                                 # clusters of twelve rows
d$t <- as.numeric((d$x >= 0) != (i %% 6 == 0))        # one in six does not comply
grab <- function(r) list(
  coef = as.numeric(r$coef), se = as.numeric(r$se), pv = as.numeric(r$pv),
  ci_l = as.numeric(r$ci[, 1]), ci_u = as.numeric(r$ci[, 2]),
  h = as.numeric(r$bws[1, ]), b = as.numeric(r$bws[2, ]), N_h = as.numeric(r$N_h))
one <- function(cl, fz) {
  a <- function(s, z, ...) {
    k <- list(y = s[[z]], x = s$x, ...)
    if (cl) k$cluster <- s$g
    if (fz && z == "y") k$fuzzy <- s$t
    k
  }
  main <- do.call(rdrobust, a(d, "y"))
  h <- main$bws[1, 1]
  o <- list(main = grab(main))
  o$balance <- lapply(c("z1", "z2"), function(z) grab(do.call(rdrobust, a(d, z))))
  o$bw <- list(h = h * seq(0.5, 2, length.out = 7))
  o$bw$fits <- lapply(o$bw$h, function(v) grab(do.call(rdrobust, a(d, "y", h = v))))
  bw <- do.call(rdbwselect, a(d, "y", all = TRUE))$bws
  o$select <- list(names = rownames(bw), h_l = bw[, 1], h_r = bw[, 2], b_l = bw[, 3], b_r = bw[, 4])
  p <- list(data = cbind(d$y, d$x), tau = main$coef[3], plot = FALSE)
  if (cl) p$cluster <- d$g
  if (fz) p$fuzzy <- d$t
  p <- do.call(rdpower, p)
  o$power <- list(power = p$power.rbc, se = p$se.rbc)
  o
}
out <- list(cluster = one(TRUE, FALSE), fuzzy = one(FALSE, TRUE), both = one(TRUE, TRUE))
# rdpower scales a clustered variance by (clusters left + clusters right) /
# clusters: a cluster with rows on both sides counts twice, and its standard
# error is then not rdrobust's. With clusters inside one side the two agree.
d$gs <- 2 * d$g + (d$x >= 0)
nested <- rdrobust(d$y, d$x, cluster = d$gs)
p <- rdpower(data = cbind(d$y, d$x), tau = nested$coef[3], cluster = d$gs, plot = FALSE)
out$power_nested <- list(tau = nested$coef[3], power = p$power.rbc, se = p$se.rbc,
                         se_rdrobust = nested$se[3])
side <- function(v) length(unique(d$g[v]))
out$cluster_counts <- list(all = length(unique(d$g)), left = side(d$x < 0), right = side(d$x >= 0))
hon <- RDHonest(y ~ x, data = d, kern = "triangular", clusterid = d$g, se.method = "EHW")
out$honest_cluster <- as.list(hon$coefficients[1, c("estimate", "std.error", "conf.low",
                                                    "conf.high", "bandwidth", "M")])
out$versions <- sapply(c("rdrobust", "rddensity", "RDHonest", "rdpower"),
                       function(p) as.character(packageVersion(p)))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE), "parts_m2_rd_R.json")
