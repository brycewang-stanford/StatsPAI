# R references for the 2026-12-20 spatial comparisons
# (tests/reference_parity/test_dec20_spatial_R_parity.py).
#
#   python _generate_dec20_spatial_data.py
#   R_LIBS=~/.statspai-rlib-pc-synth Rscript _generate_dec20_spatial_R.R
#
# Every package is run as a black box on the files written by the data
# generator. Writes dec20_spatial_R.json with 17 significant digits.
suppressMessages({
  library(spdep); library(fixest); library(conleyreg)
  library(spatstat.geom); library(spatstat.explore)
  library(lctools); library(aspace); library(pracma); library(jsonlite)
})
ver <- function(p) as.character(packageVersion(p))
out <- list(meta = list(
  R = R.version.string, spdep = ver("spdep"), fixest = ver("fixest"),
  conleyreg = ver("conleyreg"), spatstat.explore = ver("spatstat.explore"),
  spatstat.geom = ver("spatstat.geom"), lctools = ver("lctools"),
  aspace = ver("aspace"), pracma = ver("pracma")))

# ---- read_gal / read_gwt: spdep::read.gal, read.gwt2nb -------------------
nb <- read.gal("dec20_spatial_lat.gal")
out$gal <- list(region_id = as.integer(attr(nb, "region.id")),
                neighbours = lapply(nb, as.integer))
gw <- suppressWarnings(read.gwt2nb("dec20_spatial_knn.gwt"))
out$gwt <- list(region_id = as.integer(attr(gw, "region.id")),
                neighbours = lapply(gw, as.integer),
                dist = attr(gw, "GeoDa")$dist)

# ---- spatial_did: fixest (cluster, robust) and conleyreg ------------------
d <- read.csv("dec20_spatial_did.csv")
W <- as.matrix(read.csv("dec20_spatial_did_W.csv"))
Wr <- W / rowSums(W)
d <- d[order(d$time, d$unit), ]
d$wd <- unlist(lapply(split(d, d$time), function(s) drop(Wr %*% s$d)))
tab <- function(m) {
  ct <- coeftable(m)
  list(coef = as.list(ct[, 1]), se = as.list(ct[, 2]), t = as.list(ct[, 3]),
       vcov = matrix(as.numeric(vcov(m)), nrow(ct)))
}
none <- ssc(K.fixef = "none")
sd <- list(
  # StatsPAI's small-sample factor counts the slopes only: K.fixef = "none"
  cluster = tab(feols(y ~ d + wd | unit + time, d, cluster = ~unit, ssc = none)),
  robust = tab(feols(y ~ d + wd | unit + time, d, vcov = "hetero", ssc = none)),
  cov_cluster_region = tab(feols(y ~ d + wd + x | unit + time, d,
                                 cluster = ~region, ssc = none)),
  # fixest's own default (K.fixef = "nonnested"), recorded for the note
  cluster_fixest_default = tab(feols(y ~ d + wd | unit + time, d,
                                     cluster = ~unit)))
for (k in c("bartlett", "uniform")) {
  r <- conleyreg(y ~ d + wd | unit + time, d, dist_cutoff = 100,
                 unit = "unit", time = "time", lat = "lat", lon = "lon",
                 kernel = k, lag_cutoff = 0, verbose = FALSE)
  sd[[paste0("conley_", k)]] <- list(coef = as.list(r[, 1]), se = as.list(r[, 2]))
}
out$spatial_did <- sd

# ---- point patterns --------------------------------------------------------
p <- read.csv("dec20_spatial_points.csv")
xy <- p[, c("x", "y")]
mnc <- calc_mnc(id = 1, points = xy)$ATTRIBUTES
mncw <- calc_mnc(id = 1, points = xy, weighted = TRUE, weights = p$w)$ATTRIBUTES
mdc <- calc_mdc(id = 1, points = xy)$ATTRIBUTES
sdd <- calc_sdd(id = 1, points = xy)$ATTRIBUTES
sde <- calc_sde(id = 1, points = xy)$ATTRIBUTES
sdew <- calc_sde(id = 1, points = xy, weighted = TRUE, weights = p$w)$ATTRIBUTES
gm <- geo_median(as.matrix(xy), tol = 1e-14, maxiter = 100000)
ell <- function(a) list(sigma_x = a$Sigma.x, sigma_y = a$Sigma.y,
                        theta_deg = a$Theta)
out$centrography <- list(
  n = nrow(p), sum_w = sum(p$w),
  mean_center = c(mnc$CENTRE.x, mnc$CENTRE.y),
  weighted_mean_center = c(mncw$CENTRE.x, mncw$CENTRE.y),
  median_center = c(mdc$median.x, mdc$median.y),
  sdd_radius = sdd$SDD.radius, sde = ell(sde), sde_weighted = ell(sdew),
  geo_median = unname(gm$p))

X <- ppp(p$x, p$y, window = owin(c(0, 1000), c(0, 1000)))
quad <- list()
for (g in list(c(3, 3), c(4, 2), c(5, 5))) {
  qc <- quadratcount(X, nx = g[1], ny = g[2])
  qt <- suppressWarnings(quadrat.test(X, nx = g[1], ny = g[2],
                                      alternative = "clustered"))
  q2 <- suppressWarnings(quadrat.test(X, nx = g[1], ny = g[2]))
  # quadratcount rows run from the top of the window down
  quad[[length(quad) + 1]] <- list(
    nx = g[1], ny = g[2], counts_top_down = unname(unclass(qc)[, , drop = FALSE]),
    chi2 = unname(qt$statistic), df = unname(qt$parameter),
    p_clustered = qt$p.value, p_two_sided = q2$p.value)
}
out$quadrat <- quad

r <- seq(0, 120, by = 5)
out$ripley <- list(
  r = r, n = npoints(X),
  G_raw = Gest(X, r = r, correction = "none")$raw,
  K_un = Kest(X, r = r, correction = "none")$un,
  L_un = Lest(X, r = r, correction = "none")$un)

# lctools counts the point itself among its `Bandwidth` nearest points, so
# Bandwidth = k + 1 is the k-nearest-neighbour graph
gini <- list()
for (k in c(5, 8)) {
  sg <- spGini(as.matrix(xy), k + 1, p$income, WType = "Binary")
  gini[[length(gini) + 1]] <- c(list(k = k), as.list(unlist(sg)))
}
out$spatial_gini <- gini

writeLines(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE),
           "dec20_spatial_R.json")
