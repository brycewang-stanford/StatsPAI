# Option values of the spatial functions that no older fixture exercises
# (tests/reference_parity/test_option_values_spatial_R_parity.py).
#
#   cd tests/reference_parity/_fixtures
#   Rscript _generate_option_values_spatial_R.R
#
# Every package is run as a black box on files other generators wrote:
# spatial_rates_esda_R.json (columbus and nc.sids with their neighbour
# lists), spatial_survey_georgia.csv, dec20_spatial_did*.csv,
# dec20_spatial_lat.gal, dec20_spatial_knn.gwt, spatial_panel_serial.csv.
suppressPackageStartupMessages({
  library(spdep); library(spatialreg); library(GWmodel); library(sf)
  library(fixest); library(splm); library(plm); library(jsonlite)
})
v <- function(p) as.character(packageVersion(p))
out <- list(meta = list(R = R.version.string, spdep = v("spdep"),
  spatialreg = v("spatialreg"), GWmodel = v("GWmodel"), fixest = v("fixest"),
  splm = v("splm")))
src <- fromJSON("spatial_rates_esda_R.json", simplifyVector = FALSE)
as_nb <- function(l) {
  nb <- lapply(l, function(z) if (length(z)) as.integer(unlist(z)) + 1L else 0L)
  class(nb) <- "nb"; attr(nb, "region.id") <- as.character(seq_along(nb)); nb
}
num <- function(z) as.numeric(unlist(z))
col <- data.frame(CRIME = num(src$columbus$CRIME), INC = num(src$columbus$INC),
                  HOVAL = num(src$columbus$HOVAL))
cnb <- as_nb(src$columbus$nb)
m2 <- lm(CRIME ~ INC + HOVAL, col)

# ---- moran(two_tailed = False), moran_local(alternative) -------------------
for (sty in c("W", "B")) {
  lw <- nb2listw(cnb, style = sty)
  for (rd in c(TRUE, FALSE)) {
    g <- moran.test(col$CRIME, lw, randomisation = rd, alternative = "greater")
    out[[paste("moran", sty, rd, sep = "_")]] <-
      c(unname(g$estimate), unname(g$statistic), g$p.value)
  }
  for (alt in c("less", "greater", "two.sided")) {
    l <- localmoran(col$CRIME, lw, alternative = alt)
    out[[paste("localmoran", sty, alt, sep = "_")]] <- unname(unclass(l)[, 1:5])
  }
  # moran_local_residuals(method = "normal") and alternative = "less"
  for (alt in c("less", "greater", "two.sided")) {
    s <- as.data.frame(localmoran.sad(m2, nb = cnb, style = sty, alternative = alt))
    e <- as.data.frame(localmoran.exact(m2, nb = cnb, style = sty, alternative = alt))
    out[[paste("resid_local", sty, alt, sep = "_")]] <- list(
      sad_names = names(s), sad = unname(as.matrix(s)),
      exact = unname(as.matrix(e[, sapply(e, is.numeric)])))
  }
  # lm_tests(row_normalize = )
  r <- lm.RStests(m2, lw, test = "all")
  out[[paste0("rstests_", sty)]] <- lapply(r, function(z) c(unname(z$statistic), z$p.value))
  # gns(row_normalize = ): Durbin terms without the lagged constant
}

# ---- eb_moran(alternative): moran.test on the standardised rates -----------
nb <- as_nb(src$nc$nb); n <- num(src$nc$cases); x <- num(src$nc$pop)
set.seed(1)
for (sty in c("W", "B")) {
  lw <- nb2listw(nb, style = sty, zero.policy = TRUE)
  z <- EBImoran.mc(n, x, lw, nsim = 9, zero.policy = TRUE)$z
  for (alt in c("less", "greater", "two.sided")) {
    t <- moran.test(z, lw, alternative = alt, zero.policy = TRUE,
                    adjust.n = FALSE)
    out[[paste("ebmoran", sty, alt, sep = "_")]] <-
      c(unname(t$estimate), unname(t$statistic), t$p.value)
  }
}

# ---- gwr / gwr_bandwidth / mgwr without a constant -------------------------
ge <- read.csv("spatial_survey_georgia.csv")
pts <- st_as_sf(ge, coords = c("X", "Y"))
f0 <- PctBach ~ PctRural + PctPov + PctBlack - 1
vars <- c("PctRural", "PctPov", "PctBlack")
g <- gwr.basic(f0, data = pts, bw = 50, kernel = "bisquare", adaptive = TRUE)
s <- as.data.frame(g$SDF)
out$gwr0 <- list(betas = unname(as.matrix(s[, vars])),
                 se = unname(as.matrix(s[, paste0(vars, "_SE")])),
                 yhat = s$yhat, diag = g$GW.diagnostic)
for (ap in c("AICc", "CV")) for (k in c("bisquare", "gaussian")) {
  invisible(capture.output(b <- bw.gwr(f0, data = pts, approach = ap, kernel = k,
                                       adaptive = TRUE)))
  out[[paste("bw0", ap, k, sep = "_")]] <- b
}
# exp(-u^2) is the Gaussian kernel at bandwidth h / sqrt(2)
bw <- c(60, 90, 120)
for (cfg in list(c("bisquare", 0), c("gaussian", 1))) {
  h <- if (cfg[1] == "gaussian") c(90000, 120000, 160000) else bw
  invisible(capture.output(mg <- gwr.multiscale(
    f0, data = pts, kernel = cfg[1], adaptive = cfg[1] == "bisquare", bws0 = h,
    bw.seled = rep(TRUE, 3), predictor.centered = rep(FALSE, 3),
    threshold = 1e-13, max.iterations = 50000,
    criterion = if (cfg[2] == 0) "dCVR" else "CVR",
    force.armadillo = TRUE, hatmatrix = FALSE)))
  s <- as.data.frame(mg$SDF)
  out[[paste0("mgwr0_", cfg[1])]] <- list(bws = h, betas = unname(as.matrix(s[, vars])),
                                          yhat = s$yhat)
}

# ---- spatial_did: raw weights, event study with two reference periods ------
d <- read.csv("dec20_spatial_did.csv")
W <- as.matrix(read.csv("dec20_spatial_did_W.csv"))
d <- d[order(d$time, d$unit), ]
lagw <- function(col, M) unlist(lapply(split(col, d$time), function(s) drop(M %*% s)))
none <- ssc(K.fixef = "none")
tab <- function(m) list(coef = as.list(coef(m)), se = as.list(se(m)),
                        p = as.list(pvalue(m)))
d$wd <- lagw(d$d, W)
out$did_raw_cluster <- tab(feols(y ~ d + wd | unit + time, d, cluster = ~unit, ssc = none))
out$did_raw_robust <- tab(feols(y ~ d + wd | unit + time, d, vcov = "hetero", ssc = none))
first <- tapply(ifelse(d$d > 0, d$time, NA), d$unit, function(z) if (all(is.na(z))) NA else min(z, na.rm = TRUE))
d$rel <- d$time - first[as.character(d$unit)]
Wr <- W / rowSums(W)
for (cf in list(list("base1_W", -1, Wr), list("base2_W", -2, Wr), list("base2_raw", -2, W))) {
  ks <- setdiff(-2:2, cf[[2]]); rhs <- c()
  for (k in ks) {
    nm <- sub("-", "m", paste0("E", k))
    d[[nm]] <- as.numeric(!is.na(d$rel) & d$rel == k)
    d[[paste0("S", nm)]] <- lagw(d[[nm]], cf[[3]])
    rhs <- c(rhs, nm, paste0("S", nm))
  }
  m <- feols(as.formula(paste("y ~", paste(rhs, collapse = "+"), "| unit + time")),
             d, cluster = ~unit, ssc = none)
  lead <- grep("^Em", names(coef(m)), value = TRUE)
  q <- function(nms) { b <- coef(m)[nms]; as.numeric(t(b) %*% solve(vcov(m)[nms, nms, drop = FALSE], b)) }
  out[[paste0("did_es_", cf[[1]])]] <- c(tab(m), list(wald = c(q(lead), q(paste0("S", lead)))))
}

# ---- read_gal / read_gwt in a given order of the units ---------------------
ids <- c(30:16, 1:15)
a <- read.gal("dec20_spatial_lat.gal", region.id = ids)
out$gal_order <- list(ids = ids, neighbours = lapply(a, as.integer))

# ---- spatial_panel(W_error = ) with pooled errors ---------------------------
p <- read.csv("spatial_panel_serial.csv")
nr <- 5; nc <- 6; N <- 30; M <- matrix(0, N, N)
for (i in 1:nr) for (j in 1:nc) {
  k <- (i - 1) * nc + j
  if (j < nc) { M[k, k + 1] <- 1; M[k + 1, k] <- 1 }
  if (i < nr) { M[k, k + nc] <- 1; M[k + nc, k] <- 1 }
}
M <- M / rowSums(M)
M2 <- (M %*% M > 0) * 1; diag(M2) <- 0; M2 <- M2 / rowSums(M2)
for (er in c("sem", "semre", "semsr")) {
  m <- spreml(y ~ x1 + x2, p, w = M, w2 = M2, errors = er, lag = TRUE)
  out[[paste0("w2_", er)]] <- list(b = as.numeric(m$coefficients),
    err = as.list(m$errcomp), ar = as.numeric(m$arcoef), ll = as.numeric(m$logLik))
}
write_json(out, "option_values_spatial_R.json", digits = NA, auto_unbox = TRUE,
           null = "null", na = "null")
