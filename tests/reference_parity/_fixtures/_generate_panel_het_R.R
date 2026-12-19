# plm references for sp.pcdtest / sp.cortab / sp.cips / sp.xtmg / sp.xtrc.
# Run in this folder:
#   python _generate_panel_het_data.py
#   Rscript _generate_panel_het_R.R        -> panel_het_R.json
# Every number is written with 17 significant digits.
suppressMessages({library(plm); library(jsonlite)})
d  <- read.csv("panel_het.csv")
rw <- read.csv("panel_het_rw.csv")
sw <- read.csv("panel_het_swamy.csv")
p  <- pdata.frame(d, index = c("id", "t"))
pu <- pdata.frame(d[d$unb == 1, ], index = c("id", "t"))
pr <- pdata.frame(rw, index = c("id", "t"))
ps <- pdata.frame(sw, index = c("id", "t"))
f  <- y ~ x1 + x2

out <- list(versions = list(R = R.version.string,
                            plm = as.character(packageVersion("plm"))))

ht <- function(h) list(statistic = unname(h$statistic),
                       pvalue = if (is.null(h$p.value)) NULL else unname(h$p.value))

# ---- pcdtest -------------------------------------------------------------
# (a) formula interface on the unbalanced panel: residuals of unit-by-unit OLS
for (tt in c("cd", "lm", "sclm", "rho", "absrho"))
  out$pcdtest$formula_unbalanced[[tt]] <- ht(pcdtest(f, data = pu, test = tt))
# (b) a series, balanced (bcsclm needs a balanced panel)
for (tt in c("cd", "lm", "sclm", "bcsclm", "rho", "absrho"))
  out$pcdtest$series[[tt]] <- ht(pcdtest(p$y, test = tt))
# (c) a series, unbalanced
for (tt in c("cd", "lm", "sclm", "rho", "absrho"))
  out$pcdtest$series_unbalanced[[tt]] <- ht(pcdtest(pu$y, test = tt))
# (d) local tests with a row-standardised ring: i neighbours i - 1 and i + 1
n <- 12
W <- matrix(0, n, n)
for (i in 1:n) { W[i, ((i - 2) %% n) + 1] <- 0.5; W[i, (i %% n) + 1] <- 0.5 }
for (tt in c("cd", "lm", "sclm", "rho", "absrho"))
  out$pcdtest$local[[tt]] <- ht(pcdtest(p$y, test = tt, w = W))
# (e) on the residuals of the CCE mean-group fit
cm <- pmg(f, data = p, model = "cmg")
out$pcdtest$cmg_residuals$cd <- ht(pcdtest(resid(cm), test = "cd"))

# ---- cortab --------------------------------------------------------------
ct <- cortab(p$y, grouping = p$region)
ct[upper.tri(ct)] <- t(ct)[upper.tri(ct)]
out$cortab <- list(groups = rownames(ct), matrix = unname(ct))

# ---- cipstest ------------------------------------------------------------
for (ty in c("none", "drift", "trend")) for (lg in 1:3) {
  h <- suppressWarnings(cipstest(pr$x, type = ty, lags = lg))
  out$cips[[paste0(ty, "_", lg)]] <- list(statistic = unname(h$statistic))
}
out$cips$cmg_residuals_none_1 <- list(statistic = unname(
  suppressWarnings(cipstest(resid(cm), type = "none", lags = 1))$statistic))

# ---- pmg / pcce ----------------------------------------------------------
est <- function(m) list(names = names(coef(m)), coef = unname(coef(m)),
                        se = unname(sqrt(diag(vcov(m)))))
for (m in c("mg", "dmg", "cmg")) {
  out$pmg$balanced[[m]] <- est(pmg(f, data = p, model = m))
  out$pmg$unbalanced[[m]] <- est(pmg(f, data = pu, model = m))
  out$pmg$balanced_trend[[m]] <- est(pmg(f, data = p, model = m, trend = TRUE))
  out$pmg$unbalanced_trend[[m]] <- est(pmg(f, data = pu, model = m, trend = TRUE))
}
out$pcce$balanced <- est(pcce(f, data = p, model = "p"))
out$pcce$unbalanced <- est(pcce(f, data = pu, model = "p"))
out$pcce$balanced_trend <- est(pcce(f, data = p, model = "p", trend = TRUE))
out$pcce$unbalanced_trend <- est(pcce(f, data = pu, model = "p", trend = TRUE))

# ---- pooltest ------------------------------------------------------------
np <- pvcm(f, data = p, model = "within")
pt <- function(h) list(F = unname(h$statistic), df1 = unname(h$parameter[1]),
                       df2 = unname(h$parameter[2]), p = unname(h$p.value))
out$pooltest$pooled <- pt(pooltest(plm(f, data = p, model = "pooling"), np))
out$pooltest$within <- pt(pooltest(plm(f, data = p, model = "within"), np))

# ---- pvcm, model = "random" (Swamy) --------------------------------------
m <- pvcm(y ~ x, data = ps, model = "random")
out$pvcm$swamy <- c(est(m), list(Delta = unname(m$Delta)))
out$pvcm$het_balanced <- est(pvcm(f, data = p, model = "random"))
out$pvcm$het_unbalanced <- est(suppressWarnings(pvcm(f, data = pu, model = "random")))
# z is constant inside unit 3, so that unit cannot estimate its coefficient
d$z <- ifelse(d$id == 3, 1, d$x2)
pz <- pdata.frame(d, index = c("id", "t"))
out$pvcm$collinear_unit <- est(suppressWarnings(pvcm(y ~ x1 + z, data = pz, model = "random")))

write_json(out, "panel_het_R.json", auto_unbox = TRUE, digits = I(17), pretty = TRUE, null = "null")
