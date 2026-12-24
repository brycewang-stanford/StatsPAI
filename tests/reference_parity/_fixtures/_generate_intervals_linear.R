# R p-values and confidence limits for the linear family
# (tests/reference_parity/test_intervals_linear_parity.py):
#   fixest  coeftable() / confint() of feols on the feols grid, the weights
#           grid, two-way clustering and the panel layouts
#   lmtest  coeftest() / coefci() on lm with sandwich covariances
# Run from this directory:  Rscript _generate_intervals_linear.R
# Reads feols_grid_data.csv, fast_feols_weights.csv, panel_ssc_data.csv,
# vce_menu_data.csv, iv_hdfe_panel.csv. Writes intervals_linear_R.csv.
suppressPackageStartupMessages({
  library(fixest); library(sandwich); library(lmtest)
})
source("_intervals_dump.R")
setFixest_nthreads(1)
fx <- function(spec, m) {
  ct <- coeftable(m)
  b <- ct[, 1]; names(b) <- rownames(ct)
  iv_wald(spec, b, ct[, 2], ct[, 4], confint(m, level = 0.95),
          confint(m, level = 0.90), degrees_freedom(m, type = "t"))
}
d <- read.csv("feols_grid_data.csv")
fes <- c(none = "y ~ x1 + x2", one = "y ~ x1 + x2 | firm",
         multi = "y ~ x1 + x2 | firm + year")
vcovs <- list(iid = "iid", hetero = "hetero", cr1 = ~g, twoway = ~g + h)
for (fe in names(fes)) for (v in names(vcovs)) for (wt in c("none", "w")) {
  f <- as.formula(fes[[fe]])
  m <- if (wt == "none") feols(f, d, vcov = vcovs[[v]], notes = FALSE)
       else feols(f, d, vcov = vcovs[[v]], weights = ~w, notes = FALSE)
  fx(paste("grid", fe, v, wt, sep = "_"), m)
}
d <- read.csv("fast_feols_weights.csv")
for (fe in c("one", "two")) for (wt in c("none", "w")) for (v in c("iid", "hetero", "cr1")) {
  f <- if (fe == "one") y ~ x1 + x2 | firm else y ~ x1 + x2 | firm + year
  vv <- if (v == "cr1") ~g else v
  m <- if (wt == "none") feols(f, d, vcov = vv) else feols(f, d, vcov = vv, weights = ~w)
  fx(paste("fast", fe, v, wt, sep = "_"), m)
}
d <- read.csv("panel_ssc_data.csv")
pfe <- c(fe = "y ~ x1 + x2 | id", twoway = "y ~ x1 + x2 | id + t",
         pooled = "y ~ x1 + x2")
pv <- list(unadjusted = "iid", robust = "hetero", cluster_st = ~st)
for (m0 in names(pfe)) for (v in names(pv)) for (wt in c("", "w_")) {
  f <- as.formula(pfe[[m0]])
  m <- if (wt == "") feols(f, d, vcov = pv[[v]]) else feols(f, d, vcov = pv[[v]], weights = ~w)
  fx(paste0("panel_", wt, m0, "_", v), m)
}
for (v in names(pv)) {
  m <- feols(d(y) ~ 0 + d(x1) + d(x2), d, panel.id = ~id + t, vcov = pv[[v]])
  fx(paste0("panel_fd_", v), m)
}
d <- read.csv("iv_hdfe_panel.csv")
for (id in c("over", "just")) {
  f <- if (id == "over") shannon ~ temp + wind | county + ym | policy ~ z + z2 else
    shannon ~ temp + wind | county + ym | policy ~ z
  for (v in c("iid", "hetero", "cr1")) {
    fx(paste("feols_iv", id, v, sep = "_"),
       feols(f, d, vcov = if (v == "cr1") ~county else v))
  }
}
# multiway clustering after OLS and 2SLS on the vce menu data
d <- read.csv("vce_menu_data.csv")
fx("menu_ols_twoway_none", feols(y ~ d + x1 + x2 + x3, d, vcov = ~ g + yr))
fx("menu_ols_twoway_w", feols(y ~ d + x1 + x2 + x3, d, vcov = ~ g + yr, weights = ~w))
fx("menu_iv_over_twoway", feols(y ~ x1 + x2 + x3 | d ~ z1 + z2, d, vcov = ~ g + yr))
fx("menu_iv_just_twoway", feols(y ~ x1 + x2 + x3 | d ~ z1, d, vcov = ~ g + yr))
# lm + sandwich through lmtest: t(N - K) whatever the covariance
d <- read.csv("vce_menu_data.csv")
for (wt in c("none", "w")) {
  m <- if (wt == "none") lm(y ~ d + x1 + x2 + x3, d) else lm(y ~ d + x1 + x2 + x3, d, weights = w)
  Vs <- c(list(classical = vcov(m)),
          sapply(c("HC0", "HC1", "HC2", "HC3", "HC4"), function(ty) vcovHC(m, type = ty), simplify = FALSE),
          list(cr1 = vcovCL(m, cluster = ~g, type = "HC1"),
               hac = NeweyWest(m, lag = 4, prewhite = FALSE, adjust = FALSE)))
  for (nm in names(Vs)) {
    ct <- coeftest(m, vcov. = Vs[[nm]])
    b <- ct[, 1]; names(b) <- rownames(ct)
    iv_wald(paste("lm", tolower(nm), wt, sep = "_"), b, ct[, 2], ct[, 4],
            coefci(m, vcov. = Vs[[nm]], level = 0.95),
            coefci(m, vcov. = Vs[[nm]], level = 0.90), df.residual(m))
  }
}
iv_write("intervals_linear_R.csv")
