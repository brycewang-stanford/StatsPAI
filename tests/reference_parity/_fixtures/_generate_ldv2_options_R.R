# R reference for tests/reference_parity/test_ldv2_options_parity.py
#
# Run from this directory: Rscript _generate_ldv2_options_R.R
# Reads ldv2_options_data.csv, writes ldv2_options_R.csv (key, term, b, se).
# Suffixes: _oim model-based, _hc0 sandwich::sandwich, _hc1 the same with
# adjust = TRUE (n / (n - k)), _cr1 sandwich::vcovCL(type = "HC0") with its
# default G / (G - 1) factor.
suppressPackageStartupMessages({
  library(ordinal); library(mlogit); library(survival); library(pscl)
  library(systemfit); library(sandwich); library(ivmodel)
})
d <- read.csv("ldv2_options_data.csv")
rows <- list()
put <- function(key, b, V) {
  se <- sqrt(diag(as.matrix(V)))
  rows[[length(rows) + 1]] <<- data.frame(
    key = key, term = names(b), b = as.numeric(b), se = as.numeric(se)
  )
}
sand <- function(key, fit, b = coef(fit), cluster = TRUE) {
  put(paste0(key, "_oim"), b, vcov(fit))
  put(paste0(key, "_hc0"), b, sandwich(fit))
  put(paste0(key, "_hc1"), b, sandwich(fit, adjust = TRUE))
  if (cluster) put(paste0(key, "_cr1"), b, vcovCL(fit, d$gc, type = "HC0"))
}

# ordered logit and probit
ctl <- clm.control(gradTol = 1e-12, maxIter = 200L)
for (link in c("logit", "probit"))
  sand(paste0("o", link),
       clm(factor(yo) ~ x1 + x2, data = d, link = link, control = ctl))

# multinomial logit, base category 1
wide <- dfidx(d[, c("ym", "x1", "x2")], choice = "ym", shape = "wide")
m <- mlogit(ym ~ 0 | x1 + x2, data = wide, tol = 1e-14, steptol = 1e-14)
put("mlogit_b1_oim", coef(m), vcov(m))

# conditional logit: exact likelihood, several positives per group
for (y in c("choice", "yk")) {
  f <- clogit(as.formula(paste(y, "~ x1 + x2 + strata(grp)")), data = d,
              method = "exact", control = coxph.control(eps = 1e-14, iter.max = 50,
                                                        toler.chol = 1e-15))
  put(paste0("clogit_", y, "_oim"), coef(f), vcov(f))
}

# zero-inflated and hurdle counts (EM / optim with a numerical Hessian)
zc <- zeroinfl.control(reltol = 1e-16, maxit = 50000)
hc <- hurdle.control(reltol = 1e-16, maxit = 50000)
sand("zip", zeroinfl(yz ~ x1 + x2 | z1, data = d, control = zc))
sand("hurdle_pois", hurdle(yz ~ x1 + x2, data = d, control = hc))
hn <- hurdle(yzn ~ x1 + x2 | z1, data = d, dist = "negbin", control = hc)
put("hurdle_nb2_oim", coef(hn), vcov(hn))

# seemingly unrelated regressions
eq <- list(s1 = s1 ~ x1 + z1, s2 = s2 ~ x2 + z1, s3 = s3 ~ x1 + z2 + z3)
sf <- function(method, ...)
  systemfit(eq, method, data = d, control = systemfit.control(tol = 1e-14, ...))
for (cv in c("noDfCor", "geomean")) {
  k <- if (cv == "noDfCor") "" else "dfk"
  f <- sf("SUR", methodResidCov = cv); put(paste0("sur_", k), coef(f), vcov(f))
  f <- sf("SUR", methodResidCov = cv, maxiter = 500)
  put(paste0("isur_", k), coef(f), vcov(f))
}
f <- sf("OLS"); put("ols", coef(f), vcov(f))

# Fuller's k-class estimator, model-based standard errors
iv <- with(d, ivmodel(Y = yiv, D = endo, Z = cbind(z1, z2, z3), X = x1))
for (a in c(1, 4)) {
  f <- Fuller(iv, b = a)
  rows[[length(rows) + 1]] <- data.frame(
    key = paste0("fuller", a, "small_oim"), term = "endo",
    b = as.numeric(f$point.est), se = as.numeric(f$std.err)
  )
}

out <- do.call(rbind, rows)
out$b <- sprintf("%.17g", out$b); out$se <- sprintf("%.17g", out$se)
write.csv(out, "ldv2_options_R.csv", row.names = FALSE, quote = FALSE)
for (p in c("ordinal", "mlogit", "survival", "pscl", "systemfit", "sandwich", "ivmodel"))
  message(p, " ", packageVersion(p))
