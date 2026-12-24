# R reference numbers for panel and mixed-model functions whose other
# reference is Stata: lme4, survival, plm, pdynmc, censReg, PanelSelect, xtsum.
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_side_s4_panel.R
# Reads committed csv files only; writes side_s4_panel_R.csv (17 digits).
suppressMessages({
  library(lme4); library(survival); library(numDeriv); library(plm); library(pdynmc)
  library(censReg); library(PanelSelect); library(xtsum); library(sandwich)
})
fx <- "tests/reference_parity/_fixtures/"
keys <- character(0); vals <- character(0)
put <- function(k, v) {
  v <- as.numeric(unlist(v))
  if (length(v) > 1) k <- paste0(k, "[", seq_along(v) - 1, "]")
  keys <<- c(keys, k); vals <<- c(vals, sprintf("%.17g", v))
}

## random-intercept binary models -------------------------------------------
# lme4's deviance function (nAGQ nodes, tight PIRLS), polished by Newton steps
# with Richardson derivatives; standard errors from the observed information.
glmm <- function(key, form, data, link, q = 25) {
  ctl <- glmerControl(optimizer = "bobyqa", tolPwrss = 1e-13,
                      optCtrl = list(rhobeg = 0.02, rhoend = 1e-9, maxfun = 1e5))
  m <- glmer(form, data, family = binomial(link), nAGQ = q, control = ctl)
  g <- glFormula(form, data, family = binomial(link), control = ctl)
  f <- do.call(mkGlmerDevfun, c(g, list(control = ctl)))
  optimizeGlmer(f)
  f <- updateGlmerDevfun(f, g$reTrms, nAGQ = q)
  p <- c(getME(m, "theta"), fixef(m))
  for (i in 1:4) p <- p - solve(numDeriv::hessian(f, p), numDeriv::grad(f, p))
  put(paste0(key, ".b"), p)                              # sigma_u first
  put(paste0(key, ".se"), sqrt(diag(solve(numDeriv::hessian(f, p) / 2))))
  put(paste0(key, ".ll"), logLik(m))
}
gm <- read.csv(paste0(fx, "glmm_multilevel_data.csv"))
glmm("cloglog", ybin ~ x + grp + (1 | cl), gm, "cloglog")
ps <- read.csv(paste0(fx, "panel_stata_data.csv"))
glmm("logit", ybin ~ x1 + x2 + (1 | id), ps, "logit")
glmm("probit", ybin ~ x1 + x2 + (1 | id), ps, "probit")
m <- clogit(ybin ~ x1 + x2 + strata(id), ps, method = "exact",
            control = coxph.control(eps = 1e-14, toler.chol = 1e-15, iter.max = 100))
put("clogit.b", coef(m)); put("clogit.se", sqrt(diag(vcov(m)))); put("clogit.ll", logLik(m))

## panel_fgls: two-step weights by panel ---------------------------------------
e2 <- ave(resid(lm(y ~ x1 + x2, ps))^2, ps$id)
X <- model.matrix(~ x1 + x2, ps); V <- solve(crossprod(X, X / e2))
put("fgls.b", V %*% crossprod(X, ps$y / e2)); put("fgls.se", sqrt(diag(V)))

## plm: Hausman-Taylor, serial correlation, over-identification ----------------
P <- read.csv(paste0(fx, "panel_xt_tools.csv")); B <- P[P$bal == 1, ]
pB <- pdata.frame(B, index = c("id", "t"))
m <- plm(y ~ x1 + w + x2 + ti + zi | x1 + w + ti | x2 + zi, data = pB,
         random.method = "ht", model = "random", inst.method = "baltagi")
s <- coef(summary(m)); put("ht.b", s[, 1]); put("ht.se", s[, 2])
# the Amemiya-MaCurdy set by hand: deviations of x1, w and x2, the exogenous
# x1 and w of every period, and ti
theta <- ercomp(m)$theta
mean_id <- function(v) ave(v, B$id)
gls <- function(v) v - theta * mean_id(v)
Xs <- sapply(cbind(one = 1, B[, c("x1", "w", "x2", "ti", "zi")]), gls)
wide <- do.call(cbind, lapply(sort(unique(B$t)), function(s)
  sapply(B[, c("x1", "w")], function(v) ave(ifelse(B$t == s, v, 0), B$id, FUN = sum))))
Z <- cbind(1, sapply(B[, c("x1", "w", "x2")], function(v) v - mean_id(v)), wide, B$ti)
Xh <- fitted(lm.fit(Z, Xs)); A <- solve(crossprod(Xh)); b <- A %*% crossprod(Xh, gls(B$y))
put("am.b", b); put("am.rss", sum((gls(B$y) - Xs %*% b)^2)); put("am.diagA", diag(A))
put("am.s2e", ercomp(m)$sigma2["idios"])

d <- P[order(P$id, P$t), ]
lag1 <- function(v) {
  ok <- c(FALSE, diff(d$id) == 0 & diff(d$t) == 1)
  ifelse(ok, c(NA, v[-length(v)]), NA)
}
D <- function(v) v - lag1(v)
dd <- data.frame(id = d$id, y = D(d$y), x1 = D(d$x1), w = D(d$w))
m <- lm(y ~ 0 + x1 + w, dd, na.action = na.exclude); e <- resid(m)
aux <- na.omit(data.frame(id = dd$id, e = e, L = lag1(e)))
a <- lm(e ~ 0 + L, aux); V <- vcovCL(a, cluster = aux$id)
F <- (coef(a) + 0.5)^2 / V; G <- length(unique(aux$id))
put("serial", c(coef(a), F, G - 1, pf(F, 1, G - 1, lower.tail = FALSE)))

t <- phtest(y ~ x1 + w + x2, data = pB, method = "aux",
            vcov = function(x) vcovHC(x, method = "arellano", type = "HC0"))
put("overid", c(t$statistic, t$parameter))

## xtsum -------------------------------------------------------------------------
for (v in c("y", "x1", "ti")) {
  t <- as.data.frame(xtsum(P, variables = v, id = "id", t = "t", return.data.frame = TRUE, dec = 12))
  put(paste0("xtsum.", v, ".mean"), as.numeric(t$Mean[2]))
  put(paste0("xtsum.", v, ".sd"), as.numeric(t$SD[2:4]))
  put(paste0("xtsum.", v, ".min"), as.numeric(t$Min[2:4]))
  put(paste0("xtsum.", v, ".max"), as.numeric(t$Max[2:4]))
  put(paste0("xtsum.", v, ".n"), as.numeric(sub(".*= *", "", t$Observations[2:4])))
}

## xtdpdsys ------------------------------------------------------------------------
ab <- read.csv(paste0(fx, "dynpanel_abdata.csv")); pab <- pdata.frame(ab, index = c("id", "year"))
for (s in c("onestep", "twosteps")) {
  m <- pgmm(n ~ lag(n, 1) | lag(n, 2:99), data = pab, effect = "individual",
            model = s, transformation = "ld")
  t <- summary(m, robust = TRUE)
  put(paste0("sys.", s, ".ar1"), t$coefficients[, 1:2])
  m <- pgmm(n ~ lag(n, 1) + w | lag(n, 2:99) + lag(w, 2:99), data = pab,
            effect = "individual", model = s, transformation = "ld")
  t <- summary(m, robust = TRUE)
  put(paste0("sys.", s, ".endog"), t$coefficients[, 1:2])
}
for (s in c("onestep", "twostep")) {
  m <- suppressWarnings(summary(pdynmc(
    dat = ab[order(ab$id, ab$year), c("id", "year", "n", "w", "k")],
    varname.i = "id", varname.t = "year", use.mc.diff = TRUE, use.mc.lev = TRUE,
    use.mc.nonlin = FALSE, include.y = TRUE, varname.y = "n", lagTerms.y = 1,
    include.dum = FALSE, w.mat = "identity", std.err = "corrected",
    estimation = s, opt.meth = "none")))
  put(paste0("pdynmc.", s), m$coefficients[, 1:2])
}

## xttobit, xtheckman ----------------------------------------------------------------
tb <- pdata.frame(read.csv(paste0(fx, "side_s4_xttobit.csv")), index = c("id", "t"))
for (k in c("both", "left")) {
  m <- censReg(y ~ x1 + x2, left = 0, right = if (k == "both") 4 else Inf, data = tb,
               nGHQ = 60, method = "NR", tol = 1e-14, reltol = 1e-15, gradtol = 1e-10)
  t <- coef(summary(m)); put(paste0("tobit.", k, ".b"), t[, 1])
  put(paste0("tobit.", k, ".se"), t[, 2]); put(paste0("tobit.", k, ".ll"), logLik(m))
}
lt <- read.csv(paste0(fx, "latent_models.csv")); lt$y[lt$s == 0] <- NA
m <- panel_select(y ~ x + w, s ~ x + z, lt, id = "id", family = "linear", vcov = "observed",
                  control = panel_control("agh", nodes = 15, reltol = 1e-15, maxit = 2000))
put("heckman.b", coef(m)); put("heckman.se", sqrt(diag(vcov(m)))); put("heckman.ll", logLik(m))

## xtregar -----------------------------------------------------------------------------
ar <- read.csv(paste0(fx, "side_s4_xtregar.csv")); bl <- ar[ar$bal == 1, ]
one <- c(TRUE, diff(bl$id) != 0)
qd <- function(v, r) (v - r * c(0, v[-length(v)]))[!one]
wi <- function(v, g) v - ave(v, g)
rho_dw <- function(y, x1, x2) {      # Bhargava, Franzini and Narendranathan
  e <- resid(lm(wi(y, bl$id) ~ 0 + wi(x1, bl$id) + wi(x2, bl$id)))
  1 - sum(((e - c(0, e[-length(e)]))[!one])^2) / sum(e^2) / 2
}
fe <- function(r) lm(qd(bl$y, r) ~ 0 + qd(bl$x1, r) + qd(bl$x2, r) + factor(bl$id[!one]))
r <- rho_dw(bl$y, bl$x1, bl$x2); m <- fe(r)
put("ar.fe", c(r, coef(m)[1:2], sqrt(diag(vcov(m)))[1:2], sigma(m)))
# random effects: GLS at the components xtregar reports, on the panels with gaps
st <- jsonlite::fromJSON("tests/fixtures/xtregar/stata_xtregar.json")$re
r <- st[["e(rho_ar)"]][1]; su <- st[["e(sigma_u)"]][1]; se <- st[["e(sigma_e)"]][1]
put("ar.re_components", c(r, su, se))
XX <- matrix(0, 3, 3); Xy <- numeric(3); yy <- 0
for (g in split(ar, ar$id)) {
  O <- su^2 + se^2 * r^abs(outer(g$t, g$t, "-")) / (1 - r^2)
  X <- cbind(1, g$x1, g$x2); W <- solve(O)
  XX <- XX + t(X) %*% W %*% X; Xy <- Xy + t(X) %*% W %*% g$y
  yy <- yy + sum(g$y * (W %*% g$y))
}
b <- solve(XX, Xy); put("ar.re", c(b, sqrt(diag(solve(XX)))))
put("ar.re_s2", (yy - sum(b * Xy)) / (nrow(ar) - 3))

writeLines(c("key,value", paste(keys, vals, sep = ",")), paste0(fx, "side_s4_panel_R.csv"))
