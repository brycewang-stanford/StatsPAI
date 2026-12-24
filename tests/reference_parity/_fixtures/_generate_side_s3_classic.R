# R side of the classical regression tools (prais, Hausman, influence
# statistics, goodness of fit, constrained and rolling least squares,
# fractional polynomials, jackknife IV, threshold, robust regression and
# basis columns). Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_side_s3_classic.R
source("tests/reference_parity/_fixtures/_side_s3_ml.R")
suppressPackageStartupMessages({
  library(prais); library(plm); library(sandwich); library(ResourceSelection)
  library(generalhoslem); library(systemfit); library(zoo); library(mfp)
  library(SteinIV); library(ivreg); library(chngpt); library(MASS)
  library(robustbase); library(lspline); library(Hmisc); library(splines)
})
rd <- function(f) read.csv(file.path(fx, f))
tab <- function(b, V) list(b = unname(b), se = unname(sqrt(diag(V))))
fit_of <- function(m) tab(coef(m), vcov(m))
out <- list(versions = ver("prais", "plm", "sandwich", "ResourceSelection", "generalhoslem",
  "systemfit", "zoo", "mfp", "SteinIV", "ivreg", "chngpt", "MASS", "robustbase", "lspline", "Hmisc"))

## prais --------------------------------------------------------------------
ts <- rd("textbook_ts.csv")
pw <- function(...) {
  s <- summary(m <- prais_winsten(y ~ x1 + x2 + d, ts, index = "t", max_iter = 300, ...))
  list(b = unname(s$coefficients[, 1]), se = unname(s$coefficients[, 2]), rho = tail(m$rho, 1)[[1]],
    rmse = s$sigma, r2 = s$r.squared, F = s$fstatistic[[1]], dw = unname(s$dw),
    p = unname(s$coefficients[, 4]), hc1 = unname(sqrt(diag(vcovHC(m, type = "HC1")))))
}
out$prais <- list(iterated = pw(tol = 1e-13), twostep = pw(twostep = TRUE))

## Hausman ------------------------------------------------------------------
h <- rd("hausman_data.csv")
out$hausman <- lapply(list(a = ya ~ x1a + x2, b = yb ~ x1b + x2), function(f) {
  fe <- plm(f, h, index = c("id", "year"), model = "within")
  re <- plm(f, h, index = c("id", "year"), model = "random")
  t <- phtest(fe, re)
  list(chi2 = t$statistic[[1]], df = t$parameter[[1]], p = t$p.value[[1]],
    fe = unname(coef(fe)), re = unname(coef(re)[-1]))
})

## influence ----------------------------------------------------------------
d <- rd("pc_regression_ldv.csv")
m <- lm(y ~ x1 + x2 + z, d); pr <- predict(m, se.fit = TRUE)
out$influence <- list(leverage = hatvalues(m), rstandard = rstandard(m), rstudent = rstudent(m),
  cooksd = cooks.distance(m), dfits = dffits(m), covratio = covratio(m), stdp = pr$se.fit,
  stdf = sqrt(pr$se.fit^2 + pr$residual.scale^2), dfbetas = dfbetas(m))
out$influence <- lapply(out$influence, function(v) unname(v))
## logistic regression by covariate pattern -----------------------------------
d$w1 <- round(d$x1); d$w2 <- as.integer(d$x2 > 1)
pat <- aggregate(cbind(m = 1, s = yb) ~ w1 + w2, d, sum)
g <- glm(cbind(s, m - s) ~ w1 + w2, binomial, pat, control = glm.control(epsilon = 1e-15, maxit = 100))
rp <- residuals(g, "pearson"); rdv <- residuals(g, "deviance"); hv <- hatvalues(g)
out$logit <- list(w1 = pat$w1, w2 = pat$w2, m = pat$m, s = pat$s, p = unname(fitted(g)),
  residual = unname(rp), hat = unname(hv), rstandard = unname(rstandard(g, type = "pearson")),
  deviance = unname(rdv), cook = unname(cooks.distance(g)), k = length(coef(g)),
  pearson = sum(rp^2), df = df.residual(g))
g <- glm(yb ~ x1 + x2, binomial, d, control = glm.control(epsilon = 1e-15, maxit = 100))
hl <- function(k) { a <- hoslem.test(d$yb, fitted(g), k); b <- logitgof(d$yb, fitted(g), k)
  list(chi2 = a$statistic[[1]], df = a$parameter[[1]], p = a$p.value[[1]], chi2_gh = b$statistic[[1]],
    p_gh = b$p.value[[1]], obs1 = unname(a$observed[, 2]), exp1 = unname(a$expected[, 2])) }
out$hosmer <- list(g10 = hl(10), g5 = hl(5))

## constrained least squares -------------------------------------------------
cs <- rd("textbook_cs.csv")
sf <- systemfit(y ~ x1 + x2 + d, "OLS", data = cs, restrict.matrix = c("eq1_x1 + eq1_x2 = 1", "eq1_d = 0.5"))
out$cnsreg <- c(fit_of(sf), rmse = summary(sf)$eq[[1]]$sigma)

## rolling regressions ---------------------------------------------------------
dm <- rd("dynamic_modelling.csv")
roll <- function(w, vc, by = 1) unname(as.matrix(rollapply(dm[, c("stk", "mkt", "x")], w, by = by,
  by.column = FALSE, FUN = function(z) { m <- lm(stk ~ mkt + x, as.data.frame(z))
    c(coef(m), sqrt(diag(vc(m))), summary(m)$r.squared, summary(m)$sigma) })))
out$rolling <- list(ols = roll(36, vcov), hc1 = roll(36, function(m) vcovHC(m, "HC1"), 5),
  hc3 = roll(40, function(m) vcovHC(m, "HC3"), 7))

## fractional polynomials ------------------------------------------------------
fp <- rd("pc_regression_fp.csv")
fpol <- function(df) { m <- mfp(yy ~ fp(z, df = df, scale = FALSE, alpha = 1, select = 1) + x1, data = fp)
  list(powers = as.numeric(unlist(m$powers[grep("^z", rownames(m$powers)), ])), b = unname(coef(m)),
    names = names(coef(m)), se = unname(sqrt(diag(vcov(m$fit)))), dev = -2 * as.numeric(logLik(m$fit))) }
out$fracpoly <- list(m1 = fpol(2), m2 = fpol(4),
  linear = -2 * as.numeric(logLik(lm(yy ~ z + x1, fp))), omitted = -2 * as.numeric(logLik(lm(yy ~ x1, fp))))

## jackknife instrumental variables ----------------------------------------------
iv <- rd("rd_iv_ivw.csv"); X <- with(iv, cbind(1, x1, x2, d)); Z <- with(iv, cbind(1, x1, x2, z1, z2, z3))
fs <- lm(d ~ x1 + x2 + z1 + z2 + z3, iv); hi <- hatvalues(fs)
iv$j1 <- (fitted(fs) - hi * iv$d) / (1 - hi)
iv$j2 <- (fitted(fs) - hi * iv$d) / (1 - 1 / nrow(iv))
jv <- function(v) { m <- ivreg(reformulate(c("d", "x1", "x2"), "y"), instruments = reformulate(c(v, "x1", "x2")), data = iv)
  c(fit_of(m), list(hc0 = unname(sqrt(diag(sandwich::sandwich(m)))))) }
out$jive <- list(steiniv = as.numeric(jive.est(iv$y, X, Z)$est), jive1 = jv("j1"), jive2 = jv("j2"))

## threshold and kink -------------------------------------------------------------
ts$yt <- with(ts, 1 + 0.5 * x1 + (x2 > 0.3) * (1 + x1) + 0.5 * z1)
ts$yk <- with(ts, 1 + 0.5 * x1 - pmin(x2 - 0.3, 0) + 2 * pmax(x2 - 0.3, 0) + 0.3 * z1)
st <- chngptm(yt ~ x1, ~ x2, "gaussian", ts, type = "step", est.method = "grid", var.type = "none",
  lb.quantile = 0.1, ub.quantile = 0.9)
sm <- lm(yt ~ x1 + I(x2 > st$chngpt), ts)
kk <- chngptm(yk ~ x1, ~ x2, "gaussian", ts, type = "segmented", est.method = "fastgrid2", var.type = "none")
# chngptm keeps the kink at a grid value; the least squares kink lies between
# two data points, found by minimising the profiled residual sum of squares
lx <- function(e) lm(yk ~ x1 + I(pmin(x2 - e, 0)) + I(pmax(x2 - e, 0)), ts)
e0 <- optimize(function(e) deviance(lx(e)), kk$chngpt + c(-.1, .1), tol = 1e-12)$minimum
for (i in 1:30) { b <- coef(lx(e0)); gr <- -(b[3] * (ts$x2 <= e0) + b[4] * (ts$x2 > e0))
  gn <- lm(residuals(lx(e0)) ~ ts$x1 + pmin(ts$x2 - e0, 0) + pmax(ts$x2 - e0, 0) + gr); e0 <- e0 + coef(gn)[[5]] }
out$threshold <- list(step = list(threshold = st$chngpt, chngpt_b = unname(coef(st)), below = max(ts$x2[ts$x2 <= st$chngpt]),
    b = unname(coef(sm)), se = unname(sqrt(diag(vcov(sm)))), hc1 = unname(sqrt(diag(vcovHC(sm, "HC1")))), rss = deviance(sm)),
  kink = list(chngpt = kk$chngpt, chngpt_b = unname(coef(kk)), b = c(unname(coef(lx(e0))), e0), se = unname(sqrt(diag(vcov(gn)))), rss = deviance(lx(e0))))

## robust regression --------------------------------------------------------------
# rlm centres the residual scale at zero. mad() centres it at the median,
# which is the scale of Stata's rreg; iterate mad() with robustbase's M-step.
rb <- function(center) {
  X <- model.matrix(~ x1 + x2, d); b <- coef(rlm(y ~ x1 + x2, d)); cc <- 4.685
  for (i in 1:500) {
    r <- drop(d$y - X %*% b); s <- if (center) mad(r) else median(abs(r)) / 0.6745
    if (center) s <- s / 1.4826 / 0.6745
    bn <- robustbase::lmrob..M..fit(X, d$y, b, s, control = lmrob.control(psi = "bisquare", tuning.psi = cc, max.it = 500, rel.tol = 1e-13), method = "M")$coefficients
    if (max(abs(bn - b)) < 1e-13) break
    b <- bn
  }
  r <- drop(d$y - X %*% b); u <- r / s; w <- psi.bisquare(u, cc); dp <- psi.bisquare(u, cc, deriv = 1)
  n <- length(r); p <- ncol(X); K <- 1 + p * var(dp) / (n * mean(dp)^2)
  K1 <- 1 + p * (1 - mean(dp)) / (n * mean(dp))
  se <- function(K) unname(sqrt(diag(solve(crossprod(X)))) * K * s * sqrt(sum((w * u)^2) / (n - p)) / mean(dp))
  list(b = unname(b), s = s, se = se(K), se_K1 = se(K1))
}
m <- rlm(y ~ x1 + x2, d, psi = psi.bisquare, maxit = 500, acc = 1e-13)
out$rreg <- list(median = rb(TRUE), zero = rb(FALSE), rlm = c(fit_of(m), s = m$s))

## basis columns --------------------------------------------------------------------
sb <- rd("smooth_basis_data.csv"); n <- nrow(sb)
qq <- function(M) { q <- qr(M); s <- sign(diag(qr.R(q))); list(Q = unname(sweep(qr.Q(q), 2, s, "*")[, -1] * sqrt(nrow(M)))) }
out$basis <- list(orthog = qq(cbind(1, sb$x, sb$z, sb$y))$Q, orthpoly = unname(unclass(poly(sb$x, 4))[, 1:4]) * sqrt(n),
  linear = unname(unclass(lspline(sb$x, c(3, 6)))[, 1:3]), marginal = unname(unclass(lspline(sb$x, c(3, 6), marginal = TRUE))[, 1:3]),
  cubic = unname(unclass(rcspline.eval(sb$x, knots = c(1, 3, 6, 9), inclx = TRUE, norm = 2))[, 1:3]),
  range = range(sb$x))
rg <- range(sb$x); e <- 0.01 * diff(rg)  # makespline's bsepsilon is a share of the range
out$basis$bs <- unname(unclass(bs(sb$x, knots = c(3, 6), degree = 3, intercept = TRUE,
  Boundary.knots = c(rg[1] - e, rg[2] + e)))[, 1:6])
save_ref(out, "side_s3_classic_R.json")
