# R side of the limited dependent variable and extended regression models.
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_side_s3_ldv.R
source("tests/reference_parity/_fixtures/_side_s3_ml.R")
suppressPackageStartupMessages({
  library(glmx); library(crch); library(sampleSelection); library(GJRM); library(flexsurv)
  library(survival); library(pbivnorm); library(mvtnorm)
})
rd <- function(f) read.csv(file.path(fx, f))
tab <- function(b, V) list(b = unname(b), se = unname(sqrt(diag(V))))
out <- list(versions = ver("glmx", "crch", "sampleSelection", "GJRM", "flexsurv", "survival", "pbivnorm", "mvtnorm"))
X <- function(f, d) model.matrix(f, d)
# search first when no package gives the start
climb <- function(ll, start, ...) {
  for (i in 1:4) start <- optim(start, function(p) { v <- suppressWarnings(tryCatch(sum(ll(p)), error = function(e) NaN)); if (is.finite(v)) v else -1e10 },
    method = "BFGS", control = list(fnscale = -1, maxit = 2000, reltol = 1e-15))$par
  ml_ref(ll, start, ...)
}

## heteroskedastic probit and regression -------------------------------------
l <- rd("pc_regression_ldv.csv")
m <- hetglm(yb ~ x1 + x2 | z, l, family = binomial("probit"))
Xl <- X(~ x1 + x2, l)
out$hetprobit <- list(pkg = c(tab(coef(m), vcov(m)), ll = as.numeric(logLik(m))),
  ml = ml_ref(function(p) pnorm((2 * l$yb - 1) * drop(Xl %*% p[1:3]) / exp(p[4] * l$z), log.p = TRUE), coef(m), l$g))
m <- crch(y ~ x1 + x2 | z, l)
out$hetregress <- list(pkg = c(tab(coef(m), vcov(m)), ll = as.numeric(logLik(m))),
  ml = ml_ref(function(p) dnorm(l$y, drop(Xl %*% p[1:3]), exp(p[4] + p[5] * l$z), log = TRUE), coef(m), l$g))
# Harvey's two steps: log squared residuals on z, then weighted least squares.
# 1.2704 is the constant as Harvey prints it (exactly 1.270363)
Zl <- X(~ z, l); g <- coef(lm(log(residuals(lm(y ~ x1 + x2, l))^2) ~ z, l)); g[1] <- g[1] + 1.2704
w <- exp(-drop(Zl %*% g)); m <- lm(y ~ x1 + x2, l, weights = w)
out$hetregress$twostep <- list(b = unname(coef(m)), se = unname(sqrt(diag(vcov(m)))), g = unname(g),
  gse = unname(sqrt(diag(solve(crossprod(Zl)) * trigamma(.5)))))

## endogenous treatment --------------------------------------------------------
e <- rd("etregress_data.csv")
m <- treatReg(union ~ father_union + region, wage ~ experience + education + union, data = e, method = "ML", tol = 1e-14, reltol = 1e-15)
Zs <- X(~ father_union + region, e); Xe <- X(~ experience + education + union, e)
treat <- function(y, t, eta, mu, s, r) { u <- (y - mu) / s; q <- 2 * t - 1
  dnorm(u, log = TRUE) - log(s) + pnorm(q * (eta + r * u) / sqrt(1 - r^2), log.p = TRUE) }
cf <- coef(m); cf[8] <- log(cf[8]); cf[9] <- atanh(cf[9])
out$etregress <- list(pkg = c(tab(coef(m), vcov(m)), names = list(names(coef(m))), ll = as.numeric(logLik(m))),
  ml = ml_ref(function(p) treat(e$wage, e$union, drop(Zs %*% p[1:3]), drop(Xe %*% p[4:7]), exp(p[8]), tanh(p[9])), cf, e$clust))
# Maddala's two steps with the Heckman-type covariance; treatReg has none
pr <- glm(union ~ father_union + region, binomial("probit"), e, control = glm.control(epsilon = 1e-15, maxit = 100))
eta <- predict(pr); hz <- ifelse(e$union == 1, dnorm(eta) / pnorm(eta), -dnorm(eta) / pnorm(-eta)); dl <- hz * (hz + eta)
Vg <- ml_ref(function(p) pnorm((2 * e$union - 1) * drop(Zs %*% p), log.p = TRUE), coef(pr), extra = FALSE)$V
XH <- cbind(Xe, hz); m <- lm(e$wage ~ XH - 1); la <- coef(m)[[5]]
s2 <- mean(residuals(m)^2) + la^2 * mean(dl); rho2 <- la^2 / s2; B <- solve(crossprod(XH)); Fz <- crossprod(XH, dl * Zs)
out$etregress$twostep <- c(tab(coef(m), s2 * B %*% (crossprod(XH, (1 - rho2 * dl) * XH) + rho2 * Fz %*% Vg %*% t(Fz)) %*% B),
  rho = la / sqrt(s2), sigma = sqrt(s2))

## instrumental variables probit and tobit -----------------------------------------
v <- rd("ivprobit_ivtobit_data.csv")
X1 <- X(~ w1 + x1 + x2, v); X2 <- X(~ x1 + x2 + z1 + z2, v)
m <- gjrm(list(d ~ w1 + x1 + x2, w1 ~ x1 + x2 + z1 + z2), v, margins = c("probit", "N"), model = "B", tolsp = 1e-14)
# (d, w1): the normal regression for w1 times the probit of d given w1
ivp <- function(p) { s <- exp(p[10]); r <- tanh(p[11]); u <- (v$w1 - drop(X2 %*% p[5:9])) / s
  dnorm(u, log = TRUE) - log(s) + pnorm((2 * v$d - 1) * (drop(X1 %*% p[1:4]) + r * u) / sqrt(1 - r^2), log.p = TRUE) }
cf <- coef(m)[1:9]
out$ivprobit <- list(pkg = list(b = unname(cf), se = unname(sqrt(diag(m$Vb))[1:9]), ll = as.numeric(logLik(m))),
  ml = ml_ref(ivp, c(cf, log(summary(m)$sigma2), atanh(summary(m)$theta)), v$clust))
# Newey's (1987) minimum chi-squared second step, from glm / survreg pieces
newey <- function(fit2) {
  f <- lm(w1 ~ x1 + x2 + z1 + z2, v); Z <- X2; v$vh <- residuals(f); v$wh <- fitted(f)
  a <- fit2(~ x1 + x2 + z1 + z2 + vh); al <- a$b[1:5]; lam <- a$b[6]
  beta <- fit2(~ wh + x1 + x2 + vh)$b[2]
  Om <- a$V[1:5, 1:5] + (lam - beta)^2 * vcov(f)
  D <- cbind(coef(f), rbind(diag(3), 0, 0)[, c(2, 3, 1)]); Oi <- solve(Om); V <- solve(t(D) %*% Oi %*% D)
  tab(drop(V %*% t(D) %*% Oi %*% al), V)
  }
out$ivprobit$newey <- newey(function(g) { v$vh <- residuals(lm(w1 ~ x1 + x2 + z1 + z2, v)); v$wh <- v$w1 - v$vh
  m <- glm(update(g, d ~ .), binomial("probit"), v, control = glm.control(epsilon = 1e-15, maxit = 100))
  k <- length(coef(m)); XX <- model.matrix(m); r <- ml_ref(function(p) pnorm((2 * v$d - 1) * drop(XX %*% p), log.p = TRUE), coef(m), extra = FALSE, hd = .05)
  list(b = r$b, V = r$V) })
ivt <- function(p) { s2 <- exp(p[10]); s1 <- exp(p[11]); r <- tanh(p[12]); u <- (v$w1 - drop(X2 %*% p[5:9])) / s2
  mu <- drop(X1 %*% p[1:4]) + r * s1 * u; s <- s1 * sqrt(1 - r^2)
  dnorm(u, log = TRUE) - log(s2) + dcnorm(v$yc, mu, s, left = 0, log = TRUE) }
out$ivtobit <- list(ml = climb(ivt, c(coef(lm(yc ~ w1 + x1 + x2, v)), coef(lm(w1 ~ x1 + x2 + z1 + z2, v)), 0, 0, 0), v$clust))

out$ivtobit$newey <- newey(function(g) { v$vh <- residuals(lm(w1 ~ x1 + x2 + z1 + z2, v)); v$wh <- v$w1 - v$vh
  XX <- X(g, v); m <- survreg(Surv(v$yc, v$yc > 0, type = "left") ~ XX - 1, dist = "gaussian")
  k <- ncol(XX); r <- ml_ref(function(p) dcnorm(v$yc, drop(XX %*% p[1:k]), exp(p[k + 1]), left = 0, log = TRUE), c(coef(m), log(m$scale)), extra = FALSE)
  list(b = r$b, V = r$V) })

## extended regression models ---------------------------------------------------------
r <- rd("erm.csv"); M <- X(~ x1 + x2, r); W <- X(~ x1 + z1, r); TT <- X(~ x1 + z2, r); S <- X(~ x2 + z3, r)
# continuous endogenous covariate w: its density, and the mean and scale of the main error given it
gw <- function(p) { u <- (r$w - drop(W %*% p[1:3])) / sqrt(p[4]); list(u = u, l = dnorm(u, log = TRUE) - log(p[4]) / 2) }
bw <- c(coef(lm(w ~ x1 + z1, r)), 1.5)
M2 <- cbind(M, r$w)
erm <- list()
erm$reg_endog <- climb(function(p) { w <- gw(p[5:8]); s <- sqrt(p[9]); c <- p[10]
  w$l + dnorm(r$ya, drop(M2 %*% p[1:4]) + c * s * w$u, s * sqrt(1 - c^2), log = TRUE) }, c(coef(lm(ya ~ x1 + x2 + w, r)), bw, 2, .1), r$g)
q <- 2 * r$t - 1; bt <- coef(glm(t ~ x1 + z2, binomial("probit"), r))
MI <- cbind(M * (1 - r$t), M * r$t)
erm$reg_entreat <- climb(function(p) treat(r$yb, r$t, drop(TT %*% p[7:9]), drop(MI %*% p[1:6]), sqrt(p[10]), p[11]),
  c(coef(lm(yb ~ x1 + x2, r)), coef(lm(yb ~ x1 + x2, r)), bt, 2, .1), r$g)
erm$reg_entreat_po <- climb(function(p) treat(r$yb, r$t, drop(TT %*% p[7:9]), drop(MI %*% p[1:6]),
  sqrt(ifelse(r$t == 1, p[11], p[10])), ifelse(r$t == 1, p[13], p[12])), c(coef(lm(yb ~ x1 + x2, r)), coef(lm(yb ~ x1 + x2, r)), bt, 2, 2, .1, .1), r$g)
o <- r$s == 1
sel <- function(p) { eta <- drop(S %*% p[4:6]); out <- pnorm(-eta, log.p = TRUE)
  out[o] <- treat(r$ysel[o], 1, eta[o], drop(M[o, ] %*% p[1:3]), sqrt(p[7]), p[8]); out }
m <- selection(s ~ x2 + z3, ysel ~ x1 + x2, r, tol = 1e-14, reltol = 1e-15); cf <- coef(m)
erm$reg_select <- ml_ref(sel, c(cf[4:6], cf[1:3], cf[7]^2, cf[8]), r$g); erm$reg_select$pkg <- list(b = unname(cf), ll = as.numeric(logLik(m)))
biv <- function(a, b, c) log(pbivnorm(a, b, rep_len(c, length(a))))
erm$pro_endog <- climb(function(p) { w <- gw(p[5:8]); c <- p[9]
  w$l + pnorm((2 * r$p1 - 1) * (drop(M2 %*% p[1:4]) + c * w$u) / sqrt(1 - c^2), log.p = TRUE) }, c(coef(glm(p1 ~ x1 + x2 + w, binomial("probit"), r)), bw, .1), r$g)
k <- 2 * r$p2 - 1
m <- gjrm(list(p2 ~ x1 + x2 + t, t ~ x1 + z2), r, margins = c("probit", "probit"), model = "B", tolsp = 1e-14)
erm$pro_endog_probit <- ml_ref(function(p) biv(k * drop(cbind(M, r$t) %*% p[1:4]), q * drop(TT %*% p[5:7]), k * q * p[8]),
  c(coef(m)[1:7], summary(m)$theta), r$g); erm$pro_endog_probit$pkg <- list(b = unname(coef(m)[1:7]), ll = as.numeric(logLik(m)))
m <- gjrm(list(s ~ x2 + z3, p1s ~ x1 + x2), transform(r, p1s = ifelse(is.na(p1s), 0, p1s)), margins = c("probit", "probit"), model = "BSS", tolsp = 1e-14)
kk <- 2 * r$p1s - 1
erm$pro_select <- ml_ref(function(p) { eta <- drop(S %*% p[4:6]); out <- pnorm(-eta, log.p = TRUE)
  out[o] <- biv(kk[o] * drop(M[o, ] %*% p[1:3]), eta[o], kk[o] * p[7]); out }, c(coef(m)[4:6], coef(m)[1:3], summary(m)$theta), r$g)
erm$pro_select$pkg <- list(b = unname(coef(m)[1:6]), ll = as.numeric(logLik(m)))
cuts <- function(y, c1, c2) list(lo = c(-Inf, c1, c2)[y], hi = c(c1, c2, Inf)[y])
XO <- cbind(r$x1, r$x2, r$w); pol <- MASS::polr(factor(o1) ~ x1 + x2 + w, r, method = "probit")
erm$opr_endog <- climb(function(p) { w <- gw(p[4:7]); c <- p[10]; k <- cuts(r$o1, p[8], p[9]); mu <- drop(XO %*% p[1:3]) + c * w$u
  s <- sqrt(1 - c^2); w$l + log(pnorm((k$hi - mu) / s) - pnorm((k$lo - mu) / s)) }, c(coef(pol), bw, pol$zeta, .1), r$g)
XT <- cbind(r$x1, r$x2, r$t); pol <- MASS::polr(factor(o2) ~ x1 + x2 + t, r, method = "probit")
pbi <- function(a, b, c) { out <- pnorm(b) * (a > 0); f <- is.finite(a); out[f] <- pbivnorm(a[f], b[f], rep_len(c, length(a))[f]); out }
erm$opr_entreat <- climb(function(p) { k <- cuts(r$o2, p[7], p[8]); mu <- drop(XT %*% p[1:3]); b <- q * drop(TT %*% p[4:6])
  log(pbi(k$hi - mu, b, -q * p[9]) - pbi(k$lo - mu, b, -q * p[9])) }, c(coef(pol), bt, pol$zeta, .1), r$g)
lo <- ifelse(is.na(r$lo), -Inf, r$lo); hi <- ifelse(is.na(r$hi), Inf, r$hi); pt <- lo == hi
int <- function(mu, s) { out <- log(pnorm((hi - mu) / s) - pnorm((lo - mu) / s)); s <- rep_len(s, length(mu)); out[pt] <- dnorm(lo[pt], mu[pt], s[pt], log = TRUE); out }
mid <- ifelse(is.finite(lo) & is.finite(hi), (lo + hi) / 2, ifelse(is.finite(lo), lo, hi))
erm$int_endog <- climb(function(p) { w <- gw(p[5:8]); s <- sqrt(p[9]); c <- p[10]
  w$l + int(drop(M2 %*% p[1:4]) + c * s * w$u, s * sqrt(1 - c^2)) }, c(coef(lm(mid ~ x1 + x2 + r$w, r)), bw, 2.5, .1), r$g)
erm$int_entreat <- climb(function(p) { mu <- drop(MI %*% p[1:6]); s <- sqrt(p[10]); c <- p[11]; b <- q * drop(TT %*% p[7:9])
  out <- log(pbi((hi - mu) / s, b, -q * c) - pbi((lo - mu) / s, b, -q * c))
  out[pt] <- treat(lo[pt], r$t[pt], drop(TT %*% p[7:9])[pt], mu[pt], s, c); out },
  c(coef(lm(mid ~ x1 + x2, r)), coef(lm(mid ~ x1 + x2, r)), bt, 5, .1), r$g)
out$erm <- erm

## multivariate probit --------------------------------------------------------------------
mv <- rd("b7_mvp.csv"); A <- X(~ x, mv); B <- X(~ x + z, mv); q1 <- 2 * mv$y1 - 1; q2 <- 2 * mv$y2 - 1; q3 <- 2 * mv$y3 - 1
m <- gjrm(list(y1 ~ x, y2 ~ x + z), mv, margins = c("probit", "probit"), model = "B", tolsp = 1e-14)
b2 <- function(p) biv(q1 * drop(A %*% p[1:2]), q2 * drop(B %*% p[3:5]), q1 * q2 * tanh(p[6]))
two <- ml_ref(b2, c(coef(m)[1:5], atanh(summary(m)$theta)), mv$g)
two$pkg <- list(b = unname(coef(m)[1:5]), ll = as.numeric(logLik(m)))
# three equations: pmvnorm's TVPACK is a deterministic trivariate normal integral
C <- X(~ z, mv)
b3 <- function(p) { r <- tanh(p[8:10]); u <- cbind(q1 * drop(A %*% p[1:2]), q2 * drop(B %*% p[3:5]), q3 * drop(C %*% p[6:7]))
  key <- paste(mv$x, mv$z, mv$y1, mv$y2, mv$y3); f <- function(i) { Q <- c(q1[i], q2[i], q3[i])
    Rm <- diag(3); Rm[lower.tri(Rm)] <- r; Rm <- (Rm + t(Rm) - diag(3)) * outer(Q, Q)
    log(pmvnorm(upper = u[i, ], corr = Rm, algorithm = TVPACK(abseps = 1e-14))[1]) }
  vapply(seq_len(nrow(u)), f, 0) }
g3 <- coef(glm(y3 ~ z, binomial("probit"), mv))
s3 <- c(two$b[1:5], g3, two$b[6], .1, .1)
s3 <- optim(s3, function(p) sum(b3(p)), method = "BFGS", control = list(fnscale = -1, maxit = 60, reltol = 1e-10))$par
out$mvprobit <- list(two = two, three = ml_ref(b3, s3, mv$g))

## generalised gamma --------------------------------------------------------------------------
co <- rd("costs.csv"); XG <- X(~ x1 + x2, co)
gg <- function(f, anc, k) { m <- flexsurvreg(f, anc = anc, data = co, dist = "gengamma", control = list(reltol = 1e-15, maxit = 5000))
  cf <- coef(m); ord <- if (k) c(1, 4, 5, 2, 6, 3) else c(1, 4, 5, 2, 3)
  r <- ml_ref(function(p) dgengamma(co$spend, drop(XG %*% p[1:3]), exp(p[4] + if (k) p[5] * co$x1 else 0), p[5 + k], log = TRUE), cf[ord], co$grp)
  r$pkg <- list(names = names(cf), b = unname(cf), ll = m$loglik); r }
out$gengam <- list(plain = gg(Surv(spend) ~ x1 + x2, NULL, 0), scale = gg(Surv(spend) ~ x1 + x2, list(sigma = ~ x1), 1))
save_ref(out, "side_s3_ldv_R.json")
