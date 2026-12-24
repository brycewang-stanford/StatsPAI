# R side of the count models that were first compared with Stata.
#
#   Rscript tests/reference_parity/_fixtures/_generate_side_s3_counts.R
#
# from the repository root. Each case keeps the package's own estimates
# ("pkg") and the maximum of the likelihood written with the package's
# density ("ml", see _side_s3_ml.R). Reads pc_regression_ldv.csv and
# b7_count_data.csv.
source("tests/reference_parity/_fixtures/_side_s3_ml.R")
suppressPackageStartupMessages({library(VGAM); library(gamlss.dist); library(bivpois); library(GJRM); library(pscl); library(MASS)})
out <- list(versions = ver("VGAM", "gamlss.dist", "bivpois", "GJRM", "pscl", "MASS", "pbivnorm", "numDeriv"))
tight <- vglm.control(epsilon = 1e-14, maxit = 200)
vg <- function(f, order = NULL) {
  b <- unname(coef(f)); if (!is.null(order)) b <- b[order]
  list(b = b, ll = logLik(f))
}
say <- function(k) { x <- out[[k]]; cat(sprintf("%-22s steps %d  pkg gap %.1e\n", k, x$ml$steps, if (is.null(x$pkg)) NA else max(abs(x$pkg$b - x$ml$b) / x$ml$se))) }

# ---- truncated counts, pc_regression_ldv.csv --------------------------------
d <- read.csv(file.path(fx, "pc_regression_ldv.csv"))
p <- d[d$cnt > 0, ]
X <- cbind(p$x1, p$x2, 1)
f <- vglm(cnt ~ x1 + x2, pospoisson, data = p, control = tight)
out$tpoisson <- list(pkg = vg(f, c(2, 3, 1)),
  ml = ml_ref(function(q) dgaitdpois(p$cnt, exp(X %*% q[1:3]), truncate = 0, log = TRUE), coef(f)[c(2, 3, 1)], p$g))
q1 <- d[d$cnt > 1, ]; X1 <- cbind(q1$x1, q1$x2, 1)
f <- vglm(cnt ~ x1 + x2, gaitdpoisson(truncate = 0:1), data = q1, control = tight)
out$tpoisson_ll1 <- list(pkg = vg(f, c(2, 3, 1)),
  ml = ml_ref(function(q) dgaitdpois(q1$cnt, exp(X1 %*% q[1:3]), truncate = 0:1, log = TRUE), coef(f)[c(2, 3, 1)]))
f <- vglm(cnt ~ x1 + x2, posnegbinomial(lmunb = "loglink", lsize = "loglink"), data = p,
          control = vglm.control(epsilon = 1e-12, maxit = 500))
st <- c(coef(f)[c(3, 4, 1)], -coef(f)[2])
out$tnbreg <- list(pkg = list(b = unname(st), ll = logLik(f)),
  ml = ml_ref(function(q) dgaitdnbinom(p$cnt, size.p = rep(exp(-q[4]), nrow(p)), munb.p = as.vector(exp(X %*% q[1:3])),
                                       truncate = 0, log = TRUE), st, p$g))
# dispersion(constant): size = mu / delta
out$tnbreg_constant <- list(
  ml = ml_ref(function(q) { mu <- as.vector(exp(X %*% q[1:3]))
    dgaitdnbinom(p$cnt, size.p = mu / exp(q[4]), munb.p = mu, truncate = 0, log = TRUE) }, c(st[1:3], 0), p$g))

# ---- b7_count_data.csv ------------------------------------------------------
d <- read.csv(file.path(fx, "b7_count_data.csv")); n <- nrow(d)
X <- cbind(1, d$x1, d$x2); mu_ <- function(q) as.vector(exp(X %*% q[1:3]))
# generalised negative binomial: ln(alpha) = a + b z1
f <- vglm(yg ~ x1 + x2 + z1, negbinomial(lmu = "loglink", lsize = "loglink", zero = NULL), data = d,
          constraints = list("(Intercept)" = diag(2), x1 = rbind(1, 0), x2 = rbind(1, 0), z1 = rbind(0, 1)),
          control = vglm.control(epsilon = 1e-13, maxit = 500))
b <- coef(f); st <- c(b[1], b[3], b[4], -b[2], -b[5])
out$gnbreg <- list(pkg = list(b = unname(st), ll = logLik(f)),
  ml = ml_ref(function(q) dnbinom(d$yg, mu = mu_(q), size = exp(-(q[4] + q[5] * d$z1)), log = TRUE), st, d$id))
# right- and left-censored Poisson
d$at <- as.numeric(d$y < 5); d$yc <- pmin(d$y, 5)
f <- vglm(SurvS4(yc, at) ~ x1 + x2, cens.poisson, data = d, control = tight)
out$cpoisson_ul <- list(pkg = vg(f),
  ml = ml_ref(function(q) ifelse(d$y >= 5, ppois(4, mu_(q), lower.tail = FALSE, log.p = TRUE), dpois(d$y, mu_(q), log = TRUE)), coef(f), d$id))
d$al <- as.numeric(d$y > 1); d$yl <- pmax(d$y, 2)  # at = 0: below 2
f <- vglm(SurvS4(yl, al, type = "left") ~ x1 + x2, cens.poisson, data = d, control = tight)
out$cpoisson_ll <- list(pkg = vg(f),
  ml = ml_ref(function(q) ifelse(d$y <= 1, ppois(1, mu_(q), log.p = TRUE), dpois(d$y, mu_(q), log = TRUE)), coef(f)))
# generalised Poisson: dispersion index 1 / (1 - delta)^2
f <- vglm(y ~ x1 + x2, genpoisson1(ldispind = "loglink"), data = d, control = vglm.control(epsilon = 1e-13, maxit = 500))
b <- coef(f); st <- c(b[1], b[3], b[4], atanh(1 - exp(-b[2] / 2)))
gp <- function(y, mu, a) { del <- tanh(a); dgenpois0(y, theta = mu * (1 - del), lambda = del, log = TRUE) }
out$gpoisson <- list(pkg = list(b = unname(st), ll = logLik(f)),
  ml = ml_ref(function(q) gp(d$y, mu_(q), q[4]), st, d$id))
zi <- function(y, eta, lf) { pz <- plogis(eta); ifelse(y == 0, log(pz + (1 - pz) * exp(lf)), log1p(-pz) + lf) }
out$zigp <- list(ml = ml_ref(function(q) zi(d$yz, q[5] + q[6] * d$z1, gp(d$yz, mu_(q), q[4])), c(.4, .4, -.2, .2, -.3, .3)))
# zero-inflated negative binomial
f <- zeroinfl(yz ~ x1 + x2 | z1, data = d, dist = "negbin", EM = FALSE, reltol = 1e-15)
st <- c(coef(f)[1:3], -log(f$theta), coef(f)[4:5])
out$zinb <- list(pkg = list(b = unname(st), ll = as.numeric(logLik(f))),
  ml = ml_ref(function(q) zi(d$yz, q[5] + q[6] * d$z1, dnbinom(d$yz, mu = mu_(q), size = exp(-q[4]), log = TRUE)), st, d$id))
f <- glm.nb(y ~ x1 + x2, data = d, control = glm.control(epsilon = 1e-14, maxit = 200))
st <- c(coef(f), -log(f$theta))
out$nb2 <- list(pkg = list(b = unname(st), ll = as.numeric(logLik(f))),
  ml = ml_ref(function(q) dnbinom(d$y, mu = mu_(q), size = exp(-q[4]), log = TRUE), st, d$id))
out$nb1 <- list(ml = ml_ref(function(q) dnbinom(d$y, mu = mu_(q), size = mu_(q) / exp(q[4]), log = TRUE), c(coef(f), .2), d$id))
# NBF: variance mu + sigma mu^nu; Poisson-inverse Gaussian: variance mu + sigma mu^2
out$nbp <- list(ml = ml_ref(function(q) dNBF(d$y, mu = mu_(q), sigma = exp(q[5]), nu = q[4], log = TRUE), c(coef(f), 1.7, -.1), d$id))
out$pig <- list(ml = ml_ref(function(q) dPIG(d$y, mu = mu_(q), sigma = exp(q[4]), log = TRUE), c(coef(f), -.1), d$id))
for (k in names(out)[-1]) say(k)

# ---- two counts -------------------------------------------------------------
m2 <- function(q) as.vector(exp(X %*% q[4:6]))
f <- bp.mle(as.matrix(d[, c("b1", "b2")]))
out$bipoisson_const <- list(pkg = list(lambda = unname(f$lambda), ll = unname(f$loglik[2])))
st <- c(.4, .34, -.29, .27, -.26, .05, -.6)
bp <- function(q) mapply(function(a, b, l1, l2, l3) dbp(a, b, c(l1, l2, l3), logged = TRUE),
                         d$b1, d$b2, mu_(q), m2(q), exp(q[7]))
out$bipoisson <- list(ml = ml_ref(bp, st, d$id))
cop <- function(name, dep) {
  f <- gjrm(list(b1 ~ x1 + x2, b2 ~ x1 + x2), data = d, copula = name, margins = c("P", "P"), model = "B")
  list(pkg = list(b = c(unname(coef(f)[1:6]), dep(coef(f)[7])), eta = unname(coef(f)[7]), se = unname(sqrt(diag(f$Vb))), ll = as.numeric(logLik(f)), theta = unname(f$theta[1])))
}
# the rectangle probability of each pair, with the copulas written out
rect <- function(C) function(q) {
  l1 <- mu_(q); l2 <- m2(q)
  u1 <- ppois(d$b1, l1); u0 <- ppois(d$b1 - 1, l1); v1 <- ppois(d$b2, l2); v0 <- ppois(d$b2 - 1, l2)
  z <- function(u, v) ifelse(u <= 0 | v <= 0, 0, C(pmax(u, 1e-300), pmax(v, 1e-300), q[7]))
  log(z(u1, v1) - z(u0, v1) - z(u1, v0) + z(u0, v0))
}
Cf <- list(
  N = function(u, v, e) pbivnorm::pbivnorm(pmin(qnorm(u), 30), pmin(qnorm(v), 30), tanh(e)),
  F = function(u, v, e) -log1p(expm1(-e * u) * expm1(-e * v) / expm1(-e)) / e,
  C0 = function(u, v, e) (u^(-exp(e)) + v^(-exp(e)) - 1)^(-exp(-e)))
for (k in names(Cf)) {
  r <- cop(k, identity)
  r$ml <- ml_ref(rect(Cf[[k]]), r$pkg$b, d$id)
  r$ll_at_pkg <- sum(rect(Cf[[k]])(r$pkg$b))  # the exact likelihood at gjrm's estimates
  out[[paste0("copula_", k)]] <- r
  say(paste0("copula_", k))
  cat(k, r$pkg$ll - r$ml$ll, max(abs(r$pkg$se / r$ml$se - 1)), "\n")
}
save_ref(out, "side_s3_counts_R.json")
