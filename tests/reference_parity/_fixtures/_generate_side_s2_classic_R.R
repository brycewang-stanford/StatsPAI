# R numbers for design, bounds, matching, MTE, survival and testing functions
# whose other reference is Stata. Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_side_s2_classic_R.R
# CondIndTests 0.1.5 comes from the CRAN archive; basic_lee_bound() is sourced
# from the scripts of github.com/vsemenova/leebounds at the commit below.
suppressPackageStartupMessages({
  library(gsDesign); library(rpact); library(MatchIt); library(survival)
  library(CondIndTests); library(dml.sensemakr); library(numDeriv)
})
source("tests/reference_parity/_fixtures/_side_s2_put.R")
rd <- function(f) read.csv(paste0(fx, f))
glmctl <- glm.control(epsilon = 1e-15, maxit = 200)

## ---- group_sequential ------------------------------------------------------
gs <- function(.key, ...) {
  # the tightest tolerance its boundary search accepts
  for (tl in 10^-(9:6)) {
    g <- try(gsDesign(..., tol = tl, r = 80), silent = TRUE)
    if (!inherits(g, "try-error")) break
  }
  cat(.key, "tol", tl, "\n")
  put(paste0("gs.", .key, ".u"), g$upper$bound)
  if (g$test.type > 2) put(paste0("gs.", .key, ".l"), g$lower$bound)
  put(paste0("gs.", .key, ".infl"), max(g$n.I))
  put(paste0("gs.", .key, ".en"), g$en)
}
gs("of3", k = 3, test.type = 2, alpha = .025, beta = .2, sfu = "OF")
gs("poc4", k = 4, test.type = 2, alpha = .025, beta = .1, sfu = "Pocock")
gs("wt5", k = 5, test.type = 2, alpha = .025, beta = .1, sfu = "WT", sfupar = .25)
gs("ldof4", k = 4, test.type = 2, alpha = .025, beta = .2, sfu = sfLDOF)
gs("ldpoc3u", k = 3, test.type = 1, alpha = .025, beta = .1, sfu = sfLDPocock,
   timing = c(.25, .6))
gs("kd3u", k = 3, test.type = 1, alpha = .05, beta = .2, sfu = sfPower, sfupar = 2)
gs("hsd4u", k = 4, test.type = 1, alpha = .025, beta = .2, sfu = sfHSD, sfupar = -4)
for (tt in 3:4)
  gs(c("bind", "nonbind")[tt - 2], k = 3, test.type = tt, alpha = .025,
     beta = .1, sfu = sfHSD, sfupar = -4, sfl = sfHSD, sflpar = -2)
d <- getDesignGroupSequential(kMax = 3, alpha = .05, beta = .2, sided = 2,
                              typeOfDesign = "OF", tolerance = 1e-10)
put("gs.rpact.crit", d$criticalValues)
put("gs.rpact.spent", d$alphaSpent)
put("gs.rpact.infl", getDesignCharacteristics(d)$inflationFactor)

## ---- optimal_design: known standard deviation --------------------------------
od <- function(key, delta, sd, power, alpha, r = 1)
  put(paste0("od.", key), getSampleSizeMeans(
    getDesignGroupSequential(kMax = 1, alpha = alpha, beta = 1 - power, sided = 2),
    alternative = delta, stDev = sd, normalApproximation = TRUE,
    allocationRatioPlanned = r)$numberOfSubjects[1])
od("a", .2, 1, .8, .05); od("b", .35, 2.1, .95, .05); od("c", .2, 1, .8, .05, 3 / 7)
od("d", .5, 1.3, .9, .01, 2)

## ---- attrition_test, balance_check ---------------------------------------------
a <- rd("misc_sens_attr.csv")
for (k in c(TRUE, FALSE)) {
  x <- chisq.test(table(a$treat, a$obs), correct = k)
  put(paste0("at.chi2.", k), c(x$statistic, x$p.value))
}
for (v in c("age", "inc")) {
  m <- summary(lm(reformulate(v, "I(1 - obs)"), a))$coefficients
  put(paste0("at.reg.", v), m[v, c(1, 2, 4)])
}
for (v in c("b1", "b2", "b3")) for (eq in c(TRUE, FALSE)) {
  x <- t.test(a[[v]][a$treat == 1], a[[v]][a$treat == 0], var.equal = eq)
  put(paste("ba", v, eq, sep = "."), c(x$estimate, x$statistic, x$p.value))
}
f0 <- anova(lm(treat ~ 1, a), lm(treat ~ b1 + b2 + b3, a))
put("ba.F", c(f0$F[2], f0$`Pr(>F)`[2]))
s <- sapply(c("b1", "b2", "b3"), function(v) {
  x <- a[[v]][a$treat == 1]; y <- a[[v]][a$treat == 0]
  (mean(x) - mean(y)) / sqrt((var(x) + var(y)) / 2) })
put("ba.nd", s)

## ---- gpscore ---------------------------------------------------------------------
g <- rd("gps_hirano_imbens_data.csv")
m <- lm(log(t) ~ x1 + x2 + x3, g)
s <- sqrt(mean(resid(m)^2))   # maximum likelihood divisor
put("gps.b", coef(m)); put("gps.sigma", s)
put("gps.r", dnorm(log(g$t), fitted(m), s))
# balance: within each treatment interval, compare its units with the others
# block by block of the score evaluated at the interval's median treatment
iv <- cut(g$t, c(-Inf, 1, 2, 3, Inf), labels = FALSE)
for (j in 1:4) {
  r <- dnorm(log(median(g$t[iv == j])), fitted(m), s)
  own <- r[iv == j]; q <- quantile(own, (1:3) / 4, type = 2)
  # each block ends at the largest score of the interval's own units in it
  top <- c(sapply(q, function(z) max(own[own <= z])), max(own))
  b <- findInterval(r, top, left.open = TRUE) + 1   # 5: above every own unit
  for (v in c("x1", "x2", "x3")) {
    out <- sapply(1:4, function(k) {
      x <- g[[v]][iv == j & b == k]; y <- g[[v]][iv != j & b == k]
      if (!length(x) || !length(y)) return(c(NA, NA, length(x) + length(y)))
      sp2 <- (sum((x - mean(x))^2) + sum((y - mean(y))^2)) / (length(x) + length(y) - 2)
      c(mean(y) - mean(x), sp2 * (1 / length(x) + 1 / length(y)), length(x) + length(y)) })
    ok <- !is.na(out[1, ]); w <- out[3, ok] / nrow(g)
    put(paste("gps.bal", j, v, sep = "."), c(sum(w * out[1, ok]), sqrt(sum(w^2 * out[2, ok]))))
  }
}

## ---- discrete_hazard without frailty ------------------------------------------------
h <- rd("discrete_hazard_sim.csv")
p <- h[rep(seq_len(nrow(h)), h$weeks), ]; p$t <- ave(p$id, p$id, FUN = seq_along)
p$ev <- as.integer(p$t == p$weeks & p$exit == 1)
m <- glm(ev ~ x1 + x2 + log(t), binomial("cloglog"), p, control = glmctl)
eta <- predict(m); mu <- fitted(m); X <- model.matrix(m)
# observed information: glm's own covariance uses the expected one
nll <- function(b) { e <- exp(drop(X %*% b)); -sum(ifelse(p$ev == 1, log(-expm1(-e)), -e)) }
V <- solve(hessian(nll, coef(m)))
cf <- summary(m)$coefficients
putn("dh.b", coef(m)); putn("dh.se_expected", cf[, 2])
putn("dh.se", setNames(sqrt(diag(V)), names(coef(m)))); put("dh.ll", -nll(coef(m)))

## ---- stteffects: survreg models, stacked estimating equations -------------------------
te <- rd("stteffects_data.csv")
stack_V <- function(psi, th) {   # sandwich of just-identified moments
  A <- jacobian(function(b) colMeans(psi(b)), th); P <- psi(th)
  iA <- solve(A); iA %*% (crossprod(P) / nrow(P)) %*% t(iA) / nrow(P)
}
ctl <- survreg.control(rel.tolerance = 1e-14, maxiter = 200)
wb_score <- function(th, X, t, d, w) {   # th = (beta, log scale)
  sg <- exp(th[ncol(X) + 1]); z <- (log(t) - drop(X %*% th[seq_len(ncol(X))])) / sg
  u <- exp(z); cbind(X * (u - d) / sg, (u - d) * z - d) * w }
Xo <- cbind(1, te$x1, te$x2); k <- 4
fit <- lapply(0:1, function(g) survreg(Surv(time, event) ~ x1 + x2, te[te$a == g, ],
                                        dist = "weibull", control = ctl))
mt <- function(th) exp(drop(Xo %*% th[1:3])) * gamma(1 + exp(th[4]))
th <- c(coef(fit[[1]]), log(fit[[1]]$scale), coef(fit[[2]]), log(fit[[2]]$scale))
for (es in c("ATE", "ATET")) {
  w <- if (es == "ATE") rep(1, nrow(te)) else te$a
  pom <- c(weighted.mean(mt(th[1:4]), w), weighted.mean(mt(th[5:8]), w))
  psi <- function(b) cbind(wb_score(b[1:4], Xo, te$time, te$event, te$a == 0),
    wb_score(b[5:8], Xo, te$time, te$event, te$a == 1),
    w * (mt(b[1:4]) - b[9]), w * (mt(b[5:8]) - b[10]))
  V <- stack_V(psi, c(th, pom))[9:10, 9:10]
  put(paste0("st.ra.", es), c(pom[2] - pom[1], sqrt(V[1, 1] + V[2, 2] - 2 * V[1, 2]),
                              pom[1], sqrt(V[1, 1])))
}
# inverse-probability weighting: logit for treatment, Weibull for censoring
pt <- glm(a ~ x1 + x2, binomial, te, control = glmctl)
cs <- survreg(Surv(time, 1 - event) ~ x1, te, dist = "weibull", control = ctl)
Xc <- cbind(1, te$x1)
G <- function(b) exp(-exp((log(te$time) - drop(Xc %*% b[1:2])) / exp(b[3])))
th <- c(coef(pt), coef(cs), log(cs$scale))
wts <- function(b) { q <- plogis(drop(Xo %*% b[1:3])); s <- G(b[4:6])
  cbind((1 - te$a) * te$event / (1 - q) / s, te$a * te$event / q / s) }
W <- wts(th); pom <- colSums(W * te$time) / colSums(W)
psi <- function(b) { W <- wts(b)
  cbind(Xo * (te$a - plogis(drop(Xo %*% b[1:3]))),
        wb_score(b[4:6], Xc, te$time, 1 - te$event, 1),
        W[, 1] * (te$time - b[7]), W[, 2] * (te$time - b[8])) }
V <- stack_V(psi, c(th, pom))[7:8, 7:8]
put("st.ipw.ATE", c(pom[2] - pom[1], sqrt(V[1, 1] + V[2, 2] - 2 * V[1, 2]),
                    pom[1], sqrt(V[1, 1])))

## ---- psmatch2 ------------------------------------------------------------------------------
d <- rd("psmatch2_data.csv"); d <- d[c("x1", "x2", "d", "y")]
ps <- glm(d ~ x1 + x2, binomial, d, control = glmctl)
d$e <- fitted(ps); put("pm.e", d$e)
for (k in c(1, 3)) for (cal in c(NA, .02)) {
  m <- matchit(d ~ x1 + x2, d, method = "nearest", distance = d$e, replace = TRUE,
               ratio = k, caliper = if (is.na(cal)) NULL else cal, std.caliper = FALSE)
  mm <- m$match.matrix; on <- rowSums(!is.na(mm)) > 0
  i1 <- as.integer(rownames(mm))[on]; ys <- rowMeans(matrix(d$y[as.integer(mm[on, ])], sum(on)), na.rm = TRUE)
  att <- mean(d$y[i1] - ys)
  w <- numeric(nrow(d))
  for (r in which(on)) { j <- as.integer(mm[r, !is.na(mm[r, ])]); w[j] <- w[j] + 1 / length(j) }
  n1 <- length(i1); c0 <- w > 0
  # the standard error of the psmatch2 help file from MatchIt's matches
  se <- sqrt(var(d$y[i1]) / n1 + var(d$y[c0]) * sum(w^2) / n1^2)
  put(sprintf("pm.%d.%s", k, if (is.na(cal)) "none" else "cal"), c(att, n1, sum(w^2), se))
}

## ---- lee_bounds, selection_bounds ------------------------------------------------------------
sha <- "8c7959547e02efff5b65026f97026db97fe80ba6"
for (f in c("auxiliary", "first_stage_functions", "leebounds", "second_stage_functions"))
  source(sprintf("https://raw.githubusercontent.com/vsemenova/leebounds/%s/R/%s.R", sha, f))
as_lee <- function(x) data.frame(treat = x$d, selection = x$s, outcome = ifelse(x$s == 1, x$y, 0))
lee <- function(x, type) {   # Lee (2009): keep the outcomes at or beyond the quantile
  y1 <- x$y[x$d == 1 & x$s == 1]; y0 <- x$y[x$d == 0 & x$s == 1]
  s1 <- mean(x$s[x$d == 1]); s0 <- mean(x$s[x$d == 0])
  p <- abs(s1 - s0) / max(s1, s0)
  trim <- function(y) c(mean(y[y <= quantile(y, 1 - p, type = type)]),
                        mean(y[y >= quantile(y, p, type = type)]))
  if (s1 >= s0) trim(y1) - mean(y0) else mean(y1) - rev(trim(y0))
}
l <- rd("leebounds_samples.csv")
for (k in 1:8) {
  x <- l[l$sample == k, ]
  put(paste0("lee.authors.", k), GetBounds(basic_lee_bound(as_lee(x))))
  put(paste0("lee.type7.", k), lee(x, 7)); put(paste0("lee.type2.", k), lee(x, 2))
}
l <- rd("leebounds_tight.csv")
for (cv in c("x", "x z")) {   # cell by cell, averaged over the always observed
  cell <- interaction(l[strsplit(cv, " ")[[1]]], drop = TRUE)
  b <- sapply(split(l, cell), lee, type = 2)
  # always observed: the selected units of the less retained arm
  arm <- which.min(tapply(l$s, l$d, mean)) - 1
  w <- sapply(split(l, cell), function(x) sum(x$s[x$d == arm]))
  put(paste0("lee.cond.", gsub(" ", "", cv)), drop(b %*% w) / sum(w))
}

## ---- local_iv: outcome on x, p x and phi(Phi^-1(p)), probit first stage --------------------
d <- rd("local_iv_mte.csv")
pr <- glm(d ~ x + w + z, binomial("probit"), d, control = glmctl)
d$p <- fitted(pr); d$k <- dnorm(qnorm(d$p))
m <- lm(y ~ x + w + p + p:x + p:w + k, d)
for (v in c("iid", "hc1")) {
  V <- if (v == "iid") vcov(m) else sandwich::vcovHC(m, type = "HC1")
  put(paste0("liv.se.", v), sqrt(diag(V)))
}
put("liv.b", coef(m))
# both stages stacked: the default standard errors
Xp <- model.matrix(pr); Xm <- cbind(d$x, d$w)
psi <- function(b) {
  e <- drop(Xp %*% b[1:4]); q <- pnorm(e); X <- cbind(1, Xm, q, dnorm(e), q * Xm)
  cbind(Xp * dnorm(e) * (d$d - q) / (q * (1 - q)), X * (d$y - drop(X %*% b[5:11])))
}
# expected information for the probit block
th <- c(coef(pr), coef(m)); A <- jacobian(function(b) colMeans(psi(b)), th)
A[1:4, 1:4] <- -crossprod(Xp * sqrt(dnorm(predict(pr))^2 / (d$p * (1 - d$p)))) / nrow(d)
P <- psi(th) %*% t(solve(A))
put("liv.se.stacked", sqrt(diag(crossprod(P)))[5:11] / nrow(d))

## ---- mte: polynomial marginal treatment responses, arm by arm --------------------------------
d <- rd("mte_mtefe.csv")
for (K in 1:3) for (lk in c("logit", "probit")) {
  P <- fitted(glm(d ~ z1 + z2, binomial(lk), d, control = glmctl))
  R1 <- sapply(0:K, function(j) P^j / (j + 1))
  R0 <- sapply(0:K, function(j) (1 - P^(j + 1)) / ((j + 1) * (1 - P)))
  f1 <- lm(d$y ~ R1 - 1, subset = d$d == 1); f0 <- lm(d$y ~ R0 - 1, subset = d$d == 0)
  key <- paste("mte", K, lk, sep = ".")
  put(paste0(key, ".t1"), coef(f1)); put(paste0(key, ".t0"), coef(f0))
  V1 <- sandwich::vcovHC(f1, type = "HC1"); V0 <- sandwich::vcovHC(f0, type = "HC1")
  put(paste0(key, ".se1"), sqrt(diag(V1))); put(paste0(key, ".se0"), sqrt(diag(V0)))
  dl <- coef(f1) - coef(f0); a <- 1 / (0:K + 1)
  put(paste0(key, ".ate"), c(sum(a * dl), sqrt(drop(a %*% (V1 + V0) %*% a))))
  put(paste0(key, ".att"), sum(sapply(0:K, function(j) mean(P^(j + 1)) / (j + 1)) * dl) / mean(P))
}

## ---- dml_sensitivity ------------------------------------------------------------------------------
set.seed(3); data("pension"); q <- pension[sample(nrow(pension), 600), ]
xn <- c("age", "inc", "educ", "fsize")
dd <- data.frame(y = q$net_tfa / 1000, d = q$e401, q[xn]); fold <- rep(1:3, length.out = 600)
sens <- function(key, th, S2, se, seS2, cov, obj = NULL) {
  for (r2 in c(1, .25)) {
    cb <- if (is.null(obj)) confidence_bounds(theta.s = th, S2 = S2, se.theta.s = se,
      se.S2 = seS2, cov.theta.S2 = cov, cf.y = .04, cf.d = .03, rho2 = r2, level = .95)
    else confidence_bounds(obj, cf.y = .04, cf.d = .03, rho2 = r2, level = .95)
    put(paste0("sens.", key, ".cb", r2), cb)
  }
}
# partially linear model, linear learners, three given folds
ey <- ed <- numeric(600)
for (f in 1:3) { tr <- fold != f
  ey[!tr] <- dd$y[!tr] - predict(lm(y ~ age + inc + educ + fsize, dd, tr), dd[!tr, ])
  ed[!tr] <- dd$d[!tr] - predict(lm(d ~ age + inc + educ + fsize, dd, tr), dd[!tr, ]) }
th <- sum(ey * ed) / sum(ed^2); u <- ey - th * ed
s2 <- mean(u^2); n2 <- 1 / mean(ed^2)
psi <- u * ed * n2; ps2 <- (u^2 - s2) * n2 - s2 * n2^2 * (ed^2 - 1 / n2)
put("sens.plr.fit", c(th, sqrt(mean(psi^2) / 600), s2 * n2))
sens("plr", th, s2 * n2, sqrt(mean(psi^2) / 600), sqrt(mean(ps2^2) / 600), mean(psi * ps2) / 600)
# interactive model: the package's own fit, its predictions handed to sp.dml
fit <- dml(dd$y, dd$d, as.matrix(dd[xn]), model = "npm", cf.folds = 3, cf.seed = 3,
           yreg = "lm", dreg = "glm", d.class = TRUE, verbose = FALSE)
pp <- fit$fits[[1]]$preds
for (v in c("yhat0", "yhat1", "dhat")) put(paste0("sens.irm.", v), pp[[v]])
put("sens.irm.fit", c(coef(fit), se(fit)))
sens("irm", obj = fit)

rv <- c(robustness_value(fit, alpha = 1), robustness_value(fit, alpha = .2))
put("sens.irm.rv", rv)
for (v in names(dd)) put(paste0("sens.data.", v), dd[[v]])

## ---- kci_test ---------------------------------------------------------------------------------------
kc <- rd("kernel_ci_data.csv")
for (k in unique(kc$dataset)) {
  x <- kc[kc$dataset == k, ]
  r <- KCI(x$a, x$b, x[c("c", "d")], GP = FALSE, thresh = 0); put(paste0("kci.", k, ".cd"), c(r$testStatistic, r$pvalue))
  r <- KCI(x$a, x$c, x["d"], GP = FALSE, thresh = 0); put(paste0("kci.", k, ".d"), c(r$testStatistic, r$pvalue))
  r <- KCI(x$a, x$b, x["c"], GP = FALSE, thresh = 0, width = .9); put(paste0("kci.", k, ".w"), c(r$testStatistic, r$pvalue))
}
save_side("side_s2_classic_R.csv")
