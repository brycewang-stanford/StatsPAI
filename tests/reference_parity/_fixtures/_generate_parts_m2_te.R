# R references for parts of treatment-effect estimators that no fixture had
# covered (2026-12-24). Every block composes the number from a documented
# package or from lm / glm on committed data, and writes parts_m2_te_R.json.
#
#   Rscript tests/reference_parity/_fixtures/_generate_parts_m2_te.R
#
# DynTxRegime, regsensitivity, survtmle and binsreg sit in private libraries.
.libPaths(c(path.expand(c("~/.statspai-rlib-pc-forest1", "~/.statspai-rlib-dec22-bf",
                          "~/.cache/statspai-refs/Rlib", "~/.cache/statspai-refs/Rlib_m2")), .libPaths()))
suppressPackageStartupMessages({
  library(jsonlite); library(sandwich); library(DynTxRegime); library(AER)
  library(regsensitivity); library(survtmle); library(survival); library(binsreg)
})
.f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
if (length(.f)) setwd(dirname(normalizePath(.f)))
num <- function(x) unname(as.numeric(x))
tight <- glm.control(epsilon = 1e-15, maxit = 100)
out <- list()

# ---- sp.ipcw(method = "pooled_logistic"): the weights by hand from glm -----
d <- read.csv("dtr_backward.csv")
obs <- as.integer(seq_len(nrow(d)) %% 5 != 0 | d$x1 > 0.8)
ipcw <- function(top_model, trunc) {
  p <- fitted(glm(obs ~ x1 + b0, binomial, d, control = tight))
  top <- if (is.null(top_model)) 1 else fitted(glm(top_model, binomial, d, control = tight))
  w <- ifelse(obs == 1, top / p, 0)
  if (trunc) {
    q <- quantile(w[obs == 1], c(.01, .99), type = 7)
    w[obs == 1] <- pmin(pmax(w[obs == 1], q[1]), q[2])
  }
  num(w)
}
out$ipcw <- list(observed = obs, default = ipcw(obs ~ 1, TRUE),
                 numerator = ipcw(obs ~ a1, TRUE), raw = ipcw(NULL, FALSE))

# ---- sp.q_learning(include_interactions = FALSE) ---------------------------
hist <- list(c("b0", "x1"), c("b0", "a1", "x1", "x2"),
             c("b0", "a1", "x1", "a2", "x2", "x3"))
fit <- NULL; stages <- list()
for (k in 3:1) {
  main <- buildModelObj(model = reformulate(hist[[k]]), solver.method = "lm")
  cont <- buildModelObj(model = ~ 1, solver.method = "lm")
  fit <- qLearn(moMain = main, moCont = cont, data = d,
                response = if (is.null(fit)) d$y else fit,
                txName = paste0("a", k), verbose = FALSE)
  ot <- optTx(fit)
  stages[[k]] <- list(opt = as.integer(ot$optimalTx),
                      advantage = num(ot$decisionFunc[, 2] - ot$decisionFunc[, 1]))
}
out$q_main_only <- list(value = num(estimator(fit)), stages = stages)

# ---- sp.bartik with regional shocks: leave-one-out instrument --------------
# growth of industry k in region i: national growth plus a wave that differs
# by cell, the same expression in the test
loc <- read.csv("shiftshare_weighted_loc.csv")
S <- as.matrix(read.csv("shiftshare_weighted_shares.csv", header = FALSE))
g <- read.csv("shiftshare_weighted_shocks.csv")$g
n <- nrow(S); K <- ncol(S)
G <- outer(1:n, 1:K, function(i, k) g[k] + 0.5 * sin(1.7 * i + 0.9 * k))
Gloo <- (matrix(colSums(G), n, K, byrow = TRUE) - G) / (n - 1)
loc$zloo <- rowSums(S * Gloo)
iv <- function(w) {
  m <- if (w) ivreg(y ~ x + c1 + c2 | zloo + c1 + c2, data = loc, weights = w) else
    ivreg(y ~ x + c1 + c2 | zloo + c1 + c2, data = loc)
  V <- vcovHC(m, type = "HC1")
  list(b = num(coef(m)), se = num(sqrt(diag(V))))
}
fs <- lm(x ~ zloo + c1 + c2, loc)
out$bartik <- c(iv(FALSE), list(
  z = num(loc$zloo), first = num(coef(fs)["zloo"]),
  F_hc1 = num(waldtest(fs, . ~ . - zloo, vcov = function(m) vcovHC(m, "HC1"))$F[2]),
  F_iid = num(waldtest(fs, . ~ . - zloo)$F[2])))

# ---- sp.rdit: kernels, seasonal adjustment, datetime axis ------------------
tt <- read.csv("rd_closure_time.csv")
tt$date <- as.Date("2015-01-01") + tt$t - 1
rdit <- function(x, y, h, kern) {
  s <- data.frame(x, y)[abs(x) <= h, ]
  u <- s$x / h
  s$w <- switch(kern, epanechnikov = pmax(0, .75 * (1 - u^2)), gaussian = dnorm(u),
                triangular = 1 - abs(u))
  s$D <- as.numeric(s$x >= 0)
  lag <- max(1, floor(4 * (nrow(s) / 100)^(2 / 9)))
  # a row of weight zero at the edge counts in sandwich's n but not in lm's
  m <- lm(y ~ x + D + D:x, data = s[s$w > 0, ], weights = w)
  V <- NeweyWest(m, lag = lag, prewhite = FALSE, adjust = FALSE)
  c(tau = num(coef(m)["D"]), se = num(sqrt(diag(V))["D"]), lag = lag)
}
x <- as.numeric(tt$date - as.Date("2015-07-20"))
adj <- function(f) resid(lm(tt$y ~ factor(f)))
lt <- as.POSIXlt(tt$date)
out$rdit <- list(
  epanechnikov = rdit(tt$t - 200.5, tt$y, 120, "epanechnikov"),
  gaussian = rdit(tt$t - 200.5, tt$y, 120, "gaussian"),
  date = rdit(x, tt$y, 120, "triangular"),
  month = rdit(x, adj(lt$mon), 120, "triangular"),
  quarter = rdit(x, adj(lt$mon %/% 3), 120, "epanechnikov"),
  dow = rdit(x, adj(lt$wday), 120, "gaussian"))

# ---- sp.mte with a covariate: least squares by arm, then linear forms ------
# E[y | p, x, d = 1] = sum_k x' t1_k p^k / (k + 1) and
# E[y | p, x, d = 0] = sum_k x' t0_k (1 - p^(k+1)) / ((k + 1) (1 - p)).
m <- read.csv("mte_mtefe.csv")
m$x <- cos(seq_len(nrow(m)))
mte <- function(K) {
  p <- num(fitted(glm(d ~ x + z1 + z2, binomial, m, control = tight)))
  keep <- p > .01 & p < .99
  s <- m[keep, ]; p <- p[keep]
  arm <- function(a) {
    B <- do.call(cbind, lapply(0:K, function(k) {
      w <- if (a == 1) p^k / (k + 1) else (1 - p^(k + 1)) / ((k + 1) * (1 - p))
      cbind(w, w * s$x) }))
    dd <- data.frame(y = s$y, B)[s$d == a, ]
    f <- lm(y ~ . - 1, dd)
    list(b = num(coef(f)), V = unname(vcovHC(f, "HC1")))
  }
  a1 <- arm(1); a0 <- arm(0); b <- a1$b - a0$b; V <- a1$V + a0$V
  X <- cbind(1, s$x); o <- 1:(K + 1)
  form <- function(W) as.numeric(t(apply(W, 2, function(v) colMeans(v * X))))
  up <- outer(p, o, function(p, o) p^o / o); fu <- matrix(1 / o, length(p), K + 1, byrow = TRUE)
  stack <- function(W, div) unlist(lapply(o, function(k) colMeans(W[, k] * X))) / div
  L <- rbind(ate = stack(fu, 1), att = stack(up, mean(p)), atu = stack(fu - up, mean(1 - p)))
  curve <- t(sapply(c(.25, .5, .75), function(u) unlist(lapply(0:K, function(k) u^k * colMeans(X)))))
  list(n = nrow(s), theta1 = a1$b, theta0 = a0$b, se1 = num(sqrt(diag(a1$V))),
       se0 = num(sqrt(diag(a0$V))), est = num(L %*% b), se = num(sqrt(diag(L %*% V %*% t(L)))),
       curve = num(curve %*% b), curve_se = num(sqrt(diag(curve %*% V %*% t(curve)))))
}
out$mte <- list(k1 = mte(1), k2 = mte(2))

# ---- sp.bayes_cox(baseline = "partial"): log partial likelihood at given b --
lung2 <- subset(lung, !is.na(ph.ecog))
at <- list(c(0, 0, 0), c(.01, -.5, .4), c(.03, .2, -.3))
loglik <- function(ties) num(sapply(at, function(b)
  coxph(Surv(time, status) ~ age + sex + ph.ecog, lung2, init = b, ties = ties,
        control = coxph.control(iter.max = 0))$loglik[2]))
out$cox <- list(at = at, efron = loglik("efron"), breslow = loglik("breslow"),
                data = lung2[, c("time", "status", "age", "sex", "ph.ecog")])

# ---- sp.breakdown_frontier(rybar =): both equations bounded ----------------
r <- read.csv("dmp_regsens.csv")
fr <- y ~ x + w1 + w2 + w3
idset <- function(...) {
  b <- identified_set(regsen_bounds(fr, r, ...))
  list(rxbar = b$rxbar, rybar = num(b$rybar), cbar = b$cbar, lower = num(b$bmin),
       upper = num(b$bmax))
}
bp <- function(...) breakdown_frontier(regsen_breakdown(fr, r, ...))$breakdown
out$rybar <- list(
  half = idset(rxbar = c(.3, .6, .9), rybar = c(.5, 2), cbar = .5),
  full = idset(rxbar = c(.2, .4, .6, .8, 1), rybar = 1, cbar = 1),
  zero = idset(rxbar = c(.5, 1), rybar = c(1, 2), cbar = 0),
  near_zero = idset(rxbar = c(.5, 1), rybar = c(1, 2), cbar = 1e-7),
  breakdown_ry1 = bp(cbar = .5, rybar = 1), breakdown_ry2 = bp(cbar = .5, rybar = 2),
  breakdown_tied = bp(cbar = 1, rybar_expr = function(x) x))

# ---- sp.survival_tmle: two event types -------------------------------------
# survtmle multiplies the clever covariate by one minus the other hazards and
# its working model multiplies by it again, so with two event types the
# targeting solves another equation than its influence curve: mean_ic stays
# above tol. `fixed` removes the extra factor and tightens the inner optim.
sv <- read.csv("survival_tmle.csv")
stm <- function(t0, j) {
  e <- data.frame(ftime = sv$t2, ftype = sv$e2)
  e$ftype[e$ftime > t0] <- 0; e$ftime <- pmin(e$ftime, t0)
  time <- if (t0 > 1) paste0(paste0("I(t==", 2:t0, ")", collapse = "+"), "+") else ""
  form <- paste0("trt*(", time, "w1+w2)")
  s <- suppressWarnings(survtmle(ftime = e$ftime, ftype = e$ftype, trt = sv$a,
    adjustVars = sv[, c("w1", "w2")], t0 = t0, glm.trt = "w1+w2", glm.ftime = form,
    glm.ctime = form, method = "hazard", returnIC = TRUE, maxIter = 40, tol = 1e-9,
    gtol = 1e-3, ftypeOfInterest = j))
  data.frame(t0, cause = j, arm = 0:1, est = num(s$est), se = num(sqrt(diag(s$var))),
             mean_ic = max(abs(s$meanIC)))
}
grid <- expand.grid(j = 1:2, t0 = c(1, 3, 5))
patch <- function(name, from, to) {
  f <- getFromNamespace(name, "survtmle")
  src <- paste(deparse(f, width.cutoff = 500), collapse = "\n")
  stopifnot(grepl(from, src, fixed = TRUE))
  h <- eval(parse(text = gsub(from, to, src, fixed = TRUE)))
  environment(h) <- environment(f); assignInNamespace(name, h, "survtmle")
}
patch("fluctuateHazards", "reltol = 1e-07", "reltol = 1e-15")
asis <- do.call(rbind, Map(stm, grid$t0, grid$j))
patch("updateVariables", "(1 - x[[paste0(\"hazNot\", j)]]) * ((x$t < t0)", "((x$t < t0)")
patch("getHazardInfluenceCurve", "/(1 - dataList[[1]][[paste0(\"hazNot\", j)]])", "")
out$survtmle <- list(as_is = asis, fixed = do.call(rbind, Map(stm, grid$t0, grid$j)))

# ---- sp.binscatter(method = "binsreg"): number of bins with mass points ----
bn <- read.csv("binsreg_ties.csv")
grp <- function(k) { v <- floor((rank(bn$normal) - 1) * k / 700); v / 7 + v^2 / 500 }
sel <- function(x, w = NULL) {
  s <- suppressWarnings(if (is.null(w)) binsregselect(bn$y, x) else binsregselect(bn$y, x, w = w))
  c(s$nbinsrot.poly, s$nbinsrot.regul, s$nbinsdpi)
}
xs <- c(list(coarse = bn$coarse, normal = bn$normal),
        lapply(c(g60 = 60, g90 = 90, g140 = 140, g250 = 250, g400 = 400), grp))
out$nbins <- list(plain = lapply(xs, sel), control = lapply(xs, sel, w = bn$w))

out$versions <- sapply(c("DynTxRegime", "regsensitivity", "survtmle", "sandwich", "AER",
                         "survival", "binsreg"), function(p) as.character(packageVersion(p)))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, dataframe = "columns"),
           "parts_m2_te_R.json")
