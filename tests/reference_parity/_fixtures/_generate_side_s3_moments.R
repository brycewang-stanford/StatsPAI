# R side of the moment estimators, two-step corrections and systems of
# nonlinear equations. Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_side_s3_moments.R
source("tests/reference_parity/_fixtures/_side_s3_ml.R")
suppressPackageStartupMessages({ library(gmm); library(momentfit); library(ivreg); library(systemfit) })
rd <- function(f) read.csv(file.path(fx, f))
tab <- function(b, V) list(b = unname(b), se = unname(sqrt(diag(V))))
out <- list(versions = ver("gmm", "momentfit", "ivreg", "systemfit"))
# as many moments as parameters: solve them, then the sandwich
mest <- function(g, start, cluster, wt = 1) {
  p <- as.numeric(start); f <- function(q) colSums(wt * g(q)); a <- list(r = 6, d = 0.01)
  for (i in 1:50) { s <- solve(numDeriv::jacobian(f, p, method.args = a), f(p)); p <- p - s; if (max(abs(s) / (abs(p) + .1)) < 1e-13) break }
  A <- solve(numDeriv::jacobian(f, p, method.args = a)); G <- wt * g(p)
  S <- rowsum(G, cluster)
  list(b = p, se = sqrt(diag(A %*% crossprod(G) %*% t(A))), se_cluster0 = sqrt(diag(A %*% crossprod(S) %*% t(A))), G = nrow(S))
}

## control functions -------------------------------------------------------------
d <- rd("pc_regression_cf.csv"); Z1 <- with(d, cbind(1, x, z1, z2)); Z2 <- with(d, cbind(1, x, z3))
g <- function(p) { v1 <- d$d1 - drop(Z1 %*% p[1:4]); v2 <- d$d2 - drop(Z2 %*% p[5:7]); X <- with(d, cbind(x, d1, d2, 1, v1, v2))
  cbind(v1 * Z1, v2 * Z2, (d$y - drop(X %*% p[8:13])) * X) }
f1 <- lm(d1 ~ x + z1 + z2, d); f2 <- lm(d2 ~ x + z3, d)
cl <- d$cl
out$cfregress <- mest(g, c(coef(f1), coef(f2), coef(lm(y ~ x + d1 + d2 + residuals(f1) + residuals(f2), d))[c(2:4, 1, 5:6)]), cl)

## generalised linear models with a corrected regressor --------------------------------
m <- rd("mismeasured.csv"); inv <- list(count = exp, bin = plogis, lin = identity, pos = exp)
fam <- list(count = poisson(), bin = binomial(), lin = gaussian(), pos = Gamma("log"))
res <- function(y, eta) if (y == "pos") m[[y]] * exp(-eta) - 1 else m[[y]] - inv[[y]](eta)
Zq <- with(m, cbind(1, z, w2, v)); fs <- lm(w1 ~ z + w2 + v, m); m$xh <- fitted(fs)
qvf <- function(y) mest(function(p) { xh <- drop(Zq %*% p[1:4]); X <- cbind(1, xh, m$z); u <- res(y, drop(X %*% p[5:7])); cbind((m$w1 - xh) * Zq, u * X) },
  c(coef(fs), coef(glm(reformulate(c("xh", "z"), y), fam[[y]], m))), m$g)
out$qvf <- lapply(setNames(nm = names(fam)), qvf)
W <- as.matrix(m[, c("w1", "w2", "w3")]); k <- rowSums(!is.na(W)); wb <- rowMeans(W, na.rm = TRUE); S <- rowSums((W - wb)^2, na.rm = TRUE)
n <- nrow(m); nu <- sum(k) - sum(k^2) / sum(k); mw <- sum(k * wb) / sum(k); mz <- mean(m$z); szz <- var(m$z); suu <- sum(S) / sum(k - 1)
sxx <- (sum(k * (wb - mw)^2) - (n - 1) * suu) / nu; sxz <- sum(k * (wb - mw) * (m$z - mz)) / nu
xc <- function(q) q[1] + ((q[4] * q[6] - q[5]^2) * (wb - q[1]) + q[5] * q[3] / k * (m$z - q[2])) / ((q[4] + q[3] / k) * q[6] - q[5]^2)
q0 <- c(mw, mz, suu, sxx, sxz, szz); m$xc <- xc(q0)
rcal <- function(y) mest(function(p) { x <- xc(p); X <- cbind(1, x, m$z); u <- res(y, drop(X %*% p[7:9]))
  cbind(k * (wb - p[1]), m$z - p[2], S - (k - 1) * p[3], k * (wb - p[1])^2 - (n - 1) / n * p[3] - nu / n * p[4],
    k * (wb - p[1]) * (m$z - p[2]) - nu / n * p[5], (m$z - p[2])^2 - (n - 1) / n * p[6], u * X) },
  c(q0, coef(glm(reformulate(c("xc", "z"), y), fam[[y]], m))), m$g)
out$rcal <- lapply(setNames(nm = c("count", "bin", "lin")), rcal)

## extended estimating equations -------------------------------------------------------------
co <- rd("costs.csv"); X <- with(co, cbind(1, x1, x2))
ee <- function(p) { xb <- drop(X %*% p[1:3]); la <- p[4]; mu <- (1 + la * xb)^(1 / la); V <- p[5] * mu^p[6]; r <- co$cost - mu
  cbind(r / V * mu^(1 - la) * X, r / V * (mu^(1 - la) * xb / la - mu * log(mu) / la), (r^2 - V) / V^2 * mu^p[6], (r^2 - V) / V * log(mu)) }
st <- c(.317, .258, .557, .7, .65, 1.4)
out$pglm <- list(plain = mest(ee, st, co$grp), weighted = mest(ee, st, co$grp, co$w))

## Poisson model with endogenous regressors: package gmm ----------------------------------------------
iv <- rd("ivpoisson_data.csv"); X <- with(iv, cbind(w, x1, x2, 1)); Z <- with(iv, cbind(x1, x2, 1, z1, z2))
# orthonormal instruments: the identity is then the first-step weight (Z'Z)^-1
Zo <- Z %*% solve(chol(crossprod(Z) / nrow(Z)))
mom <- list(additive = function(p, x) (iv$y - exp(drop(X %*% p))) * Zo, multiplicative = function(p, x) (iv$y * exp(-drop(X %*% p)) - 1) * Zo)
gm <- function(f, type) { t0 <- coef(glm(y ~ w + x1 + x2, poisson(), iv))[c(2:4, 1)]
  a <- gmm(f, x = Zo, t0 = t0, type = type, vcov = "MDS", wmatrix = "optimal", centeredVcov = FALSE, itermax = 200, crit = 1e-14, method = "BFGS", control = list(reltol = 1e-16, maxit = 1000))
  list(b = unname(coef(a)), se = unname(sqrt(diag(vcov(a)))), J = as.numeric(unclass(gmm::specTest(a)$test)[1])) }
out$ivpoisson <- lapply(mom, function(f) list(twostep = gm(f, "twoStep"), igmm = gm(f, "iterative")))
# the same with Gauss-Newton steps to rounding
gn <- function(f, W, p) { for (i in 1:200) { g <- colMeans(f(p)); D <- numDeriv::jacobian(function(q) colMeans(f(q)), p); s <- solve(t(D) %*% W %*% D, t(D) %*% W %*% g); p <- p - drop(s); if (max(abs(s)) < 1e-14) break }; p }
fine <- function(f, cluster = NULL, iterate = FALSE) { n <- nrow(iv); Sf <- function(p) if (is.null(cluster)) crossprod(f(p)) / n else crossprod(rowsum(f(p), cluster)) / n
  p <- gn(f, diag(5), coef(glm(y ~ w + x1 + x2, poisson(), iv))[c(2:4, 1)])
  for (i in 1:(if (iterate) 60 else 1)) { W <- solve(Sf(p)); q <- gn(f, W, p); e <- max(abs(q - p)); p <- q; if (e < 1e-11) break }
  g <- colMeans(f(p)); D <- numDeriv::jacobian(function(q) colMeans(f(q)), p); B <- solve(t(D) %*% W %*% D); S <- Sf(p)
  list(b = unname(p), se = sqrt(diag(B %*% t(D) %*% W %*% S %*% W %*% D %*% B / n)), J = n * drop(t(g) %*% W %*% g)) }
for (e in names(mom)) out$ivpoisson[[e]]$fine <- list(twostep = fine(mom[[e]]), igmm = fine(mom[[e]], iterate = TRUE), cluster = fine(mom[[e]], iv$clust))

## system of linear equations: package momentfit -----------------------------------------------------------
gs <- rd("gmm_system_data.csv")
sys <- function(vc, opt = list()) sysMomentModel(list(y1 ~ x1 + p, y2 ~ x2 + x1 + p), list(~ x1 + z1 + z2, ~ x2 + x1 + z2 + z3), vcov = vc, vcovOptions = opt, data = gs)
cs <- function(vc, type, opt = list(), sand = FALSE) { mod <- sys(vc, opt); a <- gmmFit(mod, type = type, initW = "tsls", itertol = 1e-14, itermaxit = 500)
  j <- momentfit::specTest(a)@test; c(tab(unlist(coef(a)), vcov(a, sandwich = sand)), J = as.numeric(unclass(j)[1])) }
m0 <- suppressMessages(gmmFit(sys("MDS"), type = "twostep", initW = "tsls"))
s3 <- systemfit(list(y1 ~ x1 + p, y2 ~ x2 + x1 + p), "3SLS", inst = list(~ x1 + z1 + z2, ~ x2 + x1 + z2 + z3), data = gs, method3sls = "GMM", methodResidCov = "noDfCor")
# two steps by hand: momentfit evaluates the weight again before the covariance
# and J; ours (Stata's) J and bread keep the weight that gave the estimates
Zs <- list(model.matrix(~ x1 + z1 + z2, gs), model.matrix(~ x2 + x1 + z2 + z3, gs)); Xs <- list(model.matrix(~ x1 + p, gs), model.matrix(~ x2 + x1 + p, gs))
bd <- function(A, B) rbind(cbind(A, matrix(0, nrow(A), ncol(B))), cbind(matrix(0, nrow(B), ncol(A)), B)); n <- nrow(gs)
G <- bd(crossprod(Zs[[1]], Xs[[1]]), crossprod(Zs[[2]], Xs[[2]])) / n; zy <- c(crossprod(Zs[[1]], gs$y1), crossprod(Zs[[2]], gs$y2)) / n
two <- function(cl) { W <- solve(bd(crossprod(Zs[[1]]), crossprod(Zs[[2]])) / n); st <- function(W) drop(solve(t(G) %*% W %*% G, t(G) %*% W %*% zy))
  S <- function(b) { g <- cbind(drop(gs$y1 - Xs[[1]] %*% b[1:3]) * Zs[[1]], drop(gs$y2 - Xs[[2]] %*% b[4:7]) * Zs[[2]]); crossprod(rowsum(g, cl)) / n }
  W <- solve(S(st(W))); b <- st(W); H <- solve(t(G) %*% W %*% G); A <- H %*% t(G) %*% W; r <- zy - drop(G %*% b)
  c(tab(b, A %*% S(b) %*% t(A) / n), J = n * drop(r %*% W %*% r)) }
out$gmm_system <- list(momentfit = list(b = unname(unlist(coef(m0)))), igmm = cs("MDS", "iter"), iid = tab(coef(s3), vcov(s3)), robust = two(1:n), cluster = two(gs$g))

## C statistics -----------------------------------------------------------------------------------------------
s <- rd("ivdiag_syn.csv")
Cst <- function(ends, inst, drop, vce) { X <- as.matrix(cbind(1, s[, c(ends, "x1", "x2")])); Zf <- as.matrix(cbind(1, s[, c("x1", "x2", inst)])); keep <- !(colnames(Zf) %in% drop)
  fit <- ivreg(reformulate(c(ends, "x1", "x2"), "y"), instruments = reformulate(c("x1", "x2", inst)), data = s); u <- residuals(fit); n <- nrow(s)
  S <- switch(vce, iid = mean(u^2) * crossprod(Zf), robust = crossprod(u * Zf), cluster = crossprod(rowsum(u * Zf, s$g)))
  J <- function(Z, S) { ZX <- crossprod(Z, X); Zy <- crossprod(Z, s$y); W <- solve(S); b <- solve(t(ZX) %*% W %*% ZX, t(ZX) %*% W %*% Zy); r <- Zy - ZX %*% b; drop(t(r) %*% W %*% r) }
  full <- J(Zf, S); red <- J(Zf[, keep], S[keep, keep]); df <- sum(!keep)
  c(list(C = full - red, p = pchisq(full - red, df, lower.tail = FALSE), J = full), if (vce == "iid") list(sargan = unname(summary(fit, diagnostics = TRUE)$diagnostics["Sargan", "statistic"]))) }
zz <- paste0("z", 1:4)
out$c_statistic <- list(iid_z4 = Cst("d1", zz, "z4", "iid"), rob_z4 = Cst("d1", zz, "z4", "robust"), cl_z3z4 = Cst("d1", zz, c("z3", "z4"), "cluster"),
  iid_x1 = Cst("d1", zz, "x1", "iid"), rob2_z4x1 = Cst(c("d1", "d2"), zz, c("z4", "x1"), "robust"))

# systemfit's nlsystemfit did not finish in ten minutes on this system; these are
# Gauss-Newton steps on the residuals whitened by the error covariance
## nonlinear seemingly unrelated regressions --------------------------------------------------------------------
lv <- rd("latent_models.csv"); N <- nrow(lv)
nl <- function(res, start, iterate, joint = TRUE) { # res(p): N x M residuals
  gnls <- function(p, W) { f <- function(q) as.vector(res(q) %*% t(chol(W))); for (i in 1:200) { J <- numDeriv::jacobian(f, p); st <- qr.solve(J, f(p)); p <- p - st; if (max(abs(st) / (abs(p) + 1e-2)) < 1e-11) break }; p }
  M <- ncol(res(start)); p <- gnls(start, diag(M)); if (!joint) p <- gnls(p, diag(1 / colMeans(res(p)^2)))
  if (joint) for (i in 1:(if (iterate) 60 else 1)) { W <- solve(crossprod(res(p)) / N); q <- gnls(p, W); e <- max(abs(q - p)); p <- q; if (e < 1e-11) break }
  Sg <- solve(W); L <- t(chol(W)); J <- numDeriv::jacobian(function(q) as.vector(res(q) %*% L), p)
  V <- solve(crossprod(J)); u <- as.vector(res(p) %*% L); id <- rep(seq_len(N), M); sc <- rowsum(J * u, id); kk <- length(p); cl <- rowsum(sc, lv$g); G <- nrow(cl)
  list(b = unname(p), se = sqrt(diag(V)), se_robust = sqrt(diag(V %*% crossprod(sc) %*% V)),
    se_cluster = sqrt(diag(V %*% crossprod(cl) %*% V) * G / (G - 1)), G = G, Sigma = Sg) }
r1 <- function(p) with(lv, cbind(k1 - exp(p[1] * x + p[2] * z + p[3]), k2 - exp(p[4] * x + p[5])))
r2 <- function(p) with(lv, cbind(cost - p[1] * exp(p[2] * x), visits - p[3] - p[2] * x))
s1 <- c(coef(glm(k1 ~ x + z, poisson(), lv))[c(2, 3, 1)], coef(glm(k2 ~ x, poisson(), lv))[2:1])
s2 <- c(mean(lv$cost), .1, mean(lv$visits))
out$nlsur <- list(exp = list(fgnls = nl(r1, s1, FALSE), ifgnls = nl(r1, s1, TRUE)), shared = list(fgnls = nl(r2, s2, FALSE), ifgnls = nl(r2, s2, TRUE)))
save_ref(out, "side_s3_moments_R.json")
