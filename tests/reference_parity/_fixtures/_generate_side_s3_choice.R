# R side of the discrete choice and latent variable models. Run from the
# repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_side_s3_choice.R
source("tests/reference_parity/_fixtures/_side_s3_ml.R")
suppressPackageStartupMessages({
  library(survival); library(VGAM); library(mlogit); library(gmnl); library(nnet); library(lavaan)
  library(lme4); library(pbivnorm); library(statmod); library(randtoolbox)
})
rd <- function(f) read.csv(file.path(fx, f))
tab <- function(b, V) list(b = unname(b), se = unname(sqrt(diag(V))))
out <- list(versions = ver("survival", "VGAM", "mlogit", "gmnl", "nnet", "lavaan", "lme4", "pbivnorm", "statmod", "randtoolbox"))

## rank-ordered logit: the partial likelihood of a stratified Cox model ----------
rk <- rd("b7_rank.csv")
cx <- function(y, ties) { d <- rk; d$tt <- d[[y]]; ev <- rep(1, nrow(d))
  if (y == "partial") { ev <- as.integer(d$tt > 0); d$tt[ev == 0] <- max(d$tt) + 1 }
  d$ev <- ev
  m <- coxph(Surv(tt, ev) ~ a + c + strata(id), d, ties = ties, control = coxph.control(eps = 1e-14, toler.chol = 1e-14, iter.max = 50))
  c(tab(coef(m), vcov(m)), ll = m$loglik[2], ll0 = m$loglik[1]) }
# rank 1 is the least liked: the best alternative "fails" first, so rank order is reversed time
rk$rank <- max(rk$rank) - rk$rank; rk$tied <- max(rk$tied) - rk$tied
rk$partial <- ifelse(rk$partial > 0, max(rk$partial) + 1 - rk$partial, 0)
out$rologit <- list(full = cx("rank", "breslow"), tied_efron = cx("tied", "efron"), tied_breslow = cx("tied", "breslow"),
  partial_efron = cx("partial", "efron"), partial_breslow = cx("partial", "breslow"))

## stereotype logit ------------------------------------------------------------------
w <- rd("b7_discrete.csv"); XX <- model.matrix(~ x1 + x2 + b, w); X3 <- XX[, -1]
rr <- rrvglm(factor(y) ~ x1 + x2 + b, multinomial(refLevel = 1), w, Rank = 1, Index.corner = 3, trace = FALSE, epsilon = 1e-13, maxit = 200)
sl <- function(p) { bx <- drop(X3 %*% p[1:3]); eta <- cbind(0, 0, 0, 0)[rep(1, nrow(w)), ]
  # Stata's parametrisation: base is the last outcome, phi1 = 1 for the first
  phi <- c(1, p[4:5], 0); th <- c(p[6:8], 0)
  eta <- sapply(1:4, function(j) th[j] - phi[j] * bx)
  eta[cbind(seq_along(w$y), w$y)] - log(rowSums(exp(eta))) }
s0 <- optim(c(-.5, 0, .1, 1, 1, 0, 0, 0), function(p) sum(sl(p)), method = "BFGS", control = list(fnscale = -1, maxit = 1000, reltol = 1e-15))$par
out$slogit <- c(ml_ref(sl, s0, w$g, hd = 0.1), pkg_ll = as.numeric(logLik(rr)))
B <- rbind(0, t(coef(rr, matrix = TRUE))[, -1])                # slopes relative to outcome 1
out$slogit$pkg_slopes <- unname(sweep(B, 2, B[4, ]))[1:3, ]    # relative to outcome 4
rr2 <- rrvglm(factor(y) ~ x1 + x2 + b, multinomial(refLevel = 1), w, Rank = 2, trace = FALSE, epsilon = 1e-13, maxit = 200)
out$slogit$rank2_ll <- as.numeric(logLik(rr2)); B <- rbind(0, t(coef(rr2, matrix = TRUE))[, -1])
out$slogit$rank2_slopes <- unname(sweep(B, 2, B[4, ]))[1:3, ]

## mlogit tests ------------------------------------------------------------------------
mn <- function(f, d = w) multinom(f, d, trace = FALSE, reltol = 1e-15, abstol = 1e-15, maxit = 1000)
w$y <- factor(w$y); full <- mn(y ~ x1 + x2 + b)
# multinom's Hessian is analytic; one Newton step removes its stopping error
vg <- vglm(y ~ x1 + x2 + b, multinomial(refLevel = 1), w, epsilon = 1e-14, maxit = 100)
bb <- matrix(coef(vg), 3); V <- vcov(vg); at <- function(j, k) (k - 1) * 3 + j
wald <- function(R) { d <- R %*% coef(vg); drop(t(d) %*% solve(R %*% V %*% t(R)) %*% d) }
Rm <- function(rows) t(sapply(rows, function(r) { v <- numeric(12); v[r[1]] <- 1; if (length(r) > 1) v[r[2]] <- -1; v }))
W1 <- sapply(2:4, function(k) wald(Rm(lapply(1:3, function(j) at(j, k)))))
l1 <- as.numeric(logLik(vg))
L1 <- sapply(c("x1", "x2", "b"), function(v) 2 * (l1 - as.numeric(logLik(vglm(reformulate(setdiff(c("x1", "x2", "b"), v), "y"),
  multinomial(refLevel = 1), w, epsilon = 1e-14, maxit = 100)))))
pairs <- combn(4, 2)
CW <- apply(pairs, 2, function(p) wald(Rm(lapply(2:4, function(k) if (p[1] == 1) at(p[2] - 1, k) else c(at(p[1] - 1, k), at(p[2] - 1, k))))))
# merging two outcomes: the binary logit between them, likelihood ratio
CL <- apply(pairs, 2, function(p) { d <- subset(w, y %in% p); y <- as.integer(d$y == p[2])
  X <- cbind(XX); eta <- cbind(0, X %*% t(bb)); r <- w$y %in% p
  # restricted: all slopes of the two outcomes equal, only their constants differ
  f <- function(q) { B <- rbind(0, matrix(q[1:8], 2)); e <- XX %*% t(B)[, c(1, 2, 2 + 1)]; e }
  cl <- lapply(1:4, function(k) if (k == 1) diag(3) else { K <- diag(3)
    if (p[1] == 1) K[, -(p[2] - 1), drop = FALSE] else { K[, p[1] - 1] <- K[, p[1] - 1] + K[, p[2] - 1]; K[, -(p[2] - 1), drop = FALSE] } })
  names(cl) <- c("(Intercept)", "x1", "x2", "b")
  2 * (l1 - as.numeric(logLik(vglm(y ~ x1 + x2 + b, multinomial(refLevel = 1), w, constraints = cl, epsilon = 1e-14, maxit = 100)))) })
wl <- mlogit.data(w, choice = "y", shape = "wide")
mf <- mlogit(y ~ 0 | x1 + x2 + b, wl, reflevel = "1", tol = 1e-13, ftol = 1e-15, steptol = 1e-15)
hm <- lapply(2:4, function(j) { k <- as.character(setdiff(1:4, j))
  h <- hmftest(mf, mlogit(y ~ 0 | x1 + x2 + b, wl, reflevel = "1", alt.subset = k, tol = 1e-13, ftol = 1e-15, steptol = 1e-15)); c(h$statistic[[1]], h$parameter[[1]], h$p.value[[1]]) })
# the same statistic from Newton steps with the closed-form information: the
# difference of the two variances is nearly singular and magnifies the
# stopping errors of mlogit and vglm (7e-6 and 4e-6 relative for outcome 2)
newton <- function(keep, p) { r <- w$y %in% keep; X <- XX[r, ]; Y <- sapply(keep[-1], function(j) w$y[r] == j); m <- ncol(Y)
  for (i in 1:20) { e <- exp(X %*% matrix(p, ncol = m)); P <- e / (1 + rowSums(e)); g <- as.vector(crossprod(X, Y - P))
    I <- do.call(rbind, lapply(1:m, function(a) do.call(cbind, lapply(1:m, function(b) crossprod(X, X * (P[, a] * ((a == b) - P[, b])))))))
    p <- p + solve(I, g) }
  list(b = p, V = solve(I)) }
f0 <- newton(1:4, as.numeric(t(bb)))
hv <- sapply(2:4, function(j) { i <- as.vector(outer(1:4, (setdiff(2:4, j) - 2) * 4, "+")); r <- newton(setdiff(1:4, j), f0$b[i])
  u <- r$b - f0$b[i]; drop(u %*% solve(r$V - f0$V[i, i]) %*% u) })
out$mlogtest <- list(hausman = hv, wald = W1, lr = unname(L1), combine = CW, lrcombine = CL, hmf = hm)

## mixed logit on the same Halton points ---------------------------------------------------
mx <- rd("b7_mixed.csv"); R <- 40; N <- length(unique(mx$pid))
mx$choice <- as.logical(mx$choice)
U <- randtoolbox::halton(N * R + 15, 2)[-(1:15), ]; Z <- qnorm(U)
A <- lapply(c("c", "a", "b"), function(v) matrix(mx[[v]], ncol = 3, byrow = TRUE)); names(A) <- c("c", "a", "b")
ch <- max.col(matrix(mx$choice, ncol = 3, byrow = TRUE)); pid <- mx$pid[seq(1, nrow(mx), 3)]
za <- matrix(Z[, 1], N, R, byrow = TRUE); zb <- matrix(Z[, 2], N, R, byrow = TRUE)
mix <- function(p) { P <- matrix(1, N, R); lp <- matrix(0, N, R)
  for (r in 1:R) { ba <- (p[2] + p[4] * za[, r])[pid]; bb <- (p[3] + p[5] * zb[, r])[pid]
    e <- p[1] * A$c + ba * A$a + bb * A$b; lp[, r] <- rowsum(e[cbind(seq_along(ch), ch)] - log(rowSums(exp(e))), pid) }
  m <- apply(lp, 1, max); m + log(rowMeans(exp(lp - m))) }
fit <- function(...) suppressMessages(gmnl(choice ~ c + a + b | 0, mlogit.data(mx, choice = "choice", shape = "long", alt.var = "alt", chid.var = "case", id.var = "pid"),
  model = "mixl", ranp = c(a = "n", b = "n"), R = R, panel = TRUE, haltons = NA, reltol = 1e-15, tol = 1e-12, ...))
gm <- fit(); gm <- fit(start = coef(gm)); gm <- fit(start = coef(gm))
cf <- coef(gm)
out$mixlogit <- list(pkg = list(names = names(cf), b = unname(cf), se = unname(sqrt(diag(vcov(gm)))), ll = as.numeric(logLik(gm))),
  ml = ml_ref(mix, cf))

## multinomial probit ----------------------------------------------------------------------------
# independent errors: Pr(j) = E prod Phi(eta_j - eta_k + e), 64 Gauss-Hermite points as Stata's mprobit
gh <- gauss.quad.prob(64, "normal"); yn <- as.integer(w$y)
others <- t(sapply(yn, function(j) setdiff(1:4, j))); rows <- seq_along(yn)
mp <- function(p) { eta <- cbind(0, XX %*% matrix(p, 4)); own <- eta[cbind(rows, yn)]
  q <- 1; for (k in 1:3) q <- q * pnorm(outer(own - eta[cbind(rows, others[, k])], gh$nodes, "+"))
  log(drop(q %*% gh$weights)) }
mps <- function(p) { eta <- cbind(0, XX %*% matrix(p, 4)); own <- eta[cbind(rows, yn)]
  a <- lapply(1:3, function(k) outer(own - eta[cbind(rows, others[, k])], gh$nodes, "+")); q <- lapply(a, pnorm); P <- drop((q[[1]] * q[[2]] * q[[3]]) %*% gh$weights)
  D <- matrix(0, nrow(w), 4); for (k in 1:3) { d <- drop((dnorm(a[[k]]) * q[[k %% 3 + 1]] * q[[(k + 1) %% 3 + 1]]) %*% gh$weights) / P
    D[cbind(rows, yn)] <- D[cbind(rows, yn)] + d; D[cbind(rows, others[, k])] <- -d }
  cbind(D[, 2] * XX, D[, 3] * XX, D[, 4] * XX) }
s0 <- as.numeric(t(coef(full))) * 0.7
s0 <- optim(s0, function(p) sum(mp(p)), method = "BFGS", control = list(fnscale = -1, maxit = 500, reltol = 1e-14))$par
out$mprobit <- list(independent = ml_ref(mp, s0, w$g, score = mps))
# three alternatives, free covariance: bivariate normal probabilities of pbivnorm
mu <- function(p) { e <- p[1] * A$a + p[2] * A$b + p[3] * A$c; cbind(e[, 1], e[, 2] + p[4], e[, 3] + p[5]) }
mu3 <- function(p) { e <- mu(p); L <- rbind(c(sqrt(2), 0), c(p[7], exp(p[6]))); S <- L %*% t(L)  # errors less that of alternative 1
  D <- list(rbind(c(1, 0), c(0, 1)), rbind(c(-1, 0), c(-1, 1)), rbind(c(0, -1), c(1, -1))); o <- list(c(2, 3), c(1, 3), c(1, 2)); l <- numeric(length(ch))
  for (j in 1:3) { r <- ch == j; Q <- D[[j]] %*% S %*% t(D[[j]]); s <- sqrt(diag(Q))
    l[r] <- log(pbivnorm((e[r, j] - e[r, o[[j]][1]]) / s[1], (e[r, j] - e[r, o[[j]][2]]) / s[2], rep(Q[1, 2] / prod(s), sum(r)))) }
  l }
s0 <- optim(c(.6, .9, -.3, 0, 0, .3, .5), function(p) sum(mu3(p)), method = "BFGS", control = list(fnscale = -1, maxit = 500, reltol = 1e-14))$par
out$mprobit$unstructured <- ml_ref(mu3, s0, pid, hd = 0.05)

## latent variables ---------------------------------------------------------------------------------
lv <- rd("latent_models.csv")
sm <- sem("L =~ y1 + y2 + y4\nL ~ x + z\ny2 ~ w", lv, meanstructure = TRUE, fixed.x = TRUE, conditional.x = TRUE, information = "observed",
  observed.information = "hessian", control = list(rel.tol = 1e-14), optim.force.converged = TRUE)
sr <- update(sm, estimator = "MLR", information = c("observed", "observed"))
pe <- parameterEstimates(sm)
out$gsem <- list(sem = list(names = paste0(pe$lhs, pe$op, pe$rhs), b = pe$est, se = pe$se, ll = as.numeric(logLik(sm)), se_robust = parameterEstimates(sr)$se))
# the same normal likelihood by Newton steps: lavaan stops 2e-6 standard errors short.
# order: loadings of y2, y4; L on x, z; y2 on w; variances of y1, y2, y4, L; the three constants
nr <- function(p) { la <- c(1, p[1:2]); mu <- outer(p[3] * lv$x + p[4] * lv$z, la) + rep(p[10:12], each = nrow(lv)); mu[, 2] <- mu[, 2] + p[5] * lv$w
  mvtnorm::dmvnorm(as.matrix(lv[, c("y1", "y2", "y4")]) - mu, sigma = p[9] * tcrossprod(la) + diag(p[6:8]), log = TRUE) }
out$gsem$sem_ml <- ml_ref(nr, pe$est[match(c("L=~y2", "L=~y4", "L~x", "L~z", "y2~w", "y1~~y1", "y2~~y2", "y4~~y4", "L~~L", "y1~1", "y2~1", "y4~1"), paste0(pe$lhs, pe$op, pe$rhs))], lv$g)
gl <- function(f, fam, y, x) { m <- glmer(f, lv, family = fam, nAGQ = 25, control = glmerControl(optimizer = "bobyqa", tolPwrss = 1e-13, optCtrl = list(rhoend = 1e-9)))
  q <- gauss.quad.prob(150, "normal"); X <- cbind(1, lv[[x]]); y <- lv[[y]]
  ll <- function(p) { e <- drop(X %*% p[1:2]); s <- sqrt(p[3])
    L <- sapply(q$nodes, function(z) rowsum(if (identical(fam, poisson)) dpois(y, exp(e + s * z), log = TRUE) else plogis((2 * y - 1) * (e + s * z), log.p = TRUE), lv$id))
    k <- apply(L, 1, max); k + log(drop(exp(L - k) %*% q$weights)) }
  c(ml_ref(ll, c(fixef(m), unlist(VarCorr(m))), rowsum(lv$g, lv$id) / rowsum(rep(1, nrow(lv)), lv$id)), list(pkg = list(b = unname(c(fixef(m), unlist(VarCorr(m)))), se = unname(sqrt(diag(as.matrix(vcov(m)))))))) }
out$gsem$poisson <- gl(c1 ~ x + (1 | id), poisson, "c1", "x"); out$gsem$logit <- gl(b1 ~ z + (1 | id), binomial, "b1", "z")

## covariate measured with error ------------------------------------------------------------------------
me <- rd("mismeasured.csv")
sm <- sem("X =~ 1*w1 + 1*w2 + 1*w3\nlin ~ b*X + z\nX ~ z\nw1 ~~ v*w1\nw2 ~~ v*w2\nw3 ~~ v*w3\nw1 + w2 + w3 ~ 0*1\nX ~ 1", me, meanstructure = TRUE,
  fixed.x = TRUE, missing = "ml", information = "observed", observed.information = "hessian", control = list(rel.tol = 1e-14), optim.force.converged = TRUE)
pe <- parameterEstimates(sm)
out$cme <- list(gaussian = list(names = paste0(pe$lhs, pe$op, pe$rhs), b = pe$est, se = pe$se, ll = as.numeric(logLik(sm)),
  se_robust = parameterEstimates(update(sm, estimator = "MLR", information = c("observed", "observed")))$se))
q <- gauss.quad.prob(60, "normal"); Wm <- as.matrix(me[, c("w1", "w2", "w3")]); wk <- rowSums(!is.na(Wm)); wb <- rowMeans(Wm, na.rm = TRUE); wss <- rowSums((Wm - wb)^2, na.rm = TRUE)
# latent X given its measurements is normal: integrate the outcome over that
cm <- function(y, dens, k) function(p) { g <- p[4] + p[5] * me$z; vx <- p[6]; ve <- p[7]; v <- 1 / (1 / vx + wk / ve); m <- v * (g / vx + wk * wb / ve)
  lw <- -(wk - 1) / 2 * log(2 * pi * ve) - log(wk) / 2 - wss / (2 * ve) + dnorm(wb, g, sqrt(vx + ve / wk), log = TRUE)
  P <- 0; for (i in seq_along(q$nodes)) P <- P + q$weights[i] * dens(me[[y]], p[1] + p[2] * me$z + p[3] * (m + sqrt(v) * q$nodes[i]), p[-(1:7)])
  lw + log(P) }
st <- c(coef(lm(wb ~ z, me)), .3, .15)
one <- function(y, fam, dens, extra = NULL) { b <- coef(glm(reformulate(c("z", "wb"), y), fam, transform(me, wb = wb))); f <- cm(y, dens)
  s0 <- optim(c(b, st, extra), function(p) { v <- suppressWarnings(sum(f(p))); if (is.finite(v)) v else -1e10 }, method = "BFGS", control = list(fnscale = -1, maxit = 500, reltol = 1e-14))$par
  ml_ref(f, s0, me$g) }
out$cme$poisson <- one("count", poisson(), function(y, e, a) dpois(y, exp(e)))
out$cme$logit <- one("bin", binomial(), function(y, e, a) plogis((2 * y - 1) * e))
out$cme$gamma <- one("pos", Gamma("log"), function(y, e, a) dgamma(y, shape = exp(-2 * a), scale = exp(e + 2 * a)), -.5)
save_ref(out, "side_s3_choice_R.json")
