# R side of the balance tables, Mantel-Haenszel bounds, markups and the
# plug-in lasso. Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_side_s3_design.R
source("tests/reference_parity/_fixtures/_side_s3_ml.R")
suppressPackageStartupMessages({ library(cobalt); library(CBPS); library(sensitivity2x2xk); library(glmnet); library(hdm); library(nnet); library(prodest) })
rd <- function(f) read.csv(file.path(fx, f))
out <- list(versions = ver("cobalt", "CBPS", "sensitivity2x2xk", "glmnet", "hdm", "nnet", "prodest"))
b <- rd("te_balance_data.csv"); X <- as.matrix(b[, c("x1", "x2", "x3")])

## matched sets -------------------------------------------------------------------
dx <- col_w_smd(X, b$d, s.d.denom = "pooled", bin.vars = rep(FALSE, 3), std = TRUE); sdp <- col_w_smd(X, b$d, std = FALSE, bin.vars = rep(FALSE, 3)) / dx
m <- b[!is.na(b$mset), ]; nt <- tapply(m$d, m$mset, sum); nc <- tapply(1 - m$d, m$mset, sum); ok <- nt > 0 & nc > 0
within <- sapply(c("x1", "x2", "x3"), function(v) { t <- tapply(m[[v]] * m$d, m$mset, sum) / nt - tapply(m[[v]] * (1 - m$d), m$mset, sum) / nc; t[ok] })
wt <- list(equal = rep(1, sum(ok)), treated = nt[ok], control = nc[ok], precision = (nt * nc / (nt + nc))[ok])
out$sets <- list(dx = unname(dx), sd = unname(sdp), diff = lapply(wt, function(w) unname(colSums(within * as.vector(w)) / sum(w))),
  # least squares with set effects is the precision-weighted average
  lm = unname(sapply(c("x1", "x2", "x3"), function(v) coef(lm(reformulate(c("d", "factor(mset)"), v), m))[["d"]])))

## inverse probability weights --------------------------------------------------------
bal <- function(g, w, lev) { keep <- g %in% c(lev, 0); A <- X[keep, ]; t <- as.integer(g[keep] == lev); wk <- w[keep]
  one <- rep(1, nrow(A)); f <- rep(FALSE, 3); u <- col_w_sd(A[t == 1, ], bin.vars = f)^2; v <- col_w_sd(A[t == 0, ], bin.vars = f)^2
  # Stata's weighted variance: weights that add up to N over all rows, divisor n_g - 1
  wn <- w * length(w) / sum(w); vs <- function(k) { r <- g == k; q <- wn[r]; mu <- col_w_mean(X[r, ], q); colSums(q * sweep(X[r, ], 2, mu)^2) / (sum(q) - 1) }
  d <- col_w_smd(A, t, wk, std = FALSE, bin.vars = f)
  list(raw = unname(col_w_smd(A, t, std = TRUE, s.d.denom = "pooled", bin.vars = f)), vr = unname(u / v), diff = unname(d),
    smd = unname(d / sqrt((vs(lev) + vs(0)) / 2)), vrw = unname(vs(lev) / vs(0)), cobalt_vrw = unname(col_w_vr(A, t, wk, bin.vars = f))) }
Xc <- cbind(1, X)
cue <- function(link, att, start) { obj <- function(p) { e <- drop(Xc %*% p); pr <- if (link == "logit") plogis(e) else pnorm(e); phi <- if (link == "logit") pr * (1 - pr) else dnorm(e)
    r <- phi / (pr * (1 - pr)); s <- (b$d - pr) * r; h <- if (att) (b$d - pr) / (1 - pr) else (b$d - pr) / (pr * (1 - pr)); k <- if (att) 1 / (1 - pr) else 1 / (pr * (1 - pr)); v <- pr * (1 - pr)
    g <- c(colSums(s * Xc), colSums(h * Xc)); cr <- function(a) crossprod(Xc, a * Xc)
    S <- rbind(cbind(cr(r^2 * v), cr(r * k * v)), cbind(cr(r * k * v), cr(k^2 * v))); tryCatch(drop(g %*% solve(S, g)), error = function(e) 1e10) }
  p <- start; for (i in 1:4) p <- optim(p, obj, method = "BFGS", control = list(reltol = 1e-15, maxit = 1000, ndeps = rep(1e-5, 4)))$par
  list(chi2 = obj(p), p = pchisq(obj(p), 4, lower.tail = FALSE)) }
out$ipw <- list()
for (l in c("logit", "probit")) { f <- glm(d ~ x1 + x2 + x3, binomial(l), b, control = glm.control(epsilon = 1e-15, maxit = 100)); p <- fitted(f)
  for (e in c("ATE", "ATT")) { w <- if (e == "ATE") ifelse(b$d == 1, 1 / p, 1 / (1 - p)) else ifelse(b$d == 1, 1, p / (1 - p))
    out$ipw[[paste(l, e, sep = "_")]] <- c(bal(b$d, w, 1), cue(l, e == "ATT", coef(f))) } }
mn <- VGAM::vglm(factor(m) ~ x1 + x2 + x3, VGAM::multinomial(refLevel = 1), b, epsilon = 1e-15, maxit = 100); P <- VGAM::fitted(mn); w <- 1 / P[cbind(1:nrow(b), b$m + 1)]
out$ipw$multi <- list(bal(b$m, w, 1), bal(b$m, w, 2))
out$ipw$cbps <- CBPS(d ~ x1 + x2 + x3, b, ATT = 0, twostep = FALSE, method = "over")$J * nrow(b)

## Mantel-Haenszel bounds ------------------------------------------------------------------
mh <- rd("mhbounds_data.csv"); G <- c(1, 1.25, 1.5, 2, 3)
bound <- function(d, strat) { tb <- table(factor(1 - d$d, 0:1), factor(1 - d$y, 0:1), strat); tb <- array(tb, dim(tb))
  sw <- tb[2:1, , , drop = FALSE]  # rows exchanged: the bound from the other side
  t(sapply(G, function(g) { a <- mhLS(tb, g, correction = FALSE); z <- mhLS(sw, g, correction = FALSE); n1 <- sum(tb[, 1, ]); lo <- n1 - z$Expectation
    q <- c((abs(a$A - a$Expectation) - .5) / sqrt(a$Variance), (abs(a$A - lo) - .5) / sqrt(z$Variance)); c(g, q, pnorm(q, lower.tail = FALSE), a$Expectation, lo) })) }
r <- subset(mh, sup == 1 & !is.na(y)); pr <- rd("mhbounds_pairs.csv")
out$mh <- list(strata = bound(r, r$s), pooled = bound(r, rep(1, nrow(r))), pairs = bound(pr, pr$pair),
  corrected = sapply(G, function(g) mhLS(array(table(factor(1 - r$d, 0:1), factor(1 - r$y, 0:1), r$s), c(2, 2, length(unique(r$s)))), g, correction = TRUE)$pval))

## markup ---------------------------------------------------------------------------------------
q <- rd("prodest_panel.csv"); q <- q[order(q$id, q$year), ]
s1 <- lm(y ~ l + poly(k, m, degree = 3, raw = TRUE), q); q$eta <- residuals(s1); th <- coef(s1)[["l"]]
q$mu <- th * exp(q$y - q$eta - q$l); q$mu0 <- th * exp(q$y - q$l)
out$markup <- list(theta = th, id = q$id, year = q$year, mu = q$mu, mu0 = q$mu0)

## lasso at the plug-in penalty -------------------------------------------------------------------
lasso <- function(d, z, homo) { x <- as.matrix(d[grep("^x", names(d))]); Z <- as.matrix(d[z]); n <- nrow(x); p <- ncol(x); y <- d$y
  part <- function(v) residuals(lm(v ~ ., data.frame(Z, one = 1)[, seq_along(z), drop = FALSE]))
  if (!length(z)) part <- function(v) if (is.matrix(v)) scale(v, scale = FALSE) else v - mean(v)
  sdx <- apply(x, 2, function(v) sqrt(mean((v - mean(v))^2))); xs <- scale(x, scale = sdx); xp <- part(xs); yp <- part(y)
  lam0 <- 1.1 / sqrt(n) * qnorm(1 - 0.1 / log(max(n, p)) / (2 * p)); unit <- rep((p + length(z)) / p, p)  # glmnet's rescaling of penalty.factor over all columns
  fit <- function(lam, psi) { pf <- lam * psi; b <- as.numeric(coef(glmnet(xp, yp, lambda = mean(pf), penalty.factor = pf, standardize = FALSE, intercept = FALSE, thresh = 1e-30, maxit = 1e7), exact = FALSE))[-1]; b }
  top <- order(-abs(crossprod(xs, y - mean(y))))[1:5]; u <- residuals(lm(y ~ xs[, top])); s <- 5; old <- NULL; lam <- lam0; psi <- unit
  for (i in 1:50) { dof <- sqrt(n / (n - s)); if (homo) lam <- lam0 * sqrt(mean(u^2)) * dof else psi <- sqrt(colMeans(xs^2 * u^2)) * dof
    b <- fit(lam, psi); sup <- which(b != 0); if (identical(sup, old)) break; old <- sup
    u <- if (length(sup)) residuals(lm(yp ~ xp[, sup] - 1)) else yp; s <- length(sup) + length(z) }
  list(lambda = lam, x = names(d)[grep("^x", names(d))][sup], b = b[sup] / sdx[sup]) }
out$lasso <- list()
for (g in c("a", "b", "c")) { d <- rd(sprintf("stata_lasso_%s.csv", g)); z <- grep("^z", names(d), value = TRUE)
  out$lasso[[g]] <- list(robust = lasso(d, z, FALSE), iid = lasso(d, z, TRUE)); x <- as.matrix(d[grep("^x", names(d))]); n <- nrow(x); p <- ncol(x)
  out$lasso[[g]]$hdm_lambda <- rlasso(x, d$y, post = FALSE, penalty = list(homoscedastic = FALSE, X.dependent.lambda = FALSE, c = 1.1, gamma = .1 / log(max(n, p))))$lambda0 / (2 * n)
  if (!length(z)) { gr <- glmnet(x, d$y, lambda = c(.8, .4, .2, .1, .05), thresh = 1e-30, maxit = 1e7); ft <- predict(gr, x)
    out$lasso[[g]]$path <- list(lambda = gr$lambda, b = unname(as.matrix(coef(gr))), df = gr$df,
      bic = unname(apply(ft, 2, function(f) n * (log(2 * pi * mean((d$y - f)^2)) + 1)) + (gr$df + 1) * log(n))) } }
save_ref(out, "side_s3_design_R.json")
