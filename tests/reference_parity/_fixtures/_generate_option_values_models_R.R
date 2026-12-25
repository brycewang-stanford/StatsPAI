# Regression models: option values no earlier comparison used (2026-12-25).
#   Rscript tests/reference_parity/_fixtures/_generate_option_values_models_R.R
# stats, mgcv, fixest, robustbase, interflex and base-R algebra.
suppressPackageStartupMessages({library(mgcv); library(fixest); library(robustbase)
  library(interflex); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
out <- list()
d <- read.csv(file.path(fx, "option_gaps_ldv.csv"))
d$gy <- exp(d$yc / 4)
d$wy <- d$yc + 2 * sin(2 * d$x1); d$wb <- as.integer(d$wy > 1); d$wg <- exp(d$wy / 4)
tab <- function(b, V) list(term = names(b), b = unname(b), se = unname(sqrt(diag(as.matrix(V)))))

## ---- quasi-likelihood: a variance function with every link
loglog <- structure(list(linkfun = function(mu) -log(-log(mu)), linkinv = function(eta) exp(-exp(-eta)),
  mu.eta = function(eta) exp(-eta - exp(-eta)), valideta = function(eta) TRUE, name = "loglog"), class = "link-glm")
tight <- glm.control(epsilon = 1e-15, maxit = 500)
links <- list(cauchit = "cauchit", cloglog = "cloglog", probit = "probit", logit = "logit", loglog = loglog)
for (l in names(links)) {
  k <- links[[l]]; fam <- if (is.character(k)) eval(bquote(quasi(link = .(k), variance = "mu(1-mu)"))) else quasi(link = k, variance = "mu(1-mu)")
  m <- glm(prop ~ x1 + x2, family = fam, data = d, control = tight); out$quasi[[l]] <- tab(coef(m), vcov(m))
}
for (l in c("sqrt", "inverse", "log", "identity", "1/mu^2")) {
  m <- glm(gy ~ x1 + x2, family = eval(bquote(quasi(link = .(l), variance = "mu"))), data = d, control = tight,
           start = if (l == "identity") c(1.3, 0, 0) else NULL)
  out$quasi[[l]] <- tab(coef(m), vcov(m))
}
m <- glm(gy ~ x1 + x2, family = quasi(link = power(0.3), variance = "mu"), data = d, control = tight)
out$quasi$power <- tab(coef(m), vcov(m))

## ---- additive models: links mgcv has no derivatives for, basis dimensions
ctl <- gam.control(epsilon = 1e-13, newton = list(conv.tol = 1e-11, maxNstep = 5, maxSstep = 2, maxHalf = 30, use.svd = FALSE))
gam_tab <- function(g) list(converged = g$outer.info$conv, grad = max(abs(g$outer.info$grad)), coef = coef(g)[["x2"]], edf = sum(g$edf), dev = deviance(g))
fb <- binomial(link = loglog)            # h(mu) = -log(-log(mu)) and its derivatives
fb$d2link <- function(mu) { L <- log(mu); (1 + L) / (mu^2 * L^2) }
fb$d3link <- function(mu) { L <- log(mu); -(2 * L^2 + 3 * L + 2) / (mu^3 * L^3) }
fb$d4link <- function(mu) { L <- log(mu); (6 * L^3 + 11 * L^2 + 12 * L + 6) / (mu^4 * L^4) }
stopifnot(all.equal(numDeriv::grad(function(m) -1 / (m * log(m)), 0.3), fb$d2link(0.3), tolerance = 1e-7),
          all.equal(numDeriv::grad(fb$d2link, 0.3), fb$d3link(0.3), tolerance = 1e-7),
          all.equal(numDeriv::grad(fb$d3link, 0.3), fb$d4link(0.3), tolerance = 1e-7))
out$gam$loglog <- gam_tab(gam(wb ~ s(x1, k = 8, bs = "ps") + x2, data = d, family = fb, method = "REML", control = ctl))
p <- 0.3; fg <- Gamma(link = power(p))
fg$d2link <- function(mu) p * (p - 1) * mu^(p - 2)
fg$d3link <- function(mu) p * (p - 1) * (p - 2) * mu^(p - 3)
fg$d4link <- function(mu) p * (p - 1) * (p - 2) * (p - 3) * mu^(p - 4)
out$gam$power <- gam_tab(gam(wg ~ s(x1, k = 8, bs = "ps") + x2, data = d, family = fg, method = "REML", control = ctl))
for (k in c(5, 10, 20))
  out$gam[[paste0("k", k)]] <- gam_tab(eval(bquote(gam(wy ~ s(x1, k = .(k), bs = "ps") + x2, data = d, method = "REML", control = ctl))))

## ---- smoothed information criteria (lm, AIC, BIC)
forms <- list(yc ~ x1, yc ~ x1 + x2, yc ~ x1 + x2 + z, yc ~ x2 + z)
fits <- lapply(forms, lm, data = d)
for (k in c("AIC", "BIC")) {
  v <- sapply(fits, get(k)); w <- exp(-(v - min(v)) / 2); out$average[[k]] <- list(weights = w / sum(w))
  b <- c(Intercept = 0, x1 = 0, x2 = 0, z = 0)
  for (i in 1:4) { cf <- coef(fits[[i]]); names(cf)[1] <- "Intercept"; b[names(cf)] <- b[names(cf)] + out$average[[k]]$weights[i] * cf }
  out$average[[k]]$coef <- as.list(b)
}

## ---- HC2 and HC3 by definition, on the reduced regressions
hc <- function(X, y, type) {
  XX <- solve(crossprod(X)); u <- as.vector(y - X %*% (XX %*% crossprod(X, y))); h <- rowSums((X %*% XX) * X)
  s <- if (type == "hc2") u / sqrt(1 - h) else u / (1 - h); XX %*% crossprod(X * s) %*% XX
}
## b1 + b2 = 1: regress y - x2 on x1 - x2, z and a constant
X <- cbind(x1 = d$x1 - d$x2, z = d$z, cons = 1); y <- d$yc - d$x2
A <- rbind(c(1, 0, 0), c(-1, 0, 0), c(0, 1, 0), c(0, 0, 1))      # x1, x2, z, constant
g <- solve(crossprod(X), crossprod(X, y))
for (t in c("hc2", "hc3")) out$constrained[[t]] <- list(b = as.vector(A %*% g + c(0, 1, 0, 0)),
  se = sqrt(diag(A %*% hc(X, y, t) %*% t(A))))
## threshold regression: least squares split at the best sample value of z
q <- sort(d$z); n <- length(q); cand <- q[seq(floor(0.1 * n), n - floor(0.1 * n))]
D0 <- function(c0) { a <- d$z > c0; cbind(!a, d$x1 * !a, a, d$x1 * a) }
rss <- sapply(cand, function(c0) sum(lm.fit(D0(c0), d$yb)$residuals^2))
c0 <- cand[which.min(rss)]; X <- D0(c0)
out$threshold <- list(at = c0, b = unname(lm.fit(X, d$yb)$coefficients))
for (t in c("hc2", "hc3")) out$threshold[[t]] <- unname(sqrt(diag(hc(X, d$yb, t))))

## ---- binning estimator: other bins
q <- read.csv(file.path(fx, "option_gaps_panel_ifx.csv")); grDevices::pdf(NULL)
bins <- function(...) { r <- interflex(estimator = "binning", data = q, Y = "y2", D = "d2", X = "x", Z = "z",
  treat.type = "discrete", vcov.type = "robust", vartype = "delta", figure = FALSE, ...)
  list(est = unname(as.matrix(r$est.bin[[1]]))[, 1:3], wald = r$tests$p.wald) }
out$interflex$nbins4 <- bins(nbins = 4); out$interflex$nbins2 <- bins(nbins = 2)
out$interflex$cutoffs <- bins(cutoffs = c(-0.5, 0.25, 1))

## Wald and LR tests of the linear interaction, covariates moderated or not.
## The package reports three decimals: refit its own two formulas (kept in
## $tests) and require that they round to what it printed.
for (full in c(FALSE, TRUE)) {
  r <- suppressMessages(interflex(estimator = "binning", data = q, Y = "y2", D = "d2", X = "x", Z = "z", nbins = 4,
    treat.type = "discrete", vcov.type = "robust", vartype = "delta", figure = FALSE, full.moderate = full))
  b4 <- as.integer(cut(q$x, quantile(q$x, 0:4 / 4), include.lowest = TRUE)); w <- q
  w$D.Group.2 <- w$d2; w$DX.Group.2 <- w$d2 * w$x; w$z.X <- w$z * w$x
  for (g in 2:4) { k <- as.numeric(b4 == g); w[[paste0("G.", g)]] <- k; w[[paste0("G.", g, ".X")]] <- k * w$x
    w[[paste0("D.Group.2.G.", g)]] <- k * w$d2; w[[paste0("DX.Group.2.G.", g)]] <- k * w$d2 * w$x
    w[[paste0("Z.z.G.", g)]] <- k * w$z; w[[paste0("ZX.z.G.", g)]] <- k * w$z * w$x }
  relist <- function(f) as.formula(paste(deparse(f, width.cutoff = 500), collapse = ""))
  m1 <- lm(relist(r$tests$formula.full), w); m0 <- lm(relist(r$tests$formula.restrict), w)
  X <- model.matrix(m1); XX <- solve(crossprod(X)); V <- XX %*% crossprod(X * resid(m1)) %*% XX * nrow(X) / (nrow(X) - ncol(X))
  i <- setdiff(colnames(X), colnames(model.matrix(m0))); s <- sum(coef(m1)[i] * solve(V[i, i], coef(m1)[i])); k <- length(i)
  lr <- as.numeric(2 * (logLik(m1) - logLik(m0)))
  ans <- c(s, k, pchisq(s, k, lower.tail = FALSE), pf(s / k, k, df.residual(m1), lower.tail = FALSE), pchisq(lr, k, lower.tail = FALSE))
  stopifnot(sprintf("%.3f", ans[3]) == r$tests$p.wald, sprintf("%.3f", ans[5]) == r$tests$p.lr)
  out$interflex$wald4[[if (full) "moderated" else "plain"]] <- ans
}

## ---- least trimmed squares before the reweighting step (all 5,000 starts)
set.seed(1); s <- d[1:60, ]
for (a in c(0.5, 0.75)) { m <- ltsReg(yc ~ x1 + x2, data = s, alpha = a, nsamp = 5000, use.correction = FALSE)
  out$lts[[paste0("alpha", a)]] <- list(raw = unname(m$raw.coefficients), h = m$quan, crit = m$crit, raw_scale = m$raw.scale) }

## ---- small-sample switches of fixest
d$h <- d$g %/% 4; d$f <- d$g                                       # g nested in h
setFixest_nthreads(1)
run <- function(est, fam = NULL) for (vc in c("iid", "hetero", "one", "two")) for (sw in seq_len(nrow(SW))) {
  z <- SW[sw, ]; sc <- do.call(ssc, as.list(z))
  v <- switch(vc, iid = "iid", hetero = "hetero", one = ~h, two = ~h + t)
  m <- est(v, sc); key <- paste(vc, z$K.adj, z$K.fixef, z$G.adj, z$G.df)
  res[[key]] <<- unname(se(m))
}
d$t <- ave(d$g, d$g, FUN = seq_along) %% 7
SW <- expand.grid(K.adj = c(TRUE, FALSE), K.fixef = c("nonnested", "none", "full"), G.adj = c(TRUE, FALSE),
                  G.df = c("min", "conventional"), stringsAsFactors = FALSE)
res <- list(); run(function(v, sc) feols(yc ~ x1 + x2 | g, d, vcov = v, ssc = sc, notes = FALSE)); out$ssc$feols <- res
res <- list(); run(function(v, sc) fepois(cnt ~ x1 + x2 | g, d, vcov = v, ssc = sc, notes = FALSE, glm.tol = 3e-13, fixef.tol = 1e-11)); out$ssc$fepois <- res
res <- list(); run(function(v, sc) feglm(bin ~ x1 + x2 | h, d, family = binomial(), vcov = v, ssc = sc, notes = FALSE, glm.tol = 3e-13, fixef.tol = 1e-11)); out$ssc$feglm <- res

## ---- population-averaged model with the Cauchy link (geepack and xtgee have
## none): exchangeable, moments divided by the counts, sandwich without factor
X <- cbind(1, d$x1, d$x2); y <- d$bin; by <- split(seq_len(nrow(d)), d$g); L <- make.link("cauchit")
b <- unname(coef(glm(bin ~ x1 + x2, binomial("cauchit"), d, control = tight)))
for (it in 1:500) {
  mu <- L$linkinv(X %*% b)[, 1]; sd <- sqrt(mu * (1 - mu)); r <- (y - mu) / sd; D <- X * L$mu.eta(X %*% b)[, 1]
  phi <- mean(r^2); prs <- sum(sapply(by, function(i) length(i) * (length(i) - 1) / 2))
  rho <- sum(sapply(by, function(i) (sum(r[i])^2 - sum(r[i]^2)) / 2)) / prs / phi
  H <- matrix(0, 3, 3); S <- matrix(0, length(by), 3)
  for (k in seq_along(by)) { i <- by[[k]]; m <- length(i); Ri <- solve((1 - rho) * diag(m) + rho)
    W <- t(D[i, ] / sd[i]) %*% Ri; H <- H + W %*% (D[i, ] / sd[i]); S[k, ] <- W %*% r[i] }
  step <- solve(H, colSums(S)); b <- b + step; if (max(abs(step)) < 1e-14) break
}
Hi <- solve(H); out$gee_cauchit <- list(b = as.vector(b), robust = sqrt(diag(Hi %*% crossprod(S) %*% Hi)),
  model = sqrt(diag(Hi) * phi), rho = rho, steps = it)
write_json(out, file.path(fx, "option_values_models_R.json"), digits = I(17), auto_unbox = TRUE, pretty = TRUE)
