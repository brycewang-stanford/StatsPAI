# Options of the kernel tests, the semiparametric estimators and the shape
# constraints that no comparison had used, on data with ties, missing values
# and categorical regressors (2026-12-27). R np, sandwich, quadprog, isotone and
# graphics are run as black boxes; a line marked "composed" builds the
# quantity from their output. Data: opt27_np.csv, written here.
#   Rscript _generate_opt27_np.R
suppressMessages({library(np); library(jsonlite); library(quadprog); library(sandwich); library(isotone)})
options(np.messages = FALSE)
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f))
set.seed(20261227)
n <- 90; r3 <- function(v) round(v, 3)
d <- data.frame(a = round(rnorm(n), 1), w = r3(rnorm(n, 0, 1.2)), z = r3(runif(n, 0, 3)),
                u = sample(c(1, 2, 5), n, TRUE, c(.5, .35, .15)), o = sample(c(0, 1, 3, 6), n, TRUE),
                g = sort(sample(1:12, n, TRUE, (1:12) / 78)), wt = r3(runif(n, .5, 3)))
d$y <- r3(sin(1.5 * d$a) + .3 * d$w^2 + .4 * (d$u == 2) + .1 * d$o + sin(2 * d$z) + .4 * rnorm(n))
v <- .8 * d$a + d$w - .5 * d$z
d$s <- r3(sin(v) + v + .4 * rnorm(n))
d$m <- r3(sqrt(d$z) + .5 * d$a - .1 * d$a^2 + .3 * (d$u == 2) + .1 * d$o + .3 * rnorm(n))
d$y[5] <- NA; d$a[17] <- NA; d$u[30] <- NA; d$g[44] <- NA; d$z[61] <- NA; d$wt[70] <- NA
write.csv(d, file.path(here, "opt27_np.csv"), row.names = FALSE, na = "")
d <- read.csv(file.path(here, "opt27_np.csv"))
num <- function(v) unname(as.numeric(v))
use <- function(...) d[complete.cases(d[, c(...)]), ]
f3 <- function(q) { q$u <- factor(q$u); q$o <- ordered(q$o); q }
out <- list(np = as.character(packageVersion("np")), isotone = as.character(packageVersion("isotone")))

# np's Powell search stops early: it is started again from its own result
search <- function(X, y, rt, bm) {
  b <- npregbw(xdat = X, ydat = y, regtype = rt, bwmethod = bm, nmulti = 5, ukertype = "liracine")
  for (i in 1:12) b <- npregbw(xdat = X, ydat = y, regtype = rt, bwmethod = bm, nmulti = 1, ukertype = "liracine",
    bws = ifelse(sapply(X, is.factor), pmin(b$bw, .99), b$bw) * (1 + 1e-3 * (-1)^(i + seq_along(b$bw))), ftol = 1e-15, tol = 1e-12, small = 1e-13)
  b
}
at <- function(X, y, h, rt = "lc", ...) npregbw(xdat = X, ydat = y, bws = h, regtype = rt, bandwidth.compute = FALSE,
                                                ukertype = "liracine", ...)
# composed: Zheng's statistic from np's leave-one-out kernel sums
zheng <- function(u, X, h) {
  q <- length(u); cont <- !sapply(X, is.factor)
  kw <- function(p, e) num(npksum(txdat = X, tydat = e, bws = h, leave.one.out = TRUE, kernel.pow = p,
                                  ukertype = "liracine", okertype = "liracine")$ksum)
  vol <- prod(h[cont])
  I <- sum(u * kw(1, u)) / (q * (q - 1) * vol)
  s2 <- 2 * sum(u^2 * kw(2, u^2)) / (q * (q - 1) * vol)
  c(q * sqrt(vol) * I / sqrt(s2), I)
}

# ---- npcmstest: bandwidth rules, categorical variables --------------------
sets <- list(cont = c("a", "w"), mixed = c("z", "u", "o"))
rhs <- list(cont = "y ~ a + w", mixed = "y ~ z + factor(u) + o")
for (s in names(sets)) for (bm in c("cv.ls", "cv.aic")) for (rt in c("lc", "ll")) {
  q <- use("y", sets[[s]]); X <- f3(q)[, sets[[s]]]
  m <- lm(as.formula(rhs[[s]]), q, x = TRUE, y = TRUE)
  t <- npcmstest(model = m, xdat = X, ydat = q$y, distribution = "asymptotic", bwmethod = bm, regtype = rt,
                 ukertype = "liracine", nmulti = 5, ftol = 1e-14, tol = 1e-10, small = 1e-10)
  b <- search(X, q$y, rt, bm)
  out$cms[[paste(s, bm, rt, sep = "_")]] <- list(In = t$In, Jn = t$Jn, bw = t$bws$bw, best = b$bw, value = b$fval, n = nrow(q))
}
# ---- npsigtest at the corrected-AIC and the rule-of-thumb bandwidths --------
q <- use("y", "a", "w"); X <- q[, c("a", "w")]
rot <- function(M) sapply(M, function(v) 1.06 * sd(v) * nrow(M)^(-1 / (4 + ncol(M))))
for (rt in c("lc", "ll")) for (bm in c("cv.aic", "rot")) {
  b <- if (bm == "rot") at(X, q$y, rot(X), rt) else search(X, q$y, rt, bm)
  out$sig[[paste(bm, rt, sep = "_")]] <- list(bw = b$bw, In = sapply(1:2, function(j)
    npsigtest(b, boot.num = 9, index = j, pivot = FALSE)$In))
}
# ---- composed: homoskedasticity from npreg and npksum -----------------------
het <- function(e, X, h) { v <- e^2 - mean(e^2); c(zheng(v, X, h), mean(e^2)) }
for (rt in c("lc", "ll")) for (bm in c("cv.ls", "cv.aic")) {
  b <- search(X, q$y, rt, bm)
  out$het[[paste("cont", bm, rt, sep = "_")]] <- c(het(q$y - fitted(npreg(b)), X, b$bw), b$bw)
}
q <- use("y", sets$mixed); X <- f3(q)[, sets$mixed]; h <- c(.6, .3, .4)
for (rt in c("lc", "ll")) out$het[[paste0("mixed_", rt)]] <- het(q$y - fitted(npreg(at(X, q$y, h, rt))), X, h)
out$het$mixed_lm <- het(resid(lm(y ~ z + factor(u) + o, q)), X, h)

# ---- semiparametric models under the null and as the alternative -----------
q <- use("y", "a", "w", "z"); X <- q[, c("a", "w")]; Z <- q["z"]; hz <- .4
Lz <- npreghat(at(Z, q$y, hz)); class(Lz) <- "matrix"
bp <- npplregbw(xdat = X, ydat = q$y, zdat = Z, regtype = "lc", bws = matrix(rep(hz, 3), 3, 1), bandwidth.compute = FALSE)
beta <- num(coef(npplreg(bp))); part <- q$y - as.matrix(X) %*% beta
fits <- list(ols = num(fitted(lm(y ~ a + w + z, q))), semipar = num(as.matrix(X) %*% beta + Lz %*% part),
  smooth_coef = num(fitted(npscoef(npscoefbw(xdat = X, ydat = q$y, zdat = Z, bws = hz, bandwidth.compute = FALSE)))))
A <- q[, c("a", "w", "z")]; hA <- c(.6, .7, .5)
for (nm in names(fits)) out$null[[nm]] <- zheng(q$y - fits[[nm]], A, hA)
pair <- function(m0, m1) { s0 <- sum((q$y - m0)^2); s1 <- sum((q$y - m1)^2); c((s0 - s1) / s1, sum((q$y - m0) * (m1 - m0))) }
out$alternative <- list(ols_semipar = pair(fits$ols, fits$semipar), ols_smooth_coef = pair(fits$ols, fits$smooth_coef),
                        semipar_smooth_coef = pair(fits$semipar, fits$smooth_coef))

# ---- partially linear: trimming with every variance -----------------------
q <- use("y", "a", "w", "z", "g")
plr <- function(Z, h, dens, trim, rt) {
  L <- npreghat(at(Z, q$y, h, rt)); class(L) <- "matrix"
  dd <- num(fitted(npudens(npudensbw(Z, bws = dens, bandwidth.compute = FALSE))))
  k <- dd >= quantile(dd, trim)
  e <- data.frame(y = num(q$y - L %*% q$y), a = num(q$a - L %*% q$a), w = num(q$w - L %*% q$w), g = q$g)[k, ]
  m <- lm(y ~ 0 + a + w, e); se <- function(V) num(sqrt(diag(V)))
  list(b = num(coef(m)), n = sum(k), nonrobust = se(vcov(m)), robust = se(vcovHC(m, "HC1")), hc0 = se(vcovHC(m, "HC0")),
       hc2 = se(vcovHC(m, "HC2")), hc3 = se(vcovHC(m, "HC3")), cluster = se(vcovCL(m, e$g, type = "HC1")))
}
for (rt in c("lc", "ll")) for (tr in c(0, .1)) {
  out$trim[[paste("one", rt, tr, sep = "_")]] <- plr(q["z"], .4, rot(q["z"]), tr, rt)
  out$trim[[paste("rot", rt, tr, sep = "_")]] <- plr(q["z"], rot(q["z"]), rot(q["z"]), tr, rt)
}
q$s2 <- q$s; out$trim$two_lc_0.05 <- plr(q[, c("z", "s2")], c(.5, 1.5), rot(q[, c("z", "s2")]), .05, "lc")

# ---- additive model with categorical regressors: np fits iterated ----------
backfit <- function(S, yc) { F <- sapply(S, function(M) numeric(length(yc)))
  for (it in 1:5000) { old <- F
    for (j in seq_along(S)) { p <- S[[j]] %*% (yc - rowSums(F[, -j])); F[, j] <- p - mean(p) }
    if (max(abs(F - old)) < 1e-15) break }
  unname(F) }
q <- use("y", "a", "w", "z"); one <- function(v, h) { L <- npreghat(at(q[v], q$y, h)); class(L) <- "matrix"; L }
F <- backfit(list(one("a", .5), one("w", .6), one("z", .4)), q$y - mean(q$y))
out$null$additive <- zheng(q$y - mean(q$y) - rowSums(F), A, hA)
q <- use("y", "a", "z", "u", "o")
for (rt in c("lc", "ll")) {
  hat <- function(v, h) { L <- npreghat(at(q[v], q$y, h, rt)); class(L) <- "matrix"; L }
  cell <- function(v) outer(q[[v]], q[[v]], "==") / ave(q[[v]], q[[v]], FUN = length)
  S <- list(a = hat("a", rot(q["a"])), z = hat("z", rot(q["z"])), u = cell("u"), o = cell("o"))
  out$additive[[rt]] <- backfit(S, q$y - mean(q$y))
}

# ---- single index: another base variable, variances -----------------------
q <- use("s", "a", "w", "z", "g")
ix <- function(cols) {
  X <- q[, cols]; set.seed(1)
  b <- npindexbw(xdat = X, ydat = q$s, method = "ichimura", nmulti = 5, optim.reltol = 1e-14, optim.abstol = 1e-14, optim.maxit = 5000)
  for (i in 1:4) b <- npindexbw(xdat = X, ydat = q$s, method = "ichimura", bws = c(b$beta, b$bw) * (1 + c(0, 1, -1, 1) * 1e-3), nmulti = 1,
                                optim.reltol = 1e-16, optim.abstol = 1e-16, optim.maxit = 10000)
  m <- npindex(b, gradients = TRUE)
  # composed: least squares on the regressors net of their mean given the index
  v <- data.frame(v = num(as.matrix(X) %*% b$beta)); g <- npreg(at(v, q$s, b$bw), gradients = TRUE)
  E <- sapply(cols[-1], function(k) num(gradients(g)) * (X[[k]] - fitted(npreg(at(v, X[[k]], b$bw)))))
  e <- num(q$s - fitted(g)); sw <- function(M) unname(solve(crossprod(E), t(solve(crossprod(E), M))))
  G <- rowsum(E * e, q$g); k <- nrow(G)
  list(beta = num(b$beta[-1]), bw = b$bw, value = b$fval, vcov = unname(vcov(m)),
       robust = sw(crossprod(E * e)), nonrobust = mean(e^2) * unname(solve(crossprod(E))),
       cluster = sw(crossprod(G)) * k / (k - 1), groups = k, zheng = zheng(e, q[, c("a", "w", "z")], c(.6, .7, .5)))
}
out$index <- list(a = ix(c("a", "w", "z")), w = ix(c("w", "a", "z")))

# the Epanechnikov kernel, on these data and on opt27_index.csv (90 rows of a sine
# index, from numpy's default_rng(5), full precision): a sample on which the search
# of StatsPAI had ended at coefficients of 60,000
for (nm in c("opt27_np", "opt27_index")) { e <- read.csv(file.path(here, paste0(nm, ".csv"))); e <- e[complete.cases(e[, c("s", "a", "w", "z")]), ]
  X <- e[, c("a", "w", "z")]; set.seed(1); go <- function(...) npindexbw(xdat = X, ydat = e$s, method = "ichimura", ckertype = "epanechnikov", ...)
  b <- go(nmulti = 10, optim.reltol = 1e-14, optim.abstol = 1e-14, optim.maxit = 5000)
  for (i in 1:8) { b2 <- go(bws = c(b$beta, b$bw) * (1 + c(0, 1, -1, 1) * c(1e-2, 1e-3, 5e-2, 3e-3)[1 + i %% 4]), nmulti = 1, optim.reltol = 1e-16, optim.abstol = 1e-16, optim.maxit = 10000)
    if (b2$fval < b$fval) b <- b2 }
  out$epan[[nm]] <- list(beta = num(b$beta[-1]), bw = b$bw, value = b$fval, vcov = unname(vcov(npindex(b, gradients = TRUE)))) }

# ---- shape constraints, composed: np fits and quadprog -----------------------
shape <- function(y, C, c0, how) {
  k <- length(y); G <- if (how == "weights") sweep(C, 2, y, "*") else C; g0 <- c0 - drop(C %*% y)
  if (how == "weights") solve.QP(diag(k), numeric(k), t(rbind(1, G)), c(0, g0), meq = 1)$solution
  else solve.QP(diag(k), numeric(k), t(G), g0)$solution
}
q <- use("m", "a", "z", "u", "o"); y <- q$m; Q <- f3(q)
hatm <- function(X, h, rt, ex = X, deg = NULL) {
  b <- if (is.null(deg)) at(X, y, h, rt) else at(X, y, h, "lp", degree = deg, basis = "glp")
  L <- npreghat(b, exdat = ex); class(L) <- "matrix"; L }
slope <- function(X, j, h, rt, P, order = 1, deg = NULL) {   # Richardson differences of the fit
  s <- (if (order == 1) .02 else .05) * h[j]; go <- function(t) { P2 <- P; P2[[j]] <- P2[[j]] + t; hatm(X, h, rt, P2, deg) }
  D <- function(t) if (order == 1) (go(t) - go(-t)) / (2 * t) else (go(t) - 2 * go(0) + go(-t)) / t^2
  A <- lapply(0:3, function(i) D(s / 2^i)); for (l in 1:3) A <- lapply(seq_len(length(A) - 1), function(i) (4^l * A[[i + 1]] - A[[i]]) / (4^l - 1))
  A[[1]] }
cases <- list(
  mixed_lc = list(cols = c("a", "u", "o"), h = c(.45, .3, .4), rt = "lc", on = list(list(1, 1, 1))),
  mixed_ll = list(cols = c("a", "u", "o"), h = c(.45, .3, .4), rt = "ll", on = list(list(1, 1, 1))),
  two = list(cols = c("a", "z"), h = c(.5, .45), rt = "lc", on = list(list(1, 1, 1), list(2, 1, 1), list(2, 2, -1))),
  quadratic = list(cols = "z", h = .5, rt = "lc", deg = 2, on = list(list(1, 1, 1))),
  rot = list(cols = "z", h = num(rot(q["z"])), rt = "ll", on = list(list(1, 1, 1))),
  bounds = list(cols = "z", h = .4, rt = "ll", on = list(), lim = c(.75, 1.6)))
for (nm in names(cases)) { cs <- cases[[nm]]; X <- Q[, cs$cols, drop = FALSE]
  P <- if (length(cs$cols) == 1) data.frame(z = seq(min(q$z), max(q$z), length.out = 40)) else X
  L <- hatm(X, cs$h, cs$rt, X, cs$deg); C <- NULL; c0 <- NULL
  for (o in cs$on) { D <- o[[3]] * slope(X, o[[1]], cs$h, cs$rt, P, o[[2]], cs$deg); C <- rbind(C, D); c0 <- c(c0, rep(0, nrow(D))) }
  if (!is.null(cs$lim)) { H <- hatm(X, cs$h, cs$rt, P, cs$deg); C <- rbind(H, -H); c0 <- rep(c(cs$lim[1], -cs$lim[2]), each = nrow(H)) }
  for (how in c("weights", "response")) {
    w <- shape(y, C, c0, how); ys <- if (how == "weights") (1 + w) * y else y + w
    out$shape[[nm]][[how]] <- num(L %*% ys)
    if (how == "weights") out$shape[[nm]]$distance <- sum(w^2) / length(y)^2 }
  out$shape[[nm]]$free <- num(L %*% y) }
b <- search(q["z"], y, "lc", "cv.aic"); out$shape$aicc <- c(b$bw, b$fval)

# ---- isotonic regression with weights and ties: isotone::gpava ----------------
# gpava(ties = "secondary") does not minimise its own criterion when there are
# weights as well: its sum of squares is above that of the same function applied
# to the weighted cell means, which quadprog confirms. Both are stored.
q <- use("m", "a", "wt"); cell <- match(q$a, sort(unique(q$a))); K <- max(cell)
for (w in c("plain", "weighted")) for (way in c("up", "down")) {
  s <- if (way == "up") 1 else -1; wt <- if (w == "weighted") q$wt else rep(1, nrow(q))
  W <- as.numeric(rowsum(wt, cell)); M <- s * as.numeric(rowsum(wt * q$m, cell)) / W
  A <- matrix(0, K, K - 1); A[cbind(1:(K - 1), 1:(K - 1))] <- -1; A[cbind(2:K, 1:(K - 1))] <- 1
  r <- gpava(q$a, s * q$m, weights = if (w == "weighted") q$wt else NULL, ties = "secondary")
  out$isotonic[[paste(w, way, sep = "_")]] <- list(x = s * num(gpava(NULL, M, weights = W)$x)[cell],
    qp = s * num(solve.QP(diag(W), W * M, A, rep(0, K - 1))$solution)[cell], ties = s * num(r$x),
    sse_ties = sum(wt * (s * q$m - r$x)^2)) }
# ---- histogram, intervals closed on the left --------------------------------
for (v in c("a", "o", "z")) { h <- hist(d[[v]], right = FALSE, plot = FALSE)
  out$hist[[v]] <- list(breaks = h$breaks, counts = h$counts, density = h$density) }
write_json(out, file.path(here, "opt27_np_R.json"), auto_unbox = TRUE, digits = NA)
