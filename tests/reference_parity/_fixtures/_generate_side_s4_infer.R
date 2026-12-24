# R reference numbers for inference functions whose other reference is Stata:
# conleyreg, fwildclusterboot, wildrwolf, multtest, NRejections, mutoss, GJRM.
# Run from the repository root after _generate_side_s4_data.py:
#   Rscript tests/reference_parity/_fixtures/_generate_side_s4_infer.R
# Reads committed csv files only; writes side_s4_infer_R.csv (17 digits).
suppressMessages({
  library(conleyreg); library(fwildclusterboot); library(wildrwolf)
  library(multtest); library(mutoss); library(GJRM); library(sandwich); library(lmtest)
})
fixest::setFixest_nthreads(1)
fx <- "tests/reference_parity/_fixtures/"
keys <- character(0); vals <- character(0)
put <- function(k, v) {
  v <- as.numeric(unlist(v))
  if (length(v) > 1) k <- paste0(k, "[", seq_along(v) - 1, "]")
  keys <<- c(keys, k); vals <<- c(vals, sprintf("%.17g", v))
}
rd <- function(f) read.csv(paste0(fx, f))

## Conley standard errors --------------------------------------------------
d <- rd("ivreport_fx.csv")
for (k in c("uniform", "bartlett")) for (h in c(25, 75, 150)) {
  f <- conleyreg(y ~ x + w1 + w2 + d, d, h, lat = "lat", lon = "lon", kernel = k,
                 verbose = FALSE)
  put(sprintf("conley.%s.%d.b", k, h), f[, 1])
  put(sprintf("conley.%s.%d.se", k, h), f[, 2])
}
# a panel: 60 units in 10 periods
p <- d; p$id <- (seq_len(600) - 1) %/% 10 + 1; p$t <- (seq_len(600) - 1) %% 10 + 1
p$lat <- d$lat[(p$id - 1) * 10 + 1]; p$lon <- d$lon[(p$id - 1) * 10 + 1]
for (k in c("uniform", "bartlett")) for (l in c(0, 3)) {
  f <- conleyreg(y ~ x + w1 + w2, p, 100, lat = "lat", lon = "lon", kernel = k,
                 unit = "id", time = "t", lag_cutoff = l, verbose = FALSE)
  put(sprintf("conleyp.%s.%d.se", k, l), f[, 2])
}

## subcluster wild bootstrap, all 2^12 sign vectors --------------------------
r <- rd("inference_sens_reg.csv")
# boottest looks bootcluster up among the regressors, so s12 is one of them
m <- lm(y ~ d + x1 + x2 + s12, r)
for (h0 in c(0, .2, .5)) {
  b <- boottest(m, param = "d", B = 9999, clustid = "g6", bootcluster = "s12",
                r = h0, type = "rademacher", conf_int = FALSE)
  put(sprintf("sub.%g.p", h0), b$p_val); put(sprintf("sub.%g.t", h0), b$t_stat)
  put(sprintf("sub.%g.B", h0), length(b$t_boot))
}

## wild restricted efficient bootstrap for 2SLS, all 2^12 sign vectors --------
# Written out from the algorithm: fwildclusterboot has it only through Julia.
w <- rd("regcmd_wild.csv")
signs <- as.matrix(expand.grid(rep(list(c(1, -1)), 12)))
wre <- function(endog, inst, exog, b0) {
  n <- nrow(w); X0 <- cbind(1, as.matrix(w[exog])); Z <- cbind(X0, as.matrix(w[inst]))
  Y <- as.matrix(w[endog]); PZ <- qr.Q(qr(Z)); k <- ncol(X0) + ncol(Y)
  tstat <- function(y, Y) {
    X <- cbind(Y, X0); Xh <- PZ %*% crossprod(PZ, X); A <- solve(crossprod(Xh, X))
    b <- A %*% crossprod(Xh, y); s <- rowsum(Xh * drop(y - X %*% b), w$cl)
    V <- A %*% crossprod(s) %*% A * 12 / 11 * (n - 1) / (n - k)
    (b[1] - b0) / sqrt(V[1, 1])
  }
  y0 <- w$y - b0 * Y[, 1]                       # H0 imposed on the first one
  if (ncol(Y) == 1) u <- lm.fit(X0, y0)$residuals else {   # LIML for the other
    S <- cbind(y0, Y[, -1]); r1 <- lm.fit(X0, S)$residuals; r2 <- lm.fit(Z, S)$residuals
    kap <- min(Re(eigen(solve(crossprod(r2), crossprod(r1)))$values))
    X <- cbind(Y[, -1], X0); MX <- lm.fit(Z, X)$residuals; My <- lm.fit(Z, y0)$residuals
    b <- solve(crossprod(X) - kap * crossprod(MX), crossprod(X, y0) - kap * crossprod(MX, My))
    u <- drop(y0 - X %*% b)
  }
  fs <- lm.fit(cbind(Z, u), Y); cf <- as.matrix(coef(fs))
  Yb <- Z %*% cf[seq_len(ncol(Z)), , drop = FALSE]; v <- Y - Yb
  yb <- w$y - u - Y %*% c(b0, if (ncol(Y) > 1) b[1])       # exogenous part
  t0 <- tstat(w$y, Y)
  ts <- apply(signs, 1, function(e) {
    e <- e[w$cl]; Ys <- Yb + v * e
    tstat(drop(yb + Ys %*% c(b0, if (ncol(Y) > 1) b[1]) + u * e), Ys)
  })
  c(t0, sum(abs(ts) > abs(t0) + 1e-10))
}
put("wre.over_b0", wre("d1", c("z1", "z2"), "w", 0))
put("wre.over_b05", wre("d1", c("z1", "z2"), "w", .5))
put("wre.just_b0", wre("d1", "z1", "w", 0))
put("wre.nocontrol_b0", wre("d1", c("z1", "z2", "z3"), character(0), 0))
put("wre.two_d1", wre(c("d1", "d2"), c("z1", "z2", "z3"), "w", 0))
put("wre.two_d2", wre(c("d2", "d1"), c("z1", "z2", "z3"), "w", 0))

## confidence set of the same test: the null values whose p exceeds .05 ------
# The bootstrap t only needs Z'(.) within clusters. A grid finds the pieces,
# bisection their ends.
wre_p <- function(endog, inst, exog, b0) {
  X0 <- cbind(1, as.matrix(w[exog])); Z <- cbind(X0, as.matrix(w[inst]))
  Y <- as.matrix(w[endog]); n <- nrow(w); k <- ncol(X0) + ncol(Y); L <- ncol(Z); G <- 12
  y0 <- w$y - b0 * Y[, 1]; other <- NULL
  if (ncol(Y) == 1) u <- lm.fit(X0, y0)$residuals else {
    S <- cbind(y0, Y[, -1]); r1 <- lm.fit(X0, S)$residuals; r2 <- lm.fit(Z, S)$residuals
    kap <- min(Re(eigen(solve(crossprod(r2), crossprod(r1)))$values))
    X <- cbind(Y[, -1], X0); MX <- lm.fit(Z, X)$residuals; My <- lm.fit(Z, y0)$residuals
    b <- solve(crossprod(X) - kap * crossprod(MX), crossprod(X, y0) - kap * crossprod(MX, My))
    u <- drop(y0 - X %*% b); other <- b[1]
  }
  cf <- as.matrix(coef(lm.fit(cbind(Z, u), Y)))
  Yb <- Z %*% cf[seq_len(L), , drop = FALSE]; v <- Y - Yb; cc <- c(b0, other)
  # Z_g'M for every cluster g, stacked: (L G) rows
  by_cl <- function(M) { M <- as.matrix(M); do.call(rbind, lapply(1:G, function(g)
    crossprod(Z[w$cl == g, , drop = FALSE], M[w$cl == g, , drop = FALSE]))) }
  zY <- by_cl(Yb); zv <- by_cl(v); zX0 <- by_cl(X0); zu <- drop(by_cl(u))
  zb <- drop(by_cl(w$y - u - Y %*% cc)); Q <- solve(crossprod(Z))
  tot <- function(M) sapply(seq_len(ncol(M)), function(j) .rowSums(M[, j], L, G))
  tstat <- function(e) {
    e <- rep(e, each = L); zE <- zY + e * zv; zX <- cbind(zE, zX0)
    zy <- zb + drop(zE %*% cc) + e * zu
    A <- tot(zX); P <- Q %*% A; B <- solve(crossprod(A, P))
    b <- B %*% crossprod(P, .rowSums(zy, L, G))
    s <- crossprod(matrix(zy - zX %*% b, L), P %*% B[, 1])
    (b[1] - b0) / sqrt(sum(s^2) * G / (G - 1) * (n - 1) / (n - k))
  }
  t0 <- tstat0(endog, inst, exog, b0); ts <- apply(signs, 1, tstat)
  mean(abs(ts) > abs(t0) + 1e-10)
}
tstat0 <- function(endog, inst, exog, b0) {
  X0 <- cbind(1, as.matrix(w[exog])); Z <- cbind(X0, as.matrix(w[inst]))
  X <- cbind(as.matrix(w[endog]), X0); Xh <- lm.fit(Z, X)$fitted.values
  A <- solve(crossprod(Xh)); b <- A %*% crossprod(Xh, w$y); n <- nrow(w)
  s <- rowsum(Xh * drop(w$y - X %*% b), w$cl)
  (b[1] - b0) / sqrt((A %*% crossprod(s) %*% A)[1, 1] * 12 / 11 * (n - 1) / (n - ncol(X)))
}
conf_set <- function(tag, endog, inst, exog, grid) {
  p <- function(b0) wre_p(endog, inst, exog, b0)
  inside <- sapply(grid, p) > .05; stopifnot(!inside[1], !inside[length(grid)])
  put(paste0("wre.set.", tag), sapply(which(diff(inside) != 0), function(i) {
    lo <- grid[i]; hi <- grid[i + 1]; at_lo <- inside[i]
    for (r in 1:27) { m <- (lo + hi) / 2; if ((p(m) > .05) == at_lo) lo <- m else hi <- m }
    (lo + hi) / 2
  }))
}
stopifnot(all.equal(4096 * wre_p("d1", c("z1", "z2"), "w", .5), wre("d1", c("z1", "z2"), "w", .5)[2]),
          all.equal(4096 * wre_p(c("d1", "d2"), c("z1", "z2", "z3"), "w", 0), wre(c("d1", "d2"), c("z1", "z2", "z3"), "w", 0)[2]))
conf_set("over", "d1", c("z1", "z2"), "w", seq(-1, 1.5, .25))
conf_set("two_d1", c("d1", "d2"), c("z1", "z2", "z3"), "w", seq(-1, 3, .25))
conf_set("two_d2", c("d2", "d1"), c("z1", "z2", "z3"), "w", seq(-1, .5, .25))

## Romano-Wolf on the recorded resamples ---------------------------------
q <- rd("side_s4_rwolf.csv")
for (tag in c("r", "c")) {
  one <- function(f, y, clustered) {
    m <- lm(reformulate(c("d", "x"), y), f)
    V <- if (clustered) vcovCL(m, f$cl, type = "HC1") else vcovHC(m, "HC1")
    c(coef(m)["d"], sqrt(V["d", "d"]))
  }
  ys <- paste0("y", 1:3); q$cl <- q$g
  a <- sapply(ys, function(y) one(q, y, tag == "c"))
  tb <- t(sapply(1:199, function(b) {
    k <- q[[paste0(tag, b)]]
    f <- q[rep(seq_len(nrow(q)), k), ]
    if (tag == "c") {          # each copy of a cluster is a cluster of its own
      cp <- unlist(lapply(k, seq_len)); f$cl <- paste(f$g, cp)
    }
    s <- sapply(ys, function(y) one(f, y, tag == "c"))
    abs(s[1, ] - a[1, ]) / s[2, ]
  }))
  t0 <- a[1, ] / a[2, ]
  put(paste0("rw.", tag, ".b"), a[1, ]); put(paste0("rw.", tag, ".se"), a[2, ])
  put(paste0("rw.", tag, ".p"), wildrwolf:::get_rwolf_pval(matrix(abs(t0), 1), tb))
}

## Westfall-Young, every one of the choose(12, 6) assignments -------------
s <- q[1:12, ]; D <- rep(0:1, 6); s$y1 <- s$y1 + 3 * D; s$y2 <- s$y2 + 2 * D
Y <- t(as.matrix(s[ys]))
z <- mt.maxT(Y, D, test = "t.equalvar", side = "abs", B = 0)
z <- z[order(z$index), ]
put("wy.t", z$teststat); put("wy.raw", z$rawp); put("wy.adj", z$adjp)
# with a covariate and HC1 errors: lm and sandwich, then the step-down rule
tw <- function(D) sapply(ys, function(y) {
  m <- lm(s[[y]] ~ D + s$x); coef(m)[2] / sqrt(vcovHC(m, "HC1")[2, 2])
})
t0 <- tw(D)
tp <- t(apply(combn(12, 6), 2, function(i) tw(as.numeric(1:12 %in% i))))
put("wyr.t", t0)
pv <- function(t) 2 * pt(-abs(t), 9)
eps <- 1e-10   # ties of an assignment with its mirror image
put("wyr.adj", NRejections::adj_Wstep(pv(t0) + eps, t(pv(tp))))

## sharpened q-values: two-stage BKY at every level of the do-file's grid ----
# two.stage returns another structure, sorted, when its first stage rejects all
rej <- function(p, a) {
  z <- suppressMessages(two.stage(p, a))
  if (is.null(z$rejected)) {
    stopifnot(identical(z$Pvals$original.pvals, sort(p)))
    out <- logical(length(p)); out[order(p)] <- z$Pvals$rejected; out
  } else z$rejected
}
i <- rd("sharpened_qvalues_input.csv"); grid <- (1000:1) / 1000
for (case in c("five", "boundary", "ties", "anderson_like")) {
  p <- i$pval[i$case == case]; out <- rep(1, length(p))
  for (a in grid) {
    out[rej(p, a)] <- a
  }
  put(paste0("bky.", case), out)
  # exact: bisection on the level at which each hypothesis enters
  if (length(p) < 30) put(paste0("bkyx.", case), sapply(seq_along(p), function(j) {
    lo <- 0; hi <- 1
    if (!rej(p, 1 - 1e-12)[j]) return(1)
    for (h in 1:45) {
      mid <- (lo + hi) / 2
      if (rej(p, mid)[j]) hi <- mid else lo <- mid
    }
    hi
  }))
}

## positive correlation: bivariate probit ----------------------------------
g <- rd("positive_correlation_test_data.csv")
# gjrm's logLik uses an approximate bivariate normal probability (7e-6 off in
# total); mvtnorm's TVPACK evaluates the same coefficients to rounding
bp <- function(key, e1, e2) {
  m <- gjrm(list(e1, e2), data = g, copula = "N", margins = c("probit", "probit"), model = "B",
            tolsp = 1e-12)
  k <- length(coef(m)); cf <- coef(m); r <- tanh(cf[k])
  X1 <- model.matrix(e1, g); X2 <- model.matrix(e2, g)
  q1 <- 2 * g$cover - 1; q2 <- 2 * g$claim - 1
  a <- q1 * (X1 %*% cf[1:3]); b <- q2 * (X2 %*% cf[4:6]); rr <- q1 * q2 * r
  ll <- sum(sapply(seq_along(a), function(i) log(mvtnorm::pmvnorm(
    upper = c(a[i], b[i]), corr = matrix(c(1, rr[i], rr[i], 1), 2),
    algorithm = mvtnorm::TVPACK(1e-14)))))
  put(paste0("bp.", key, ".rho"), m$theta[1])
  put(paste0("bp.", key, ".ll_gjrm"), as.numeric(logLik(m)))
  put(paste0("bp.", key, ".ll"), ll)
  put(paste0("bp.", key, ".se"), sqrt(m$Vb[k, k]))
  put(paste0("bp.", key, ".b"), cf)
  tight <- glm.control(epsilon = 1e-15, maxit = 100)
  l0 <- logLik(glm(e1, binomial("probit"), g, control = tight)) +
    logLik(glm(e2, binomial("probit"), g, control = tight))
  put(paste0("bp.", key, ".lr"), 2 * (ll - as.numeric(l0)))
}
bp("same", cover ~ x1 + x2, claim ~ x1 + x2)
bp("seemingly", cover ~ x1 + x2, claim ~ x1 + x3)
gr <- function(f) {     # generalized residual of a probit
  m <- glm(f, binomial("probit"), g, control = glm.control(epsilon = 1e-15, maxit = 100))
  xb <- predict(m); y <- m$y; dnorm(xb) * (y - pnorm(xb)) / (pnorm(xb) * pnorm(-xb))
}
e1 <- gr(cover ~ x1 + x2); e2 <- gr(claim ~ x1 + x2)
put("res.W", sum(e1 * e2)^2 / sum((e1 * e2)^2))
put("res.Wcl", sum(e1 * e2)^2 / sum(rowsum(e1 * e2, g$g)^2))
put("res.r", cor(e1, e2)); put("res.r0", sum(e1 * e2) / sqrt(sum(e1^2) * sum(e2^2)))
writeLines(c("key,value", paste(keys, vals, sep = ",")), paste0(fx, "side_s4_infer_R.csv"))
