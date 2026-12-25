# Kernels, kernel orders and bandwidth rules of the nonparametric family that no
# comparison had used (2026-12-25).
#  - orders 6 and 8, cubic local polynomials and the corrected AIC: R np itself;
#  - kernels np does not have: kernel values from evmix::kdz, every local
#    regression from R's own weighted least squares (lm.wfit), the quadratic
#    programs from quadprog. The semiparametric estimators are then sums and
#    regressions of these, written out from their definitions.
# Data: np_semi_data.csv. Run: Rscript <this file>
suppressMessages({library(np); library(evmix); library(jsonlite); library(quadprog); library(sandwich)})
options(np.messages = FALSE)
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f))
d <- read.csv(file.path(here, "np_semi_data.csv"))
d$u <- d$g %% 3
n <- nrow(d)
num <- function(v) unname(as.numeric(v))
out <- list(np = as.character(packageVersion("np")), evmix = as.character(packageVersion("evmix")))

# ---- np: orders, degree 3, aicc -------------------------------------------
X <- d[, c("a", "w")]
for (ck in c("gaussian", "epanechnikov")) for (o in c(6, 8)) {
  key <- paste0(ck, o); r <- list()
  for (rt in c("lc", "ll")) {
    b <- npregbw(xdat = X, ydat = d$y, bws = c(4, 4.5), regtype = rt, bandwidth.compute = FALSE, ckertype = ck, ckerorder = o)
    r[[rt]] <- num(fitted(npreg(b)))
  }
  b <- npudensbw(d[, c("a", "z")], bws = c(1.5, 1.6), bandwidth.compute = FALSE, ckertype = ck, ckerorder = o)
  r$den <- num(fitted(npudens(b)))
  b <- npcdensbw(ydat = d["y"], xdat = X, bws = c(1.6, 4.1, 4.3), bandwidth.compute = FALSE,
                 cxkertype = ck, cykertype = ck, cxkerorder = o, cykerorder = o)
  r$cden <- num(fitted(npcdens(b)))
  out$order[[key]] <- r
}
b <- npregbw(xdat = d["z"], ydat = d$y, bws = .6, regtype = "lp", basis = "glp", degree = 3, bandwidth.compute = FALSE)
g <- npreg(b, gradients = TRUE)
out$cubic <- list(fit = num(fitted(g)), grad = num(gradients(g)))
for (rt in c("lc", "ll")) {
  b <- npplregbw(xdat = X, ydat = d$y, zdat = d["z"], regtype = rt, bwmethod = "cv.aic", nmulti = 5,
                 ftol = 1e-14, tol = 1e-10, small = 1e-12)
  s <- npplreg(b)
  out$plreg_aicc[[rt]] <- list(bw = sapply(b$bw, function(k) k$bw), value = sapply(b$bw, function(k) k$fval), coef = num(coef(s)))
}

# ---- kernels --------------------------------------------------------------
NAMES <- c(gaussian = "gaussian", epanechnikov = "epanechnikov", uniform = "uniform", triangular = "triangular",
           biweight = "biweight", triweight = "triweight", cosine = "optcosine", parzen = "parzen")
kern <- function(k) if (k == "epan") function(u) kdz(u / sqrt(5), "epanechnikov") / sqrt(5) else
  function(u) matrix(kdz(as.numeric(u), NAMES[[k]]), nrow(as.matrix(u)))
KM <- function(at, x, h, k) matrix(kern(k)(outer(at, x, "-") / h), length(at))   # K((x0 - x) / h)
prodK <- function(At, Xm, h, k) Reduce(`*`, lapply(seq_along(h), function(j) KM(At[, j], Xm[, j], h[j], k)))
# rows L with m(at) = L y for a local polynomial of total degree deg
smooth <- function(At, Xm, h, k, deg) {
  W <- prodK(At, Xm, h, k)
  t(sapply(seq_len(nrow(At)), function(i) {
    D <- sweep(Xm, 2, At[i, ])
    Z <- matrix(1, nrow(Xm), 1)
    if (deg >= 1) Z <- cbind(Z, D)
    if (deg == 2) for (a in seq_len(ncol(D))) for (b in a:ncol(D)) Z <- cbind(Z, D[, a] * D[, b])
    w <- W[i, ]; on <- w > 0
    L <- numeric(nrow(Xm))
    L[on] <- lm.wfit(Z[on, , drop = FALSE], diag(sum(on)), w[on])$coefficients[1, ]
    L
  }))
}
zheng <- function(K, u, vol) {      # Zheng's moment statistic
  m <- length(u); diag(K) <- 0
  I <- drop(u %*% K %*% u) / (m * (m - 1) * vol)
  s2 <- 2 * drop(u^2 %*% K^2 %*% u^2) / (m * (m - 1) * vol)
  c(m * sqrt(vol) * I / sqrt(s2), I)
}
y <- d$y; z <- matrix(d$z); XM <- as.matrix(X); ctr <- function(M) sweep(M, 2, colMeans(M))
grid01 <- function(lo, hi, m) seq(lo, hi, length.out = m)
KERNELS <- c("gaussian", "epan", "epanechnikov", "uniform", "triangular", "biweight", "triweight", "cosine", "parzen")
for (k in KERNELS) {
  r <- list()
  wide <- if (k %in% c("gaussian", "epan")) 1 else 2.2003 # compact kernels need wider windows
  # Robinson
  for (deg in 0:1) {
    H <- lapply(c(.5, .6, .7) * wide, function(h) smooth(z, z, h, k, deg))
    ey <- y - H[[1]] %*% y; ex <- cbind(a = X$a - H[[2]] %*% X$a, w = X$w - H[[3]] %*% X$w)
    colnames(ex) <- c("a", "w")
    m <- lm(ey ~ 0 + ex)
    r$semipar[[paste0("d", deg)]] <- list(b = num(coef(m)), se = num(sqrt(diag(vcov(m)))),
      cl = num(sqrt(diag(vcovCL(m, d$g, type = "HC1", cadjust = TRUE)))),
      g = num(H[[1]] %*% (y - XM %*% coef(m))))
  }
  # smooth coefficients: lm.wfit at every point
  coefs <- function(h, deg, int, Q = XM) t(sapply(seq_len(n), function(i) {
    w <- KM(d$z[i], d$z, h, k)[1, ]; on <- w > 0
    B <- if (int) cbind(1, Q) else Q
    Z <- if (deg) cbind(B, B * (d$z - d$z[i])) else B
    q <- lm.wfit(Z[on, , drop = FALSE], y[on], w[on])
    hii <- lm.wfit(Z[on, , drop = FALSE], as.numeric(seq_len(n) == i)[on], w[on])$coefficients[seq_len(ncol(B))]
    c(q$coefficients[seq_len(ncol(B))], sum(hii * B[i, ]))
  }))
  hsc <- .75 * wide
  for (deg in 0:1) for (int in c(TRUE, FALSE)) {
    C <- coefs(hsc, deg, int); p <- ncol(C) - 1
    B <- if (int) cbind(1, XM) else XM
    r$smooth_coef[[paste0("d", deg, if (int) "" else "_noint")]] <-
      list(coef = unname(C[, 1:p]), fit = num(rowSums(B * C[, 1:p])), edf = sum(C[, p + 1]))
  }
  # additive model: backfitting solution, integration, two-step
  xs <- as.matrix(d[, c("a", "z")]); hA <- c(.8, .7) * wide
  for (deg in 0:1) {
    S <- lapply(1:2, function(j) ctr(smooth(xs[, j, drop = FALSE], xs[, j, drop = FALSE], hA[j], k, deg)))
    yc <- y - mean(y); f1 <- f2 <- numeric(n)
    for (it in 1:5000) { o1 <- f1; f1 <- drop(S[[1]] %*% (yc - f2)); f2 <- drop(S[[2]] %*% (yc - f1))
      if (max(abs(f1 - o1)) < 1e-14) break }
    r$additive[[paste0("backfitting_d", deg)]] <- cbind(f1, f2)
  }
  if (k %in% c("gaussian", "epan", "epanechnikov")) {
    b1 <- c(1.1, 1) * wide; comp <- NULL
    for (j in 1:2) {
      h <- b1; h[j] <- hA[j]
      gj <- sapply(seq_len(n), function(i) { At <- xs; At[, j] <- xs[i, j]; mean(smooth(At, xs, h, k, 0) %*% y) })
      comp <- cbind(comp, gj - mean(gj))
    }
    r$additive$integration_d0 <- unname(comp)
  }
  b1 <- c(1.1, 1) * wide
  Kj <- lapply(1:2, function(j) KM(xs[, j], xs[, j], b1[j], k) / b1[j])
  p <- rowMeans(Kj[[1]] * Kj[[2]])
  pil <- lapply(1:2, function(j) { G <- sweep(Kj[[j]], 2, rowMeans(Kj[[3 - j]]) / p, "*"); q <- drop(G %*% y) / rowSums(G); q - mean(q) })
  r$additive$two_step_d1 <- sapply(1:2, function(j) {
    q <- smooth(xs[, j, drop = FALSE], xs[, j, drop = FALSE], hA[j], k, 1) %*% (y - mean(y) - pil[[3 - j]]); q - mean(q) })
  # specification tests
  hx <- c(1.6, 1.8) * wide; u <- resid(lm(y ~ a + w, d)); m0 <- y - u; vol <- prod(hx)
  r$liwang <- zheng(prodK(XM, XM, hx, k), u, vol)
  for (deg in 0:1) {
    L <- smooth(XM, XM, hx, k, deg); m1 <- drop(L %*% y)
    r$spec[[paste0("d", deg)]] <- c(ullah = (sum(u^2) - sum((y - m1)^2)) / sum((y - m1)^2),
      hh = sum(u * (m1 - m0)), hm = sqrt(vol) * sum((m1 - L %*% m0)^2))
    e <- y - m1; r$het[[paste0("d", deg)]] <- zheng(prodK(XM, XM, hx, k), e^2 - mean(e^2), vol)
  }
  r$het$lin <- zheng(prodK(XM, XM, hx, k), u^2 - mean(u^2), vol)
  # Lavergne and Vuong's four-index U-statistic, summed one term at a time
  m <- 18; s <- seq_len(m); Kx <- prodK(XM[s, ], XM[s, ], hx, k); Lw <- KM(d$w[s], d$w[s], hx[2], k); tot <- 0
  for (i in s) for (j in s) if (i != j) for (kk in s) if (kk != i && kk != j) {
    l <- setdiff(s, c(i, j, kk))
    tot <- tot + (y[i] - y[kk]) * Lw[i, kk] * Kx[i, j] * sum((y[j] - y[l]) * Lw[j, l])
  }
  r$lv <- tot / (m * (m - 1) * (m - 2) * (m - 3) * vol * hx[2]^2)
  # Racine's mean squared slope: local constant, slope by the quotient rule
  # tests on densities
  A <- KM(d$a, d$a, .9 * wide, k) / (.9 * wide); B <- KM(d$z, d$z, .8 * wide, k) / (.8 * wide)
  diag(A) <- diag(B) <- 0; pr <- n * (n - 1); v <- .9 * .8 * wide^2
  I <- sum(A * B) / pr + sum(A) / pr * sum(B) / pr - 2 * mean(rowSums(A) * rowSums(B)) / (n - 1)^2
  r$indep <- c(n * sqrt(v) * I / sqrt(2 * sum((A * B)^2) * v / pr), I)
  h <- .9 * wide; aa <- KM(d$a, d$a, h, k) / h; bb <- KM(d$b, d$b, h, k) / h; ab <- KM(d$a, d$b, h, k) / h
  I <- (sum(aa) - sum(diag(aa))) / pr + (sum(bb) - sum(diag(bb))) / pr - 2 * mean(ab)
  s2 <- 2 * ((sum(aa^2) - sum(diag(aa)^2)) / pr^2 + (sum(bb^2) - sum(diag(bb)^2)) / pr^2 + 2 * sum(ab^2) / n^4)
  r$deneq <- c(I / sqrt(s2), I)
  g <- grid01(min(d$a, d$b) - 8 * h, max(d$a, d$b) + 8 * h, 200001)
  fd <- function(x) Reduce(`+`, lapply(x, function(v) kern(k)(matrix((g - v) / h)))) / (length(x) * h)
  q <- (sqrt(fd(d$a)) - sqrt(fd(d$b)))^2
  r$deneq_entropy <- .5 * (g[2] - g[1]) * sum(q)
  if (k == "uniform") {               # a step function: exact between its jumps
    cu <- sort(unique(c(outer(c(d$a, d$b), c(-h, h), "+")))); g <- (cu[-1] + cu[-length(cu)]) / 2
    r$deneq_entropy <- .5 * sum(diff(cu) * (sqrt(fd(d$a)) - sqrt(fd(d$b)))^2)
  }
  r$den <- num(rowMeans(prodK(as.matrix(d[, c("a", "z")]), as.matrix(d[, c("a", "z")]), c(.9, .8) * wide, k)) / v)
  r$cden <- { Kx <- prodK(XM, XM, hx, k); num(rowSums(Kx * KM(y, y, wide, k) / wide) / rowSums(Kx)) }
  r$reg1 <- num(smooth(XM, XM, hx, k, 1) %*% y)
  # shape constraints: least change of the weights, quadprog
  if (!(k %in% c("uniform"))) {
    hs <- .5 * wide; pts <- matrix(grid01(min(d$z), max(d$z), 25)); L0 <- function(a) smooth(a, z, hs, k, 1)
    d1 <- { s <- hs * .01; (8 * (L0(pts + s) - L0(pts - s)) - (L0(pts + 2 * s) - L0(pts - 2 * s))) / (12 * s) }
    s <- hs * .02
    d2 <- (16 * (L0(pts - s) + L0(pts + s)) - 30 * L0(pts) - L0(pts - 2 * s) - L0(pts + 2 * s)) / (12 * s^2)
    here0 <- L0(pts); yy <- d$m
    qp <- function(C, c0, how) {
      G <- if (how == "weights") sweep(C, 2, yy, "*") else C
      g0 <- c0 - drop(C %*% yy)
      if (how == "weights") solve.QP(diag(n), numeric(n), t(rbind(1, G)), c(0, g0), meq = 1)$solution
      else solve.QP(diag(n), numeric(n), t(G), g0)$solution
    }
    CC <- list(decreasing = list(-d1, 0), increasing = list(d1, 0), bounds = list(rbind(here0, -here0), NULL))
    if (!(k %in% c("triangular", "epan", "epanechnikov"))) { CC$concave <- list(-d2, 0); CC$convex <- list(d2, 0) }
    lo <- min(here0 %*% yy) + .15; hi <- max(here0 %*% yy) - .1; r$shape$limits <- c(lo, hi)
    for (nm in names(CC)) for (how in c("weights", "response")) {
      C <- CC[[nm]][[1]]; c0 <- if (nm == "bounds") rep(c(lo, -hi), each = 25) else rep(0, nrow(C))
      w <- tryCatch(qp(C, c0, how), error = function(e) NULL)
      if (!is.null(w)) { ystar <- if (how == "weights") (1 + w) * yy else yy + w
        r$shape[[paste(nm, how, sep = "_")]] <- num(L0(z) %*% ystar) }
    }
  }
  # Ichimura at a fixed bandwidth: leave-one-out least squares, then its sandwich
  if (!(k %in% c("uniform", "triangular"))) {
    IX <- as.matrix(d[, c("a", "b", "w")]); hi <- 1.3 * wide; s <- d$s
    sse <- function(t) { v <- drop(IX %*% c(1, t)); K <- KM(v, v, hi, k); diag(K) <- 0; mean((s - K %*% s / rowSums(K))^2) }
    st <- if (is.null(out$start)) coef(lm(s ~ IX))[3:4] / coef(lm(s ~ IX))[2] else out$start
    best <- optim(st, sse, control = list(reltol = 1e-15, maxit = 5000))
    for (rep in 1:4) best <- optim(best$par, sse, control = list(reltol = 1e-16, maxit = 5000))
    r$index <- list(b = num(best$par), value = best$value, h = hi)
  }
  out$kernel[[k]] <- r
  message(k)
}
# corrected AIC of the smooth coefficient model
aicc <- function(h) { C <- t(sapply(seq_len(n), function(i) { w <- KM(d$z[i], d$z, h, "gaussian")[1, ]; Z <- cbind(1, XM)
    q <- lm.wfit(Z, cbind(y, as.numeric(seq_len(n) == i)), w)$coefficients; c(sum(q[, 1] * Z[i, ]), sum(q[, 2] * Z[i, ])) }))
  tr <- sum(C[, 2]); log(mean((y - C[, 1])^2)) + (1 + tr / n) / (1 - (tr + 2) / n) }
gr <- exp(seq(log(.05), log(20), length.out = 60)); v <- sapply(gr, aicc); i <- which.min(v)
o <- optimize(aicc, gr[pmin(pmax(i + c(-1, 1), 1), 60)], tol = 1e-10)
out$smooth_coef_aicc <- c(o$minimum, o$objective)
write(toJSON(out, digits = 17, auto_unbox = TRUE), file.path(here, "option_values_np_R.json"))
