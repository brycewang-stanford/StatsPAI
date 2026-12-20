# Reference numbers for test_dec20b_proximal_bridges_parity.py
#
# No R package fits the treatment bridge (CRAN PCL 1.0 answers "not supported
# yet" for PIPW and PDR; pci2s is two-stage only), and none implements the
# fortified estimator. The references for those two are therefore composed
# here from the papers: the estimating equations are written out, solved with
# nleqslv, and the standard errors come from geex (empirical sandwich with
# numerical derivatives). Nothing here is ported from StatsPAI: raw columns
# instead of standardised ones, a different root finder, numerical instead of
# analytic derivatives, one stacked system instead of influence functions.
#
# The bidirectional estimates come from BiTSLS::Bi_TSLS (CRAN, by the authors
# of the paper, MIT). It reports no standard errors. Those are from geex on the
# stacked equations (one covariate) and from ivreg + sandwich (two).
#
# Run: R_LIBS=~/.statspai-rlib-r2-proximal Rscript _generate_dec20b_proximal_R.R
suppressMessages({
  library(nleqslv); library(geex); library(ivreg); library(sandwich)
  library(numDeriv); library(BiTSLS); library(jsonlite)
})
args <- commandArgs(FALSE)
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", args, value = TRUE))))
read <- function(f) read.csv(file.path(here, f), colClasses = "numeric")

# ---- generic pieces -------------------------------------------------------

# Solve Pn[s q(t) N - C] = 0 with q = 1 + exp(s V t); two-step GMM if there are
# more moments than coefficients. Returns t and the matrix L of the first-order
# condition L Pn[m] = 0.
solve_q <- function(s, V, N, C) {
  n <- nrow(V)
  mom <- function(t) colMeans((s * (1 + exp(s * drop(V %*% t)))) * N - C)
  jac <- function(t) crossprod(N * exp(s * drop(V %*% t)), V) / n
  ctl <- list(ftol = 1e-14, xtol = 1e-14, maxit = 1000)
  if (ncol(N) == ncol(V)) {
    r <- nleqslv(rep(0, ncol(V)), mom, jac, control = ctl)
    stopifnot(max(abs(r$fvec)) < 1e-10)
    return(list(t = r$x, L = diag(ncol(V)), J = 0))
  }
  gmm_step <- function(omega, start) {
    o <- nlminb(start, function(t) drop(crossprod(mom(t), omega %*% mom(t))),
                control = list(eval.max = 5000, iter.max = 5000, rel.tol = 1e-15))
    r <- nleqslv(o$par, function(t) drop(crossprod(jac(t), omega %*% mom(t))),
                 control = ctl)
    stopifnot(max(abs(r$fvec)) < 1e-9)
    r$x
  }
  t1 <- gmm_step(solve(crossprod(N) / n), rep(0, ncol(V)))
  m1 <- (s * (1 + exp(s * drop(V %*% t1)))) * N - C
  omega <- solve(crossprod(m1) / n)
  t2 <- gmm_step(omega, t1)
  list(t = t2, L = t(jac(t2)) %*% omega,
       J = n * drop(crossprod(mom(t2), omega %*% mom(t2))))
}

# Both bridges and the three estimators, with geex standard errors.
fit <- function(y, a, H, dH, G, V, N, C, B = NULL) {
  n <- length(y); s <- ifelse(a == 1, 1, -1)
  Pi <- solve(crossprod(G), crossprod(G, H))          # first stage
  b <- solve(crossprod(G %*% Pi, H), crossprod(G %*% Pi, y))[, 1]
  sq <- solve_q(s, V, N, C); t <- sq$t; L <- sq$L
  q <- 1 + exp(s * drop(V %*% t))
  rho <- if (is.null(B)) numeric(0) else unname(coef(lm(y ~ B - 1)))
  yw <- if (is.null(B)) y else y - drop(B %*% rho)
  por <- mean(dH %*% b); pipw <- mean(s * q * yw)
  pdr <- mean(drop(dH %*% b) + s * q * (y - drop(H %*% b)))
  theta <- c(b, t, rho, por, pipw, pdr)
  ib <- seq_along(b); it <- length(b) + seq_along(t)
  ir <- length(b) + length(t) + seq_along(rho); k <- length(theta)
  Gp <- G %*% Pi
  if (is.null(B)) B <- matrix(0, n, 0)
  D <- data.frame(id = seq_len(n))
  est <- function(data) {
    i <- data$id
    function(theta) { th <- theta
      b <- th[ib]; t <- th[it]
      qi <- 1 + exp(s[i] * sum(V[i, ] * t))
      ri <- y[i] - sum(H[i, ] * b); ci <- sum(dH[i, ] * b)
      yi <- y[i] - sum(B[i, ] * th[ir])
      c(Gp[i, ] * ri, drop(L %*% (s[i] * qi * N[i, ] - C[i, ])), B[i, ] * yi,
        ci - th[k - 2], s[i] * qi * yi - th[k - 1], ci + s[i] * qi * ri - th[k])
    }
  }
  m <- m_estimate(est, data = D, units = "id", compute_roots = FALSE, roots = theta)
  se <- sqrt(diag(vcov(m)))
  list(b = unname(b), t = unname(t), por = por, por_se = se[k - 2],
       pipw = pipw, pipw_se = se[k - 1], pdr = pdr, pdr_se = se[k], J = sq$J)
}

# ---- Cui et al. (2024): equations (10), (11), (13), (14) ------------------

cui <- function(d, z, w, x, by_arm) {
  one <- 1; n <- nrow(d); a <- d$d
  Z <- as.matrix(d[z]); W <- as.matrix(d[w]); X <- as.matrix(d[x])
  H <- cbind(1, a, W, X); dH <- cbind(0, rep(1, n), 0 * W, 0 * X); G <- cbind(1, a, Z, X)
  if (by_arm %in% c("outcome", "both")) {
    H <- cbind(H, a * W, a * X); dH <- cbind(dH, W, X); G <- cbind(G, a * Z, a * X)
  }
  if (by_arm %in% c("treatment", "both")) {
    V1 <- cbind(1, Z, X); N1 <- cbind(1, W, X)
    V <- cbind(a * V1, (1 - a) * V1); N <- cbind(a * N1, (1 - a) * N1); C <- cbind(N1, -N1)
  } else {
    V <- cbind(1, Z, a, X); N <- cbind(1, W, a, X)
    C <- 0 * N; C[, 1 + ncol(W) + 1] <- 1
  }
  fit(d$y, a, H, dH, G, V, N, C)
}
pdr <- read("dec20b_proximal_pdr.csv")
out <- list()
for (arm in c("none", "outcome", "treatment", "both"))
  out$pdr[[arm]] <- cui(pdr, c("z1", "z2"), c("w1", "w2"), c("x1", "x2"), arm)
out$pdr$single <- cui(pdr, "z1", "w1", character(0), "none")

# ---- Yu et al. (2025): equations (2.9), (3.2)-(3.5), linear working models --

products <- function(Z, k) {
  if (k == 0) return(matrix(0, nrow(Z), 0))
  do.call(cbind, lapply(1:k, function(o)
    apply(combn(ncol(Z), o), 2, function(j) apply(Z[, j, drop = FALSE], 1, prod))))
}
yu <- function(d, z, gamma, arm = "none") {
  a <- d$d; Z <- as.matrix(d[z]); W <- as.matrix(d["w"]); X <- as.matrix(d["x"])
  n <- nrow(d); K <- length(z)
  B <- cbind(1, products(Z, K - gamma), X)
  H <- cbind(a, W); dH <- cbind(rep(1, n), 0 * W); inc <- cbind(a)
  if (arm == "outcome") {
    H <- cbind(H, a * W, a * X); dH <- cbind(dH, W, X); inc <- cbind(inc, a * X)
  }
  H <- cbind(H, B); dH <- cbind(dH, 0 * B)
  G <- cbind(inc, if (gamma == K) Z else a * Z, B)
  V <- if (arm == "treatment") cbind(a, a * Z, a * X, 1 - a, (1 - a) * Z, (1 - a) * X)
       else cbind(1, Z, a, X)
  N <- cbind(B, a, W); C <- cbind(0 * B, 1, 0 * W)
  if (ncol(N) < ncol(V)) { N <- cbind(N, a * W, a * X); C <- cbind(C, W, X) }
  if (ncol(N) < ncol(V)) { N <- cbind(N, W^2, a * W^2); C <- cbind(C, 0 * W, W^2) }
  fit(d$y, a, H, dH, G, V, N, C, B)
}
f <- read("dec20b_proximal_fortified.csv")
out$fortified <- list(
  k2_g1_treatment = yu(f, c("z1", "z2"), 1, "treatment"),
  k2_g1 = yu(f, c("z1", "z2"), 1),
  k2_g1_outcome = yu(f, c("z1", "z2"), 1, "outcome"),
  k2_g2 = yu(f, c("z1", "z2"), 2),
  k3_g1 = yu(f, c("z1", "z2", "z3"), 1),
  k3_g2 = yu(f, c("z1", "z2", "z3"), 2))

# ---- Min et al. (2025) ----------------------------------------------------

b <- read("dec20b_proximal_bidirectional.csv")
bi <- function(cov, rw = 0, rz = 0) {
  d <- data.frame(X = b$d, Y = b$y, Z = b$z, W = b$w, b[cov])
  est <- as.numeric(unlist(Bi_TSLS(d, R_w = rw, R_z = rz)))
  base <- as.numeric(unlist(Bi_TSLS(d)))
  V <- as.matrix(d[cov]); n <- nrow(d)
  one <- function(effect, cause, own, other) {
    inst <- own * V
    if (length(cov) == 1) {                      # everything stacked in geex
      K1 <- cbind(1, own, V, inst); pi1 <- solve(crossprod(K1), crossprod(K1, other))[, 1]
      S <- cbind(1, own, V, drop(K1 %*% pi1)); sc <- ncol(S)
      m1 <- solve(crossprod(S), crossprod(S, effect))[, 1]
      t1 <- solve(crossprod(S), crossprod(S, cause))[, 1]
      est <- function(data) { i <- data$id; function(theta) { th <- theta
        p <- th[1:sc]; m <- th[sc + 1:sc]; t <- th[2 * sc + 1:sc]
        r <- c(S[i, 1:(sc - 1)], sum(K1[i, ] * p))
        c(K1[i, ] * (other[i] - sum(K1[i, ] * p)), r * (effect[i] - sum(r * m)),
          r * (cause[i] - sum(r * t)), m[2] - th[3 * sc + 1] * t[2]) } }
      th <- c(pi1, m1, t1, m1[2] / t1[2])
      m <- m_estimate(est, data = data.frame(id = 1:n), units = "id",
                      compute_roots = FALSE, roots = th)
      # influence function of the ratio, for the joint delta method below
      A <- -numDeriv::jacobian(function(v) rowMeans(sapply(1:n, function(i)
        est(data.frame(id = i))(v))), th)
      psi <- sapply(1:n, function(i) est(data.frame(id = i))(th))
      stopifnot(abs(sqrt(vcov(m)[3 * sc + 1, 3 * sc + 1]) /
                    sqrt(sum(solve(A, psi)[3 * sc + 1, ]^2)) * n - 1) < 1e-6)
      solve(A, psi)[3 * sc + 1, ]
    } else {                                     # ivreg and its estfun / bread
      infl <- function(v) {
        g <- ivreg(v ~ own + V + other | own + V + inst)
        (estfun(g) %*% bread(g))[, "own"]
      }
      cf <- function(v) coef(ivreg(v ~ own + V + other | own + V + inst))[["own"]]
      (infl(effect) - cf(effect) / cf(cause) * infl(cause)) / cf(cause)
    }
  }
  IF <- cbind(one(d$Y, d$X, d$Z, d$W), one(d$X, d$Y, d$W, d$Z))
  g <- function(s) { D <- 1 - s[1] * s[2] * rw * rz
    c((s[1] * (1 + s[2] * rz - rw * rz) - rz) / D, (s[2] * (1 + s[1] * rw - rw * rz) - rw) / D) }
  IF <- IF %*% t(numDeriv::jacobian(g, base))
  list(est = est, se = sqrt(colSums(IF^2)) / n)
}
out$bidirectional <- list(one = bi("v1"), two = bi(c("v1", "v2")),
                          sensitivity = bi("v1", 0.1, -0.2))

# ---- kink path of sp.bridge(kind = "kink_rdd") ----------------------------
# Running variable x1, cutoff 0, bandwidth 1, triangular weights.

side <- function(keep) {
  k <- pdr[keep & abs(pdr$x1) < 1, ]
  f <- lm(y ~ x1, data = k, weights = 1 - abs(x1))
  c(coef(f)[["x1"]], vcovHC(f, type = "HC1")["x1", "x1"])
}
l <- side(pdr$x1 < 0); r <- side(pdr$x1 > 0)
out$kink <- list(est = r[1] - l[1], se = sqrt(l[2] + r[2]))

pk <- c("nleqslv", "geex", "ivreg", "sandwich", "numDeriv", "BiTSLS")
out$versions <- c(list(R = R.version.string),
                  sapply(pk, function(p) as.character(packageVersion(p)), simplify = FALSE))
write_json(out, file.path(here, "dec20b_proximal_R.json"), digits = I(17),
           auto_unbox = TRUE, pretty = TRUE)
