# Option values of the multivariate, portfolio and copula functions
# (tests/reference_parity/test_option_values_multi_R_parity.py).
#
#   cd tests/reference_parity/_fixtures
#   R_LIBS=~/.cache/statspai-refs/Rlib Rscript _generate_option_values_multi_R.R
#
# Data of older fixtures: robust_cov_parity.json (48 points),
# skew_t_parity.json, pca_impute_R_data.csv, portfolio_returns.csv. All
# packages run as black boxes.
suppressPackageStartupMessages({
  library(jsonlite); library(rrcov); library(softImpute); library(sn)
  library(quadprog); library(cccp); library(FRAPO); library(copula)
  library(PerformanceAnalytics); library(xts)
})
n <- function(v) as.numeric(unlist(v))
pk <- c("rrcov", "softImpute", "sn", "quadprog", "FRAPO", "copula", "PerformanceAnalytics")
out <- list(versions = as.list(sapply(pk, function(p) as.character(packageVersion(p)))))
cc <- function(m) list(center = n(m@center), cov = n(m@cov))

# ---- robust_cov ------------------------------------------------------------
x <- fromJSON("robust_cov_parity.json")$x
out$s25 <- cc(CovSest(x, bdp = 0.25, method = "sdet"))
out$s10 <- cc(CovSest(x, bdp = 0.10, method = "sdet"))
# CovMMest stops its reweighting early by default: tighter controls
mm <- function(eff, shape, bdp = 0.5) cc(CovMMest(x, eff.shape = shape,
  control = CovControlMMest(bdp = bdp, eff = eff, maxiter = 5000, tolSolve = 1e-14,
    sest = CovControlSest(bdp = bdp, method = "sdet", eps = 1e-14, maxiter = 5000))))
for (e in c(0.80, 0.95)) for (sh in c(TRUE, FALSE))
  out[[paste0("mm_", e * 100, "_", if (sh) "shape" else "location")]] <- mm(e, sh)
out$mm_bdp25 <- mm(0.95, TRUE, 0.25)
r <- CovMest(x, r = 0.30, eps = 1e-12); out$m30 <- cc(r)
set.seed(1); v <- CovMve(x, nsamp = 300000); out$mve <- c(cc(v), list(raw = n(v@raw.cov), wt = n(v@raw.wt)))
v <- CovMve(x, alpha = 0.75, nsamp = 300000); out$mve75 <- c(cc(v), list(raw = n(v@raw.cov)))
# ---- skew_t_fit(family = "t"), dof held ------------------------------------
y <- fromJSON("skew_t_parity.json")$y
ctl <- list(iter.max = 5000, eval.max = 5000, rel.tol = 1e-15, x.tol = 1e-13)
# symmetrical = TRUE is the family "t"; fixed.nu holds the degrees of freedom
f <- mst.mple(y = y, symmetr = TRUE, penalty = NULL, control = ctl)
g <- mst.mple(y = y, fixed.nu = 5, penalty = NULL, control = ctl)
h <- mst.mple(y = y, fixed.nu = 5, symmetr = TRUE, penalty = NULL, control = ctl)
tk <- function(m) list(loglik = m$logL, dp = n(m$dp))
out$t_free <- tk(f); out$st_nu5 <- tk(g); out$t_nu5 <- tk(h)

# ---- pca_impute(center = , scale = ) ---------------------------------------
D <- as.matrix(read.csv("pca_impute_R_data.csv"))
# With columns on different scales softImpute stops early even with thresh = 0
# (another step of its own iteration still moves the table by 5e-5): `last` is
# that step, and the table is iterated to the fixed point from there.
fill <- function(Z, rank, lambda) {
  s <- softImpute(Z, rank.max = rank, lambda = lambda, type = "svd", thresh = 0, maxit = 20000)
  W <- complete(Z, s, unscale = FALSE); hole <- is.na(Z); last <- NA
  for (k in 1:400000) {
    u <- svd(W, nu = rank, nv = rank)
    L <- u$u %*% (pmax(u$d[1:rank] - lambda, 0) * t(u$v))
    move <- max(abs(L[hole] - W[hole])); W[hole] <- L[hole]
    if (k == 1) last <- move
    if (move < 1e-12) break
  }
  steps <<- c(steps, last); W
}
steps <- c()
m <- colMeans(D, na.rm = TRUE); s <- apply(D, 2, sd, na.rm = TRUE)
out$pca_raw <- unname(fill(D, 2, 0)); out$pca_raw_soft <- unname(fill(D, 3, 1.5))
C <- sweep(D, 2, m); out$pca_center <- unname(sweep(fill(C, 2, 0), 2, m, "+"))
C <- sweep(D, 2, s, "/"); out$pca_scale <- unname(sweep(fill(C, 2, 0), 2, s, "*"))

out$softimpute_last_step <- steps

# ---- portfolios -------------------------------------------------------------
d <- read.csv("portfolio_returns.csv"); R <- as.matrix(d[, c("A", "B", "C", "D", "E")])
S <- cov(R); mu <- colMeans(R); N <- ncol(R); one <- rep(1, N)
qp <- function(A, b, meq) solve.QP(S * 1e4, rep(0, N), A, b, meq = meq)$solution
out$gmv_budget <- qp(cbind(one, diag(N)), c(0.7, rep(0, N)), 1)
lin <- c(1, 1, 0, 0, 0); eq <- c(0, 0, 1, -2, 0)
out$gmv_linear <- qp(cbind(one, eq, -lin, diag(N)), c(1, 0, -0.3, rep(0, N)), 2)
tg <- seq(min(mu) * 0.3 + max(mu) * 0.7, max(mu) * 0.95, length.out = 4)
out$targets <- tg
out$frontier <- t(sapply(tg, function(z)
  qp(cbind(one, mu, -lin, diag(N)), c(1, z, -0.6, rep(0, N)), 2)))
out$mtd20 <- n(Weights(PMTD(R, k = 20,
  optctrl = ctrl(trace = FALSE, abstol = 1e-13, reltol = 1e-13, feastol = 1e-13)))) / 100
xx <- xts(as.matrix(d), as.Date("2020-01-01") + seq_len(nrow(d))); y <- xx[, "B"]
out$perf_arith <- list(
  annual_return = n(Return.annualized(y, scale = 252, geometric = FALSE)),
  max_drawdown = n(maxDrawdown(y, geometric = FALSE)),
  # AverageDrawdown() returns the same number for geometric = TRUE and FALSE;
  # the episodes themselves do follow the argument
  average_drawdown = {
    e <- findDrawdowns(y, geometric = FALSE)$return; -mean(e[e < 0]) })
out$average_drawdown_R <- c(n(AverageDrawdown(y, geometric = FALSE)),
                            n(AverageDrawdown(y, geometric = TRUE)))
out$perf_mar <- list(
  sortino_ratio = n(SortinoRatio(y, MAR = 5e-4)),
  downside_deviation = n(DownsideDeviation(y, MAR = 5e-4)),
  omega_ratio = n(Omega(y, L = 5e-4)))

# ---- copulas ----------------------------------------------------------------
pts <- cbind(c(.1, .35, .5, .8, .95), c(.2, .3, .9, .75, .97)); out$points <- pts
mk <- list(clayton = claytonCopula(iTau(claytonCopula(), 0.4)),
           gumbel = gumbelCopula(iTau(gumbelCopula(), 0.4)),
           frank = frankCopula(iTau(frankCopula(), 0.4)),
           gaussian = normalCopula(iTau(normalCopula(), 0.4)),
           t = tCopula(iTau(tCopula(df = 4), 0.4), df = 4))
for (k in names(mk)) {
  r <- rotCopula(mk[[k]])
  out[[paste0("cop_", k)]] <- list(theta = n(getTheta(mk[[k]]))[1],
    pdf = dCopula(pts, mk[[k]]), spdf = dCopula(pts, r),
    cdf = if (k == "t") NULL else pCopula(pts, mk[[k]]),
    scdf = if (k == "t") NULL else pCopula(pts, r))
}
U <- pobs(R[, c("A", "B")])
f <- fitCopula(tCopula(df = 6, df.fixed = TRUE), U, method = "mpl",
               optim.method = "BFGS", optim.control = list(reltol = 1e-15, ndeps = 1e-6))
out$tfixed <- c(n(coef(f)), n(logLik(f)))
write_json(out, "option_values_multi_R.json", digits = NA, auto_unbox = TRUE,
           null = "null", na = "null")
