# mgcv's GCV fits of _generate_nonlinear_icp_R.R run to convergence, and the
# CondIndTests residual test on them, for
# tests/reference_parity/test_nonlinear_icp_r_parity.py.
#
# nonlinearICP calls mgcv::gam with its default control, whose outer Newton
# stops at conv.tol = 1e-6 on a flat score. Here the fit is restarted from its
# own optimum with conv.tol = 1e-13 (epsilon 1e-14), so it stays at the local
# minimum the default call finds. A restart is accepted only when the GCV score
# it reports is the score of its smoothing parameters, recomputed by a QR of
# mgcv's own model matrix and penalties (direct()): at smoothing parameters of
# 1e13 gam() reports a score lower than the true one. For design 2, {x2, x3},
# the default call stops at the higher of two minima; `global` is the lowest
# value of mgcv's criterion, from a grid and Nelder-Mead on direct(). The
# p-value is CondIndTests' leveneAndWilcoxResidualDistributions on the fitted
# values, the function InvariantResidualDistributionTest calls by default.
#
#   R_LIBS=~/.statspai-rlib-pc-graph1 Rscript \
#       tests/reference_parity/_fixtures/_generate_nonlinear_icp_tight_R.R
suppressMessages({ library(CondIndTests); library(mgcv); library(jsonlite) })
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "nonlinear_icp_data.csv"))
xs <- c("x1", "x2", "x3")
subsets <- unlist(lapply(1:3, function(m) combn(xs, m, simplify = FALSE)), recursive = FALSE)
ctrl <- gam.control(epsilon = 1e-14, mgcv.tol = 1e-14, maxit = 1000,
                    newton = list(conv.tol = 1e-13, maxNstep = 5, maxSstep = 2,
                                  maxHalf = 60, use.svd = FALSE))
from <- function(f, s, sp, scale) tryCatch(
  gam(f, data = s, control = ctrl, optimizer = c("outer", "newton"),
      in.out = list(sp = sp, scale = scale)), error = function(e) NULL)
direct <- function(G, sp) {
  S <- matrix(0, ncol(G$X), ncol(G$X))
  for (j in seq_along(G$smooth)) {
    i <- G$smooth[[j]]$first.para:G$smooth[[j]]$last.para
    S[i, i] <- S[i, i] + sp[j] * G$smooth[[j]]$S[[1]]
  }
  e <- eigen(S, symmetric = TRUE)
  Q <- qr.Q(qr(rbind(G$X, sqrt(pmax(e$values, 0)) * t(e$vectors)), LAPACK = TRUE))
  Q <- Q[seq_len(nrow(G$X)), ]
  mu <- as.numeric(Q %*% crossprod(Q, G$y))
  n <- length(G$y)
  list(gcv = n * sum((G$y - mu)^2) / (n - sum(Q^2))^2, fitted = mu)
}
fit <- function(f, s) {
  G <- gam(f, data = s, fit = FALSE)
  best <- gam(f, data = s)
  for (i in 1:3) {
    g <- from(f, s, best$sp, best$sig2)
    if (!is.null(g) && g$gcv.ubre < best$gcv.ubre &&
        abs(direct(G, g$sp)$gcv / g$gcv.ubre - 1) < 1e-9) best <- g
  }
  list(gcv = unname(best$gcv.ubre), fitted = as.numeric(fitted(best)))
}
global <- function(f, s) {
  G <- gam(f, data = s, fit = FALSE)
  score <- function(r) direct(G, exp(pmin(r, 23)))$gcv
  grid <- as.matrix(expand.grid(rep(list(seq(-8, 22, 2)), length(G$smooth))))
  r <- grid[which.min(apply(grid, 1, score)), ]
  for (i in 1:4) r <- optim(r, score, control = list(reltol = 1e-15, maxit = 2000))$par
  direct(G, exp(pmin(r, 23)))
}
cases <- lapply(0:3, function(k) {
  s <- d[d$case == k, ]
  E <- as.factor(s$env)
  list(case = k, subsets = lapply(subsets, function(sub) {
    f <- reformulate(paste0("s(", sub, ")"), "y")
    g <- fit(f, s)
    rec <- function(g) list(
      gcv = g$gcv, rss = sum((s$y - g$fitted)^2),
      p_levene_wilcoxon = min(1, leveneAndWilcoxResidualDistributions(
        s$y, g$fitted, E, FALSE)$pvalue))
    c(list(subset = I(sub)), rec(g),
      if (k == 2 && identical(sub, c("x2", "x3"))) list(global = rec(global(f, s))))
  }))
})
write_json(list(R = R.version.string, mgcv = as.character(packageVersion("mgcv")),
                CondIndTests = as.character(packageVersion("CondIndTests")), cases = cases),
           file.path(here, "nonlinear_icp_tight_R.json"), digits = NA, auto_unbox = TRUE)
cat("wrote nonlinear_icp_tight_R.json\n")
