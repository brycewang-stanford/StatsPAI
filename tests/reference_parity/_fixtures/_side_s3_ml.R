# Shared by the _generate_side_s3_*.R scripts.
#
# ml_ref(): given the log-likelihood of each observation, built from a
# package's own density, and the package's estimates as start, take Newton
# steps with numDeriv derivatives until they stop moving, and return the
# estimates, the standard errors from the observed information, the robust
# (n/(n-1)) and clustered (G/(G-1)) ones, and the log-likelihood. Packages
# stop their optimisers early or report expected information; this is the
# same likelihood without either.
suppressPackageStartupMessages({library(numDeriv); library(jsonlite)})
fx <- if (length(commandArgs(TRUE))) commandArgs(TRUE)[1] else "tests/reference_parity/_fixtures"

ml_ref <- function(ll, start, cluster = NULL, free = seq_along(start), extra = TRUE, hd = 0.2, score = NULL) {
  p <- as.numeric(start); names(p) <- names(start)
  f <- function(q) { r <- p; r[free] <- q; sum(ll(r)) }
  # wide steps: the rounding of lgamma in the densities, divided by the
  # squared step, is what limits a numerical Hessian
  args <- list(r = 6, d = 0.02, eps = 0.02, zero.tol = 1e-3)
  hargs <- list(r = 4, d = hd, eps = 0.02, zero.tol = 1e-3)
  # with an analytic score only one numerical derivative is taken
  gr <- function(q) if (is.null(score)) numDeriv::grad(f, q, method.args = args) else colSums(score(q))
  hs <- function(q) if (is.null(score)) numDeriv::hessian(f, q, method.args = hargs) else { H <- numDeriv::jacobian(gr, q, method.args = args); (H + t(H)) / 2 }
  for (it in 1:12) {
    g <- gr(p[free])
    H <- hs(p[free])
    s <- solve(H, g)
    p[free] <- p[free] - s
    if (max(abs(s) / sqrt(diag(solve(-H)))) < 1e-8) break
  }
  H <- hs(p[free])
  V <- solve(-H)
  out <- list(b = p, se = sqrt(diag(V)), ll = f(p[free]), steps = it)
  if (!extra) out$V <- V
  if (extra) {
    J <- if (!is.null(score)) score(p) else numDeriv::jacobian(function(q) { r <- p; r[free] <- q; ll(r) }, p[free], method.args = args)
    n <- nrow(J)
    out$se_robust <- sqrt(diag(V %*% crossprod(J) %*% V) * n / (n - 1))
    if (!is.null(cluster)) {
      S <- rowsum(J, cluster); G <- nrow(S)
      out$se_cluster <- sqrt(diag(V %*% crossprod(S) %*% V) * G / (G - 1))
    }
  }
  names(out$b) <- NULL
  out
}
ver <- function(...) { p <- c(...); as.list(setNames(sapply(p, function(x) as.character(packageVersion(x))), p)) }
save_ref <- function(x, file) writeLines(toJSON(x, digits = NA, auto_unbox = TRUE, na = "null", pretty = 1), file.path(fx, file))
