# R reference for sp.ivqreg with several endogenous regressors or several
# instruments: the inverse quantile regression programmed on quantreg::rq.
#   Rscript tests/reference_parity/_fixtures/_generate_parts_m1_ivqreg.R
# The instrument coefficients b(a) of rq(y - D a ~ x + Z) are piecewise
# linear in a; Newton steps use the slope of the interpolated rows.
suppressMessages(library(quantreg))
fix <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fix, "parts_m1_ivqreg_multi.csv"))
fit_at <- function(a, D, Z, tau) {
  f <- rq(d$y - as.vector(D %*% a) ~ d$x + Z, tau = tau, method = "br")
  list(b = unname(coef(f)), r = f$residuals)
}
root2 <- function(tau) {
  D <- as.matrix(d[, c("d1", "d2")]); Z <- as.matrix(d[, c("z1", "z2")])
  W <- cbind(1, d$x, Z)
  P <- cbind(1, d$x, qr.fitted(qr(W), D))
  a <- unname(qr.coef(qr(P), d$y)[3:4])
  f <- fit_at(a, D, Z, tau)
  for (it in 1:100) {
    if (max(abs(f$b[3:4])) < 1e-13) break
    h <- order(abs(f$r))[1:4]
    S <- -solve(W[h, ], D[h, ])[3:4, ]
    step <- -solve(S, f$b[3:4])
    s <- 1
    repeat {
      g <- fit_at(a + s * step, D, Z, tau)
      if (sum(g$b[3:4]^2) < sum(f$b[3:4]^2) || s < 1e-6) break
      s <- s / 2
    }
    a <- a + s * step; f <- g
  }
  list(d1 = a[1], d2 = a[2], const = f$b[1], x = f$b[2], z = f$b[3:4])
}
# three instruments in population standard deviations, identity weight
over1 <- function(tau) {
  D <- as.matrix(d[, "d1", drop = FALSE])
  Z <- as.matrix(d[, c("z1", "z2", "z3")])
  Z <- sweep(Z, 2, apply(Z, 2, function(v) sqrt(mean((v - mean(v))^2))), "/")
  crit <- function(a) sum(fit_at(a, D, Z, tau)$b[3:5]^2)
  grid <- seq(0, 2.5, length.out = 1001)
  v <- sapply(grid, crit); i <- which.min(v)
  o <- optimize(crit, grid[c(i - 1, i + 1)], tol = 1e-12)
  list(d1 = o$minimum, criterion = o$objective)
}
taus <- c(0.25, 0.5, 0.75)
out <- list(
  meta = list(R = R.version.string, quantreg = as.character(packageVersion("quantreg"))),
  two_endog = setNames(lapply(taus, root2), taus),
  over_identified = setNames(lapply(taus, over1), taus)
)
jsonlite::write_json(out, file.path(fix, "parts_m1_ivqreg_R.json"),
                     auto_unbox = TRUE, digits = NA, pretty = TRUE)
