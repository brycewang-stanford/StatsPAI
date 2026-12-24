# Spatial panels with random effects and serially correlated errors:
# splm::spreml (and splm::rwtest). Run as a black box.
#   Rscript _generate_spatial_panel_serial_R.R
# Data: simulated here (seed 20261214), 30 units on a 5 x 6 rook grid, 8
# periods, the panel of spatial_panel_serial.csv.
suppressMessages({library(splm); library(plm); library(jsonlite)})
set.seed(20261214)
nr <- 5; nc <- 6; N <- nr * nc; TT <- 8
W <- matrix(0, N, N)
for (i in 1:nr) for (j in 1:nc) {
  a <- (i - 1) * nc + j
  if (j < nc) { W[a, a + 1] <- 1; W[a + 1, a] <- 1 }
  if (i < nr) { W[a, a + nc] <- 1; W[a + nc, a] <- 1 }
}
W <- W / rowSums(W)
B <- solve(diag(N) - 0.4 * W); A <- solve(diag(N) - 0.3 * W)
mu <- rnorm(N, sd = 0.9)
v <- matrix(rnorm(N * TT), N, TT)
v[, 1] <- v[, 1] / sqrt(1 - 0.5^2)
for (t in 2:TT) v[, t] <- 0.5 * v[, t - 1] + v[, t]
x1 <- matrix(rnorm(N * TT), N, TT) + 0.5 * rnorm(N)
x2 <- matrix(runif(N * TT), N, TT)
y <- A %*% (1 + x1 - 2 * x2 + mu + B %*% v)
d <- data.frame(id = rep(1:N, each = TT), year = rep(1:TT, N),
                y = round(as.numeric(t(y)), 6),
                x1 = round(as.numeric(t(x1)), 6),
                x2 = round(as.numeric(t(x2)), 6))
write.csv(d, "spatial_panel_serial.csv", row.names = FALSE)
n <- function(x) if (is.null(x)) NULL else as.numeric(x)
take <- function(m) list(
  b = n(m$coefficients), vb = n(sqrt(diag(m$vcov))),
  err = as.list(m$errcomp),
  err_se = if (is.null(m$errcomp)) NULL else
    as.list(setNames(sqrt(diag(as.matrix(m$vcov.errcomp))), names(m$errcomp))),
  ar = n(m$arcoef), ar_se = if (is.null(m$vcov.arcoef)) NULL else
    sqrt(n(m$vcov.arcoef)),
  ll = n(m$logLik), s2 = as.list(m$sigma2))
errs <- c("semsrre", "semsr", "srre", "semre", "re", "sr", "sem", "ols",
          "sem2srre", "sem2re", "semgre")
out <- list(versions = list(R = as.character(getRversion()),
  splm = as.character(packageVersion("splm")),
  plm = as.character(packageVersion("plm"))))
f <- y ~ x1 + x2
for (l in c(FALSE, TRUE)) for (e in errs) {
  m <- try(spreml(f, d, w = W, errors = e, lag = l), silent = TRUE)
  key <- paste0(if (l) "lag_" else "", e)
  if (inherits(m, "try-error")) { message(key, ": ", m); next }
  out[[key]] <- take(m)
}
W2 <- (W %*% W > 0) * 1; diag(W2) <- 0; W2 <- W2 / rowSums(W2)
out$w2_semsrre <- take(spreml(f, d, w = W, w2 = W2, errors = "semsrre", lag = TRUE))
out$hess_semsrre <- take(spreml(f, d, w = W, errors = "semsrre", lag = TRUE,
                                hess = TRUE))
# ---- randomised-W test: the statistic is not returned, only the p-value.
# 'e' is unrelated noise, so that the p-values are not all at their minimum.
d$e <- round(rnorm(N * TT), 4)
write.csv(d, "spatial_panel_serial.csv", row.names = FALSE)
pd <- pdata.frame(d, index = c("id", "year"))
# the observed statistic, from the same correlations: plm's local CD tests
u <- d[-c(3, 4, 50, 120, 121, 122), ]
pu <- pdata.frame(u, index = c("id", "year"))
for (te in c("rho", "cd", "sclm")) {
  out[[paste0("pcd_", te)]] <- n(pcdtest(pd$e, w = W, test = te)$statistic)
  out[[paste0("pcd_unbal_", te)]] <- n(pcdtest(pu$e, w = W, test = te)$statistic)
}
rw <- function(...) as.numeric(rwtest(...)$p.value)
for (te in c("rho", "cd", "sclm")) for (o in 1:2)
  for (a in c("twosided", "onesided", "symmetric"))
    out[[paste("rw", te, o, a, sep = "_")]] <-
      rw(pd$e, w = W, replications = 19999, seed = 10 * o, order = o, test = te,
         alternative = a)
out$rw_unbal <- rw(pu$e, w = W, replications = 19999, seed = 5,
                   alternative = "onesided")
# heterogeneous regressions of each unit (the default of the formula method)
out$rw_het <- rw(e ~ x1 + x2, data = d, w = W, index = c("id", "year"),
                 replications = 19999, seed = 6, alternative = "onesided")
write_json(out, "spatial_panel_serial_R.json", digits = NA, auto_unbox = TRUE,
           null = "null", na = "null", pretty = TRUE)
