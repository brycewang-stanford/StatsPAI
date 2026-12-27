# sp.noisy_covariates, estimand by estimand (test_opt27_measurement_R_parity.py)
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_noisy.R
# No package has the estimator. The steps of Agarwal and Singh are written
# out with base R and MASS::ginv: fill and rescale the missing entries, keep k
# principal components of the training covariates, least squares and the
# balancing weight on them, scores on the held-out rows. The functional of
# each estimand is a difference of the dictionary itself, not a derived row.
suppressMessages({ library(MASS); library(jsonlite) })
fx <- "tests/reference_parity/_fixtures"; set.seed(927); n <- 240; p <- 6
L <- matrix(rnorm(n * 2), n); X <- L %*% matrix(rnorm(2 * p), 2) + rep(rnorm(p), each = n)
Z <- X + matrix(rnorm(n * p, sd = .3), n); Z[matrix(runif(n * p) < .1, n)] <- NA
u <- rbinom(n, 1, .5); d <- as.integer(L[, 1] + 1.5 * u + rnorm(n) > .7); dose <- L[, 2] + rnorm(n)
df <- data.frame(round(Z, 5)); names(df) <- paste0("z", 1:p)
df <- cbind(df, d = d, u = u, dose = round(dose, 5), iv = round(dose + rnorm(n), 5), w = round(exp(.4 * L[, 1]), 4), fold = c(7, 2, 5)[1 + (seq_len(n) * 7) %% 3])
df$y <- round(d + L[, 1] + .5 * dose + .2 * dose^2 + rnorm(n), 5)
write.csv(df, file.path(fx, "opt27_noisy.csv"), row.names = FALSE)
df <- read.csv(file.path(fx, "opt27_noisy.csv")); Z <- as.matrix(df[, 1:p])
dict <- list(
  ATE = function(a, X) cbind(a * X, (1 - a) * X), partially_linear = function(a, X) cbind(a, X),
  elasticity = function(a, X) cbind(X, a * X, a^2 * X), policy_effect = function(a, X) cbind(X, a))
dict$LATE <- dict$ATE; dict$partially_linear_iv <- dict$partially_linear
move <- list(
  ATE = function(b, a, X, k) b(1 + 0 * a, X) - b(0 * a, X),
  partially_linear = function(b, a, X, k) b(a + 1, X) - b(a, X),
  # quadratic in the dose: the central difference is the derivative
  elasticity = function(b, a, X, k) (b(a + 1, X) - b(a - 1, X)) / 2,
  # z3 up by 0.7, z5 to 0.5 z5 - 0.2, the dose up by one
  policy_effect = function(b, a, X, k) { T <- X; T[, k + 3] <- T[, k + 3] + .7; T[, k + 5] <- .5 * T[, k + 5] - .2; b(a + 1, T) - b(a, X) })
move$LATE <- move$ATE; move$partially_linear_iv <- move$partially_linear
A <- list(ATE = df$d, LATE = df$u, partially_linear = df$dose, partially_linear_iv = df$iv, elasticity = df$dose, policy_effect = df$dose)
one <- function(est, const, rank, wt) {
  a <- A[[est]]; b <- dict[[est]]; mv <- move[[est]]; w <- if (wt) df$w / mean(df$w) else rep(1, n)
  Y <- cbind(df$y, if (est == "LATE") df$d, if (est == "partially_linear_iv") df$dose); psi <- 0 * Y
  for (f in unique(df$fold)) { te <- df$fold == f; tr <- !te
    rho <- colMeans(!is.na(Z[tr, ])); fill <- function(M) { M <- sweep(M, 2, rho, "/"); M[is.na(M)] <- 0; M }
    s <- svd(fill(Z[tr, ])); C <- s$u[, 1:rank] %*% diag(s$d[1:rank]) %*% t(s$v[, 1:rank]); H <- fill(Z[te, ])
    if (const) { C <- cbind(1, C); H <- cbind(1, H) }; k <- as.integer(const)
    P <- ginv(b(a[tr], C) * sqrt(w[tr]), tol = 1e-9)
    eta <- P %*% t(P) %*% colSums(w[tr] * mv(b, a[tr], C, k)); Bte <- b(a[te], H); Mte <- mv(b, a[te], H, k)
    for (j in seq_len(ncol(Y))) { g <- P %*% (sqrt(w[tr]) * Y[tr, j])
      psi[te, j] <- w[te] * (Mte %*% g + (Bte %*% eta) * (Y[te, j] - Bte %*% g)) } }
  if (ncol(psi) == 1) { th <- mean(psi); inf <- psi - th } else { th <- mean(psi[, 1]) / mean(psi[, 2]); inf <- (psi[, 1] - th * psi[, 2]) / mean(psi[, 2]) }
  c(th, sqrt(mean(inf^2) / n)) }
out <- list()
for (est in names(A)) for (const in c(TRUE, FALSE)) for (wt in c(FALSE, TRUE)) for (rank in c(2, 6))
  out[[length(out) + 1]] <- list(estimand = est, const = const, weighted = wt, rank = rank, value = one(est, const, rank, wt))
write_json(list(cells = out, versions = list(R = R.version.string, MASS = as.character(packageVersion("MASS")))),
  file.path(fx, "opt27_noisy_R.json"), digits = I(17), auto_unbox = TRUE)
