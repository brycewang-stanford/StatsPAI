# Reference numbers for tests/reference_parity/test_option_values_ols_R_parity.py.
# lm + sandwich (covariance types), grf (test_calibration), sna (network
# regressions without an intercept) and igraph (modularity with a resolution)
# as black boxes. Run from the repository root.
suppressMessages({library(sandwich); library(grf); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
num <- function(x) unname(as.numeric(x))
out <- list(versions = lapply(
  c(sandwich = "sandwich", grf = "grf", sna = "sna", igraph = "igraph"),
  function(p) as.character(packageVersion(p))))

set.seed(20261225)
n <- 600
d <- data.frame(x1 = rnorm(n), x2 = rnorm(n), g = sample(1:4, n, TRUE),
                region = sample(c("e", "n", "w"), n, TRUE))
d$p <- plogis(0.5 * d$x1 - 0.2 * d$x2)
d$t <- rbinom(n, 1, d$p)
d$y <- 1 + d$x1 + (0.5 + 0.8 * d$x2 + 0.2 * (d$g == 2)) * d$t + (1 + 0.5 * abs(d$x1)) * rnorm(n)
d$s <- 0.4 + 0.7 * d$x2 + 0.2 * rnorm(n)
d$b <- 1 + 0.9 * d$x1 + 0.1 * rnorm(n)
# the forest's nuisance and out-of-bag predictions travel with the data
f <- causal_forest(d[c("x1", "x2")], d$y, d$t, num.trees = 500, seed = 1, num.threads = 1)
d$yhat <- f$Y.hat; d$what <- f$W.hat; d$tau <- num(predict(f)$predictions)
for (v in names(d)) if (is.double(d[[v]])) d[[v]] <- signif(d[[v]], 15)
write.csv(format(d, digits = 15, trim = TRUE), file.path(fx, "option_values_ols.csv"),
          row.names = FALSE, quote = FALSE)
d <- read.csv(file.path(fx, "option_values_ols.csv"))

types <- c(nonrobust = "const", hc0 = "HC0", hc1 = "HC1", hc2 = "HC2", hc3 = "HC3")
fit <- function(m, k, type) {
  V <- vcovHC(m, type = type)
  list(coef = num(coef(m)[k]), se = num(sqrt(diag(V))[k]))
}

# subgroup regressions and the joint test of the interactions
out$subgroup <- lapply(types, function(ty) {
  e <- lapply(1:4, function(g) fit(lm(y ~ t + x1 + x2, d[d$g == g, ]), "t", ty))
  m <- lm(y ~ t * factor(g) + x1 + x2, d)
  k <- grep("^t:", names(coef(m)))
  V <- vcovHC(m, type = ty)[k, k]
  list(coef = sapply(e, `[[`, "coef"), se = sapply(e, `[[`, "se"),
       chi2 = num(coef(m)[k] %*% solve(V, coef(m)[k])))
})

# best linear predictor and sorted groups: weighted least squares
w <- 1 / (d$p * (1 - d$p)); r <- d$t - d$p
out$blp <- lapply(types, function(ty)
  fit(lm(y ~ b + r + I(r * (s - mean(s))), d, weights = w), 3:4, ty))
q <- cut(d$s, c(-Inf, quantile(d$s, (1:3) / 4), Inf), right = FALSE, labels = FALSE)
G <- sapply(1:4, function(k) r * (q == k))
out$gates <- lapply(types, function(ty) {
  m <- lm(d$y ~ d$b + G, weights = w)
  V <- vcovHC(m, type = ty)[3:6, 3:6]; b <- num(coef(m))[3:6]
  L <- cbind(-1, diag(3))
  list(coef = b, se = num(sqrt(diag(V))), top = b[4] - b[1],
       top_se = sqrt(V[4, 4] + V[1, 1] - 2 * V[1, 4]),
       wald = num(t(L %*% b) %*% solve(L %*% V %*% t(L), L %*% b)))
})

# ancova: covariate-adjusted difference
out$ancova <- lapply(types, function(ty) fit(lm(y ~ t + x1 + x2, d), "t", ty))

# grf's calibration test under its three covariance options
f$Y.orig <- d$y; f$Y.hat <- d$yhat; f$W.hat <- d$what; f$predictions <- matrix(d$tau)
out$calibration <- lapply(c(HC0 = "HC0", HC2 = "HC2", HC1 = "HC1", HC3 = "HC3"), function(ty) {
  m <- test_calibration(f, vcov.type = ty)
  list(coef = num(m[, 1]), se = num(m[, 2]), p = num(m[, 4]))
})

# network regressions without an intercept
rd <- function(v) { m <- as.matrix(read.csv(file.path(fx, paste0("network_qap_", v, ".csv")), header = FALSE)); dimnames(m) <- NULL; m }
Y <- rd("Y"); Yb <- rd("Yb"); X1 <- rd("X1"); X2 <- rd("X2")
low <- function(m) { m <- m * lower.tri(m); m + t(m) }
P <- list(X1, X2); U <- list(low(X1), low(X2))
q1 <- function(f, ...) num(f(..., nullhyp = "classical")$coefficients)
library(sna, quietly = TRUE, warn.conflicts = FALSE)
out$netlm_noint <- q1(netlm, Y, P, mode = "digraph", intercept = FALSE)
out$netlm_noint_graph <- q1(netlm, low(Y), U, mode = "graph", intercept = FALSE)
out$netlogit_noint <- q1(netlogit, Yb, P, mode = "digraph", intercept = FALSE, tol = 1e-14)
out$netlogit_graph <- q1(netlogit, low(Yb), U, mode = "graph", tol = 1e-14)
out$netlogit_noint_graph <- q1(netlogit, low(Yb), U, mode = "graph", intercept = FALSE, tol = 1e-14)

# modularity with a resolution; the best Louvain partition over 200 starts
A <- as.matrix(read.csv(file.path(fx, "network_karate_igraph.csv")))
k <- igraph::graph_from_adjacency_matrix(unname(A), mode = "undirected")
half <- ifelse(seq_len(34) <= 17, 1, 2)
out$modularity <- lapply(c("0.5" = .5, "2" = 2), function(r) igraph::modularity(k, half, resolution = r))
out$louvain <- lapply(c("0.5" = .5, "2" = 2), function(r) max(sapply(1:200, function(s) {
  set.seed(s); m <- igraph::membership(igraph::cluster_louvain(k, resolution = r))
  igraph::modularity(k, m, resolution = r) })))

# network regression of dyads without an intercept: one meat term per pair of
# dyads that share a unit
for (tag in c("und", "dir")) {
  z <- read.csv(file.path(fx, paste0("network_dyad_", tag, ".csv")))
  m <- lm(y ~ x - 1, z)
  S <- outer(seq_len(nrow(z)), seq_len(nrow(z)), Vectorize(function(a, b)
    any(c(z$i[a], z$j[a]) %in% c(z$i[b], z$j[b]))))
  u <- estfun(m); B <- solve(crossprod(model.matrix(m)))
  out[[paste0("dyadic_", tag)]] <- list(coef = num(coef(m)),
    se = num(sqrt(B %*% (t(u) %*% S %*% u) %*% B)))
}
write_json(out, file.path(fx, "option_values_ols_R.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
