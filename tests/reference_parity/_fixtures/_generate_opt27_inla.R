# Exact posteriors for the options of sp.inla that the R-INLA fixture leaves
# out: weights=, prior_mean=, integration= and laplace_effects=.
# Composed from base R: given the precisions a gaussian model is closed form,
# and the precisions are integrated by the trapezoidal rule on a fine mesh;
# Poisson groups are integrated level by level.
# Run from this folder: Rscript _generate_opt27_inla.R
suppressMessages(library(jsonlite))
set.seed(20261227)
n <- 48
d <- data.frame(g = rep(0:7, 6), x = round(rnorm(n), 6), w = round(rexp(n) + .2, 6))
d$y <- round(1 + .5 * d$x + .7 * rnorm(8)[d$g + 1] + .7 * rnorm(n) / sqrt(d$w), 6)
d$count <- rpois(n, exp(-.7 + .9 * rnorm(8)[d$g + 1]))
write.csv(d, "opt27_inla.csv", row.names = FALSE)

# y ~ N(b0 + b1 x + u_g, 1/(tau w)), u ~ N(0, 1/nu), tau, nu ~ Gamma(1, .05),
# b ~ N(m0, V0)
X <- cbind(1, d$x)
Z <- (outer(d$g, 0:7, "==")) * 1
exact <- function(w, m0, V0) {
  a <- seq(-4, 5, by = .1); b <- seq(-7, 16, by = .1)
  P0 <- diag(1 / V0)
  lp <- matrix(0, length(a), length(b))
  M <- S <- array(0, c(length(a), length(b), 2))
  for (j in seq_along(b)) for (i in seq_along(a)) {
    # field (beta, u): precision Q, all conjugate
    H <- cbind(X, Z)
    Q0 <- rbind(cbind(P0, matrix(0, 2, 8)), cbind(matrix(0, 8, 2), exp(b[j]) * diag(8)))
    tw <- exp(a[i]) * w
    Q <- Q0 + crossprod(H, tw * H)
    r <- c(P0 %*% m0, rep(0, 8)) + crossprod(H, tw * d$y)
    U <- chol(Q); Qi <- chol2inv(U); mu <- drop(Qi %*% r)
    lp[i, j] <- .5 * sum(log(tw)) - n / 2 * log(2 * pi) +
      .5 * (sum(log(1 / V0)) + 8 * b[j]) - sum(log(diag(U))) -
      .5 * (sum(tw * d$y^2) + sum(m0^2 / V0) - sum(r * mu)) +
      dgamma(exp(a[i]), 1, .05, log = TRUE) + a[i] +
      dgamma(exp(b[j]), 1, .05, log = TRUE) + b[j]
    M[i, j, ] <- mu[1:2]; S[i, j, ] <- diag(Qi)[1:2]
  }
  p <- exp(lp - max(lp))
  lml <- max(lp) + log(sum(p) * .1 * .1)
  p <- p / sum(p)
  m <- apply(M, 3, function(v) sum(p * v))
  s <- sqrt(sapply(1:2, function(k) sum(p * (S[, , k] + M[, , k]^2))) - m^2)
  list(log_ml = lml, mean = m, sd = s)
}

# count ~ Poisson(exp(b0 + u_g)), b0 ~ N(0, 10), u_g ~ N(0, s^2), s ~ halfN(1)
groups <- function() {
  ls <- seq(-7, 2.2, by = .1); b0 <- seq(-6, 4, by = .05); z <- seq(-9, 9, by = .05)
  s1 <- tapply(d$count, d$g, sum); m1 <- table(d$g)
  tot <- 0; num <- num2 <- rep(0, 8)
  for (l in ls) {
    s <- exp(l)
    # by group and constant: integral over z = u / s and its first moments
    I0 <- I1 <- I2 <- matrix(0, length(b0), 8)
    for (k in 1:8) {
      e <- outer(b0, s * z, "+")
      f <- exp(s1[k] * e - m1[k] * exp(e)) * rep(dnorm(z), each = length(b0))
      I0[, k] <- rowSums(f)
      I1[, k] <- drop(f %*% (s * z)); I2[, k] <- drop(f %*% (s * z)^2)
    }
    w <- dnorm(b0, 0, sqrt(10)) * 2 * dnorm(s) * s * apply(I0 / 100, 1, prod)
    tot <- tot + sum(w)
    num <- num + colSums(w * I1 / I0); num2 <- num2 + colSums(w * I2 / I0)
  }
  list(mean = num / tot, sd = sqrt(num2 / tot - (num / tot)^2))
}
out <- list(
  plain = exact(rep(1, n), c(0, 0), c(1000, 1000)),
  weights = exact(d$w, c(0, 0), c(1000, 1000)),
  prior_mean = exact(rep(1, n), c(0, 1.5), c(1000, .02)),
  poisson = groups(),
  session = R.version.string
)
write_json(out, "opt27_inla_R.json", digits = I(17), auto_unbox = TRUE)
