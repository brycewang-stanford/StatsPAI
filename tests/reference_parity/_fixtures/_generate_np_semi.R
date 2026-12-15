# References for the nonparametric tests, semiparametric models, triangular
# and panel estimators and shape constraints (tests/reference_parity/
# test_np_semi_parity.py). Packages are run as black boxes; the parts marked
# "definition" are the formulas of the papers in base R.
#   Rscript _generate_np_semi.R <directory of the fixtures>
suppressMessages({library(np); library(multimode); library(npiv); library(quadprog)
                  library(jsonlite)})
options(np.messages = FALSE, digits = 17)
dir <- commandArgs(TRUE)[1]
set.seed(20261214)
n <- 80
r3 <- function(x) round(x, 3)
d <- data.frame(a = r3(rnorm(n)), b = r3(.3 + 1.2 * rnorm(n)), z = r3(runif(n, 0, 3)),
                g = rep(1:20, each = 4), t = rep(1:4, 20))
d$w <- r3(.4 * d$z^2 + rnorm(n))
eff <- rnorm(20)[d$g]
d$y <- r3(d$a - .5 * d$w + sin(2 * d$z) + .5 * rnorm(n))
v <- d$a + .8 * d$b - .5 * d$w
d$s <- r3(sin(v) + v + .4 * rnorm(n))
d$k <- as.integer(v + .5 * rnorm(n) * (1 + abs(v)) > 0)
d$inst <- r3(runif(n))
e <- rnorm(n)
d$d <- r3(pnorm(1.2 * qnorm(d$inst) + .7 * e))
d$h <- r3(sin(3 * d$d) + .4 * e + .3 * rnorm(n))
d$p <- r3(sin(d$a) + d$z^2 / 4 + eff + .3 * rnorm(n))
d$m <- r3(1 + sqrt(d$z) + .4 * rnorm(n))
write.csv(d, file.path(dir, "np_semi_data.csv"), row.names = FALSE)
out <- list()

# -- tests ---------------------------------------------------------------
bw <- function(x, h) npudensbw(data.frame(x), bws = h, bandwidth.compute = FALSE)
r <- npdeneqtest(data.frame(x = d$a), data.frame(x = d$b), bw.x = bw(d$a, .4),
                 bw.y = bw(d$b, .4), boot.num = 9)
out$deneq <- list(In = r$In, Tn = r$Tn)
out$unitest <- list(Srho = npunitest(d$a, d$b, bw.x = .4, bw.y = .5, boot.num = 9)$Srho)
out$crit <- lapply(1:3, function(k) bw.crit(d$z, k, tol = 1e-9))
m <- lm(y ~ a + w, data = d, x = TRUE, y = TRUE)
r <- npcmstest(model = m, xdat = d[, c("a", "w")], ydat = d$y, distribution = "asymptotic")
out$cms <- list(Jn = r$Jn, In = r$In, bw = r$bws$bw)
for (rt in c("lc", "ll")) {
  b <- npregbw(xdat = d[, c("a", "w")], ydat = d$y, bws = c(.5, .7), regtype = rt,
               bandwidth.compute = FALSE)
  out$sig[[rt]] <- sapply(1:2, function(j)
    npsigtest(b, boot.num = 9, index = j, pivot = FALSE)$In)
}

# -- semiparametric models -------------------------------------------------
for (rt in c("lc", "ll")) {
  b <- npplregbw(xdat = d[, c("a", "w")], ydat = d$y, zdat = d["z"], regtype = rt,
                 bws = matrix(c(.3, .4, .5), 3, 1), bandwidth.compute = FALSE)
  out$plreg[[rt]] <- unname(coef(npplreg(b)))
}
b <- npscoefbw(xdat = d[, c("a", "w")], ydat = d$y, zdat = d["z"], bws = .35,
               bandwidth.compute = FALSE)
s <- npscoef(b, betas = TRUE)
out$scoef <- list(coef = unname(coef(s)[1:5, ]), fitted = fitted(s)[1:5])
b <- npscoefbw(xdat = d[, c("a", "w")], ydat = d$y, zdat = d["z"], nmulti = 5,
               optim.reltol = 1e-14, optim.abstol = 1e-14, optim.maxit = 5000)
out$scoef$cv_bw <- b$bw
out$scoef$cv_value <- b$fval
for (mt in c("ichimura", "kleinspady")) {
  yy <- if (mt == "ichimura") d$s else d$k
  set.seed(1)
  b <- npindexbw(xdat = d[, c("a", "b", "w")], ydat = yy, method = mt, nmulti = 10,
                 optim.reltol = 1e-14, optim.abstol = 1e-14, optim.maxit = 5000)
  q <- npindex(b, gradients = TRUE)
  out$index[[mt]] <- list(beta = b$beta[-1], bw = b$bw, value = b$fval,
                          vcov = unname(vcov(q)[-1, -1]), fitted = fitted(q)[1:5])
}

# -- sieve instrumental variables --------------------------------------------
grid <- c(.1, .3, .5, .7, .9)
iv <- function(jd, js, kd, ks, knots) {
  f <- npiv(d$h, d$d, d$inst, X.eval = grid, J.x.degree = jd, J.x.segments = js,
            K.w.degree = kd, K.w.segments = ks, knots = knots, boot.num = 9)
  list(h = c(f$h), se = c(f$asy.se))
}
out$npiv <- list(poly34 = iv(3, 1, 4, 1, "uniform"), poly45 = iv(4, 1, 5, 1, "uniform"),
                 spline = iv(3, 2, 3, 4, "quantiles"))

# -- panel and triangular estimators: definition -------------------------------
x <- as.matrix(d[, c("a", "z")])
hh <- c(.8, .6)
panel <- function(half, P) t(sapply(1:n, function(i) {
  Z <- cbind(1, sweep(x, 2, x[i, ]))
  K <- dnorm(Z[, 2] / hh[1]) * dnorm(Z[, 3] / hh[2])
  S <- if (half) diag(sqrt(K)) %*% P %*% diag(sqrt(K)) else diag(K)
  solve(t(Z) %*% S %*% Z, t(Z) %*% S %*% d$p)
}))
J <- outer(d$g, d$g, "==") * 1
su <- .9; se <- .1
out$panel <- list(pooled = panel(FALSE, NULL)[1:5, ],
                  re = panel(TRUE, solve(se * diag(n) + su * J))[1:5, ])
# fixed effects: back-fitting of the likelihood equations of Henderson,
# Carroll and Li (2008) with y_it - y_i1, from the pooled fit
Sig <- solve(diag(3) + 1)
fit <- panel(FALSE, NULL)
for (it in 1:2000) {
  u <- d$p - fit[, 1]
  new <- fit
  for (i in 1:n) {
    Z <- cbind(1, sweep(x, 2, x[i, ]))
    K <- dnorm(Z[, 2] / hh[1]) * dnorm(Z[, 3] / hh[2])
    A <- matrix(0, 3, 3); B <- rep(0, 3)
    for (id in 1:20) {
      r <- which(d$g == id)
      ut <- u[r][-1] - u[r][1]
      score <- c(-sum(Sig %*% ut), Sig %*% ut)       # d loglik / d m(x_is)
      w <- c(sum(Sig), diag(Sig))
      for (s in 1:4) {
        zz <- Z[r[s], ]
        A <- A + K[r[s]] * w[s] * zz %o% zz
        B <- B + K[r[s]] * zz * (score[s] + w[s] * fit[r[s], 1])
      }
    }
    new[i, ] <- solve(A, B)
  }
  new[, 1] <- new[, 1] + mean(d$p - new[, 1])
  step <- max(abs(new - fit)); fit <- new
  if (step < 1e-13) break
}
out$panel$fe <- fit[1:5, ]
out$panel$fe_iterations <- it

# Su and Ullah (2008) at two points: local linear, all values of V
ll <- function(y, X, at, h) {
  Z <- cbind(1, sweep(X, 2, at))
  K <- apply(sweep(Z[, -1, drop = FALSE], 2, h, "/"), 1, function(u) prod(dnorm(u)))
  solve(t(Z) %*% (K * Z), t(Z) %*% (K * y))
}
W1 <- cbind(d$inst, d$b)
V <- d$d - sapply(1:n, function(i) ll(d$d, W1, W1[i, ], c(.3, 1))[1])
at <- rbind(c(.4, 0), c(.7, .5))
out$triangular <- t(apply(at, 1, function(p) rowMeans(sapply(1:n, function(i)
  ll(d$h, cbind(d$d, d$b, V), c(p, V[i]), c(.2, 1, .2))))[1:2]))

# -- shape constraints: quadratic program of Du, Parmeter and Racine (2013) ---
pt <- seq(min(d$z), max(d$z), length = 60)
h <- .15
U <- outer(pt, d$z, function(p, q) (q - p) / h)
K <- dnorm(U); s <- rowSums(K); A <- K / s
D <- K * U / h / s - A * (rowSums(K * U / h) / s)
X <- outer(c(.5, 1.5, 2.5), d$z, function(p, q) dnorm((q - p) / h)); X <- X / rowSums(X)
q1 <- solve.QP(diag(n), rep(1 / n, n), t(rbind(1, D %*% diag(d$m))), c(1, rep(0, 60)), 1)
q2 <- solve.QP(diag(n), rep(0, n), t(rbind(1, D)), c(0, -D %*% d$m), 1)
o <- order(d$z)
out$shape <- list(weights = n * q1$solution, distance = sum((q1$solution - 1 / n)^2),
                  curve = drop(X %*% (n * q1$solution * d$m)),
                  shifts = q2$solution, shift_distance = sum(q2$solution^2),
                  isoreg = isoreg(d$z[o], d$m[o])$yf)
out$versions <- c(R = as.character(getRversion()), sapply(
  c("np", "multimode", "npiv", "quadprog"), function(p) as.character(packageVersion(p))))
write(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = FALSE),
      file.path(dir, "np_semi_r.json"))
