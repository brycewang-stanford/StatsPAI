# A gaussian outcome with three exchangeable effects: four hyperparameters, the
# first size at which sp.inla uses a central composite design by default.
# exact: composed from base R. The field is conjugate given the four standard
#   deviations, and those are integrated by the trapezoidal rule on their logs.
# rinla: the central composite design of R-INLA itself, for scale. Its mode search does
#   not repeat to the last digit: two runs differ by up to 0.002 in these numbers;
#   the exact values repeat byte for byte.
# poisson: R-INLA on the Poisson groups of opt27_inla.csv, distance to the exact
#   integral of opt27_inla_R.json in posterior sds.
# Run from this folder: Rscript _generate_opt27_inla_ccd.R
.libPaths(c(.libPaths(), "~/.cache/statspai-refs/Rlib"))
suppressMessages({library(INLA); library(jsonlite)})
inla.setOption(num.threads = "1:1")
lam <- -log(.01) # P(sd > 1) = .01: an exponential prior on every sd

draw <- function(seed) {
  set.seed(seed)
  n <- 70
  g <- sample(0:5, n, TRUE); h <- sample(0:4, n, TRUE); q <- sample(0:6, n, TRUE)
  x <- round(rnorm(n), 6)
  y <- 1 + .3 * x + .8 * rnorm(6)[g + 1] + .5 * rnorm(5)[h + 1] + .3 * rnorm(7)[q + 1] + rnorm(n)
  data.frame(set = seed, y = round(y, 6), x, g, h, q)
}
exact <- function(d, step) {
  Z <- lapply(d[c("g", "h", "q")], function(v) outer(v, sort(unique(v)), "==") * 1)
  H <- cbind(1, d$x, do.call(cbind, Z))
  k <- sapply(Z, ncol); HH <- crossprod(H); Hy <- drop(crossprod(H, d$y)); yy <- sum(d$y^2)
  e <- seq(-1, 1, by = step / 4)          # log sd of the error, well determined
  s <- seq(-8, 2.5, by = step)            # log sds of the effects
  G <- as.matrix(expand.grid(e, s, s, s))
  keep <- seq_len(2 + k[1] + k[2])
  R <- apply(G, 1, function(t) {
    tau <- exp(-2 * t)
    U <- chol(tau[1] * HH + diag(c(0, 1e-3, rep(tau[2:4], k))))
    r <- tau[1] * Hy; w <- backsolve(U, r, transpose = TRUE); m <- backsolve(U, w)
    lp <- nrow(d) / 2 * log(tau[1]) + sum(k * log(tau[2:4])) / 2 - sum(log(diag(U))) -
      .5 * (tau[1] * yy - sum(w^2)) - lam * sum(exp(t)) + sum(t)
    c(lp, m[keep], diag(chol2inv(U))[keep])
  })
  p <- exp(R[1, ] - max(R[1, ])); p <- p / sum(p)
  M <- R[1 + keep, ]; V <- R[1 + length(keep) + keep, ]
  m <- drop(M %*% p)
  list(mean = unname(m), sd = unname(sqrt(drop((V + M^2) %*% p) - m^2)))
}
pc <- list(prec = list(prior = "pc.prec", param = c(1, .01)))
design <- function(d) {
  m <- inla(y ~ x + f(g, model = "iid", hyper = pc) + f(h, model = "iid", hyper = pc) + f(q, model = "iid", hyper = pc),
            data = d, control.family = list(hyper = pc), control.inla = list(int.strategy = "ccd"))
  r <- m$summary.random
  list(mean = c(m$summary.fixed$mean, r$g$mean, r$h$mean), sd = c(m$summary.fixed$sd, r$g$sd, r$h$sd))
}
seeds <- as.integer(strsplit(Sys.getenv("SEEDS", "1,2,3,4,5"), ",")[[1]])
sets <- lapply(seeds, draw)
write.csv(do.call(rbind, sets), "opt27_inla_ccd.csv", row.names = FALSE)
out <- list(versions = list(R = R.version.string, INLA = as.character(packageVersion("INLA"))))
for (d in sets) {
  a <- exact(d, .5); b <- exact(d, .4) # the two steps tell the error of the rule
  out$sets[[as.character(d$set[1])]] <- list(exact = b, rinla = design(d),
    step_error = max(abs(a$mean - b$mean) / b$sd, abs(a$sd / b$sd - 1)))
}
d <- read.csv("opt27_inla.csv"); r <- fromJSON("opt27_inla_R.json")$poisson
hn <- "expression: sd = exp(-0.5*log_precision); return(log(2)-0.918938533204672742-0.5*sd*sd+log(sd)-log(2));"
m <- inla(count ~ 1 + f(g, model = "iid", hyper = list(prec = list(prior = hn))), data = d, family = "poisson",
          control.fixed = list(prec.intercept = .1), inla.mode = "classic",
          control.inla = list(strategy = "laplace", int.strategy = "grid", dz = .25, diff.logdens = 25, control.vb = list(enable = FALSE)))
e <- m$summary.random$g
out$poisson <- list(mean = max(abs(e$mean - r$mean) / r$sd), sd = max(abs(e$sd / r$sd - 1)))
write_json(out, "opt27_inla_ccd_R.json", digits = I(17), auto_unbox = TRUE)
