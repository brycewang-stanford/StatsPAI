# Survival models: option values (test_option_values_survival_parity.py)
#   Rscript tests/reference_parity/_fixtures/_generate_option_values_survival_R.R
#
# No program fits these, so the likelihoods are written out:
# * Weibull and Gompertz hazards with a normal random intercept, whose late
#   entries are conditioned on given the random effect ("conditional") or after
#   averaging over it ("marginal").  The integral is a trapezoid sum over a wide
#   grid, which is exact to rounding for a normal weight.
# * The discrete-time hazard with gamma heterogeneity: robust and clustered
#   variances.
# Newton steps on Richardson derivatives (numDeriv); robust = G / (G - 1) times
# the outer product of the group scores.
suppressMessages({library(numDeriv); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
out <- list()

finish <- function(ll_groups, start, keep) {
  f <- function(v) sum(ll_groups(v))
  v <- optim(start, function(v) -f(v), method = "BFGS",
             control = list(maxit = 500, reltol = 1e-14))$par
  for (i in 1:8) v <- v - solve(hessian(f, v), grad(f, v))
  V <- solve(-hessian(f, v))
  # what is left of the Newton step, in standard errors
  left <- max(abs(V %*% grad(f, v)) / sqrt(diag(V)))
  cat("remaining step", left, "\n")
  stopifnot(left < 2e-7)  # rounding in the differences
  U <- jacobian(ll_groups, v)
  list(b = v, V = V, U = U, ll = f(v))
}
sandwich <- function(fit, cluster) {
  s <- rowsum(fit$U, cluster)
  g <- nrow(s)
  g / (g - 1) * fit$V %*% crossprod(s) %*% fit$V
}

## ---- shared normal frailty with late entry
d <- read.csv(file.path(fx, "survival_models_data.csv"))
X <- cbind(1, d$x1, d$x2)
g <- factor(d$g)
sup <- tapply(d$sup, g, function(s) s[1])
z <- seq(-9, 9, length.out = 361)
w <- dnorm(z) * (z[2] - z[1])
shapes <- list(
  weibull = list(logh = function(t, a) a + (exp(a) - 1) * log(t),
                 H = function(t, a) t^exp(a)),
  gompertz = list(logh = function(t, a) a * t,
                  H = function(t, a) (exp(a * t) - 1) / a),
  exponential = list(logh = function(t, a) 0 * t, H = function(t, a) t))
frailty <- function(dist, rule) function(v) {
  p <- length(v)
  a <- if (dist == "exponential") 0 else v[4]
  sigma <- exp(v[p] / 2)
  eta <- drop(X %*% v[1:3])
  s <- shapes[[dist]]
  Ht <- s$H(d$t, a)
  H0 <- if (rule == "none") 0 * Ht else s$H(d$t0, a)
  own <- if (rule == "conditional") Ht - H0 else Ht
  A <- rowsum(d$e * (eta + s$logh(d$t, a)), g)[, 1]
  D <- rowsum(d$e, g)[, 1]
  B <- rowsum(exp(eta) * own, g)[, 1]
  B0 <- rowsum(exp(eta) * H0, g)[, 1]
  u <- sigma * z
  mix <- function(M) {            # log of the weighted sum of exp(M)
    top <- apply(M, 1, max)
    top + log((exp(M - top) %*% w)[, 1])
  }
  out <- A + mix(outer(D, u) - outer(B, exp(u)))
  if (rule == "marginal") out <- out - mix(-outer(B0, exp(u)))
  out
}
for (dist in names(shapes)) for (rule in c("none", "conditional", "marginal")) {
  start <- if (dist == "exponential") c(-1, .3, .5, -1) else c(-1, .3, .5, .1, -1)
  fit <- finish(frailty(dist, rule), start)
  p <- length(fit$b)
  # the variance component itself, not its logarithm
  J <- diag(p); J[p, p] <- exp(fit$b[p])
  b <- fit$b; b[p] <- exp(b[p])
  se <- function(V) sqrt(diag(J %*% V %*% J))
  out[[paste("frailty", dist, rule, sep = "_")]] <- list(
    b = b, oim = se(fit$V), robust = se(sandwich(fit, levels(g))),
    cluster = se(sandwich(fit, sup)), ll = fit$ll)
}

## ---- discrete-time hazard with gamma heterogeneity
d <- read.csv(file.path(fx, "discrete_hazard_sim.csv"))
grp <- d$id %% 40
tmax <- max(d$gweeks)
gamma_ll <- function(v) {
  base <- exp(v[4] * log(seq_len(tmax)))
  cum <- c(0, cumsum(base))
  r <- exp(v[1] + v[2] * d$x1 + v[3] * d$x2)
  S <- function(k) (1 + exp(v[5]) * r * cum[k + 1])^(-exp(-v[5]))
  ifelse(d$gexit == 1, log(S(d$gweeks - 1) - S(d$gweeks)), log(S(d$gweeks)))
}
fit <- finish(gamma_ll, c(-1.5, .4, -.5, 0.1, -1))
out$gamma_log <- list(b = fit$b, oim = sqrt(diag(fit$V)),
  robust = sqrt(diag(sandwich(fit, d$id))),
  cluster = sqrt(diag(sandwich(fit, grp))), ll = fit$ll)

write_json(out, file.path(fx, "option_values_survival_R.json"),
           digits = I(17), auto_unbox = TRUE, pretty = TRUE)
