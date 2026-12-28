#!/usr/bin/env Rscript
# Reference for tests/reference_parity/test_opt27_synth_review_R_parity.py, on
# the Proposition 99 panel that ships with StatsPAI. Composed from standard
# commands, because no package computes either quantity:
#
# * discos: what sp.geolift(method = "discos") and sp.synth(method = "discos")
#   compute from one observation per unit and period. quantile(type = 7) of each
#   unit's own path, simplex weights by quadprog::solve.QP. R DiSCos needs
#   individual-level data and is another estimator.
# * bsts_gap: KFAS, local level plus regression with N(0, tau^2) coefficients,
#   and one pre-period without an observation of the treated unit.
#
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_synth_review.R
suppressPackageStartupMessages({library(quadprog); library(KFAS); library(numDeriv); library(jsonlite)})
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
d <- read.csv(file.path(here, "../../../src/statspai/datasets/data/california_prop99.csv"))
Y <- tapply(d$cigsale, list(round(d$year), d$state), identity)
pre <- as.numeric(rownames(Y)) < 1989
donors <- c("Colorado", "Connecticut", "Montana", "Nebraska", "Nevada", "Ohio", "Texas", "Utah")
y <- Y[, "California"]; X <- Y[, donors]; J <- length(donors)

q <- function(v) quantile(v, (1:100) / 101, type = 7, names = FALSE)
Q <- apply(X[pre, ], 2, q); t0 <- q(y[pre])
w <- solve.QP(2 * crossprod(Q), 2 * drop(crossprod(Q, t0)), cbind(1, diag(J)),
              c(1, rep(0, J)), meq = 1)$solution
effect <- q(y[!pre]) - drop(apply(X[!pre, ], 2, q) %*% w)
out <- list(donors = donors, discos = list(att = mean(effect), w = as.list(setNames(w, donors)),
                                           effect = effect))

few <- donors[1:3]; gap <- "1977"
sdp <- function(v) { v <- v[!is.na(v)]; sqrt(mean((v - mean(v))^2)) }
seen <- y; seen[gap] <- NA; seen[!pre] <- NA
unit <- sdp(seen); sx <- apply(X[pre, few], 2, sdp)
df <- data.frame(yy = seen / unit, sweep(X[, few], 2, sx, "/"))
model <- function(p) {
  s <- exp(2 * p)
  SSModel(yy ~ SSMtrend(1, Q = list(matrix(s[2]))) +
            SSMregression(reformulate(few), data = df, Q = matrix(0, 3, 3), P1 = diag(s[3], 3),
                          P1inf = matrix(0, 3, 3)), H = matrix(s[1]), data = df)
}
nll <- function(p) -as.numeric(logLik(model(p)))
fits <- lapply(list(c(-1, -1, -1), c(-2, -2, 0), c(-1, -3, -3)), function(s)
  optim(s, nll, method = "L-BFGS-B", lower = c(-14, -14, log(1e-4)), upper = c(3, 3, log(1e2)),
        control = list(factr = 10, pgtol = 0, maxit = 5000)))
p <- fits[[which.min(vapply(fits, `[[`, 0, "value"))]]$par
on <- p > -10                       # a variance of zero stays at its bound
part <- function(q) { v <- p; v[on] <- q; nll(v) }
for (i in 1:8) p[on] <- p[on] - solve(hessian(part, p[on]), grad(part, p[on]))   # flat top
k <- KFS(model(p), smoothing = c("state", "mean"))
out$bsts_gap <- list(donors = few, period = as.integer(gap), unit = unit, sd = exp(p),
                     slope = max(abs(grad(part, p[on]))),
                     beta = unname(k$alphahat[nrow(X), few]) * unit / unname(sx),
                     att = mean(y[!pre] - k$muhat[!pre, 1] * unit))
P <- c("quadprog", "KFAS", "numDeriv")
out$versions <- lapply(setNames(nm = P), function(p) as.character(packageVersion(p)))
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE),
           file.path(here, "opt27_synth_review_R.json"))
print(out$discos$att); print(w); str(out$bsts_gap)
