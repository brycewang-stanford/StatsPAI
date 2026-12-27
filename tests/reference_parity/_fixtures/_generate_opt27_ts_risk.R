# Options of the portfolio, tail-risk and event-study functions that no
# comparison had used (2026-12-27). Packages are run as black boxes.
# Data: opt27_ts_data.csv, event_study_returns.csv. Run: Rscript <this file>
.libPaths(c("~/.cache/statspai-refs/Rlib", "~/.statspai-rlib-pc-nonpar2", .libPaths()))
suppressPackageStartupMessages({ library(jsonlite); library(quadprog); library(evd); library(evir)
  library(PerformanceAnalytics) })
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
setwd(dirname(normalizePath(f)))
D <- read.csv("opt27_ts_data.csv"); X <- as.matrix(D[, c("r1", "r2", "r3")])
pk <- c("quadprog", "evd", "evir", "PerformanceAnalytics")
out <- list(versions = c(list(R = R.version.string),
  sapply(pk, function(p) as.character(packageVersion(p)), simplify = FALSE)))

# ---- frontier with an equality, a budget below one and an upper bound ----------
Z <- cbind(X, r4 = D$y2 / 100, r5 = D$y3 / 100)
S <- cov(Z); mu <- colMeans(Z); k <- 1e4   # solve.QP on a well scaled matrix
targets <- seq(-2e-4, 6e-4, length.out = 5)
qp <- function(target, budget, eq, eqb, up) {
  A <- cbind(rep(1, 5), mu * 1e3, eq, diag(5), -diag(5))
  w <- solve.QP(k * S, rep(0, 5), A, c(budget, target * 1e3, eqb, rep(0, 5), rep(-up, 5)), meq = 3)$solution
  list(w = w, sd = sqrt(drop(t(w) %*% S %*% w))) }
out$frontier <- list(targets = targets, rows = lapply(targets, qp, budget = .9, eq = c(1, 0, 2, 0, 1), eqb = .8, up = .5))
S <- cov(X)

# ---- utility of a portfolio that may leave part of the budget uninvested -------
m2 <- c(4e-4, -2e-4, 1e-4)
ut <- function(lambda, full) solve.QP(lambda * S * 1e4, m2 * 1e4, cbind(rep(-1, 3), diag(3)), c(-1, rep(0, 3)), meq = if (full) 1 else 0)$solution
out$utility <- list(mean = m2, lambda = c(3, 8, 30), part = lapply(c(3, 8, 30), ut, full = FALSE), full = lapply(c(3, 8, 30), ut, full = TRUE))

# ---- normal value at risk from given moments ----------------------------------------
w <- c(.5, .2, .3); S2 <- 1.7 * S + diag(c(1, 2, 3)) * 1e-5; xx <- xts::xts(X, as.Date("2020-01-01") + 1:nrow(X))
g <- function(p, fun) fun(xx, p = p, method = "gaussian", portfolio_method = "component", weights = w, mu = m2, sigma = S2, invert = FALSE)
v <- g(.99, PerformanceAnalytics::VaR); e <- g(.99, PerformanceAnalytics::ES)
out$moments <- list(w = w, mean = m2, cov = S2, var = -as.numeric(v[[1]]), es = -as.numeric(e[[1]]))

# ---- clusters of low values --------------------------------------------------------------
u <- -.004; r <- 3; cl <- evd::clusters(-D$r1, -u, r = r, cmax = TRUE)
out$clusters <- list(u = u, r = r, peaks = -as.numeric(cl), index = 1 / as.numeric(extremalIndex <- evd::exi(-D$r1, -u, r = r)))

# ---- the tail formula inside the threshold; the fit run to convergence --------------------
loss <- -D$r1; g0 <- evir::gpd(loss, threshold = .006)
nl <- function(p) { z <- loss[loss > .006] - .006; if (p[2] <= 0 || any(1 + p[1] * z / p[2] <= 0)) return(1e10)
  length(z) * log(p[2]) + (1 + 1 / p[1]) * sum(log1p(p[1] * z / p[2])) }
par <- g0$par.ests; for (i in 1:20) par <- optim(par, nl, control = list(reltol = 1e-16, maxit = 5000, parscale = abs(par)))$par
stopifnot(abs(nl(par) - g0$nllh.final) < 1e-3); g0$par.ests[] <- par
out$gpd <- list(par = unname(par), share = 1 - g0$p.less.thresh, p = c(.6, .7), risk = unname(evir::riskmeasures(g0, c(.6, .7))))

# ---- abnormal returns over windows of different length: lm() and predict() -----------------
E <- read.csv("event_study_returns.csv")
ev <- data.frame(id = sprintf("s%02d", 1:6), at = c(200, 214, 230, 251, 260, 245), days = c(0, 3, 7, 1, 12, 4))
one <- function(i, rhs) { s <- E[E$id == ev$id[i], ]; s <- s[order(s$date), ]; at <- ev$at[i]
  est <- s[(at - 120):(at - 11), ]; win <- s[(at - 1):(at + ev$days[i] + 2), ]
  m <- lm(as.formula(paste("ret ~", rhs)), est)
  # the forecast error of a sum: the sum over the window as one row of regressors
  X <- colSums(model.matrix(delete.response(terms(m)), win)); s2 <- summary(m)$sigma^2
  car <- sum(win$ret - predict(m, win)); se <- sqrt(s2 * nrow(win) + drop(t(X) %*% vcov(m) %*% X))
  c(car = car, se = se, p = 2 * pt(-abs(car / se), df.residual(m)), n_est = nobs(m), days = nrow(win)) }
ds <- sort(unique(E$date))
ev$event_date <- sapply(1:6, function(i) sort(E$date[E$id == ev$id[i]])[ev$at[i]])
ev$event_end <- sapply(1:6, function(i) sort(E$date[E$id == ev$id[i]])[ev$at[i] + ev$days[i]])
out$events <- ev
out$car_market <- lapply(1:6, one, rhs = "mkt"); out$car_factor <- lapply(1:6, one, rhs = "mkt + smb + hml")
out$car_mean <- lapply(1:6, one, rhs = "1")
write(toJSON(out, digits = NA, auto_unbox = TRUE), "opt27_ts_risk.json")
