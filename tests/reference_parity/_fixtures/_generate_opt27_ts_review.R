# Time-series options on a second data set (review of 2026-12-28): gaps in a
# state-space series, exogenous columns with restricted deterministic terms, the
# criteria that leaps prints, counts with an exposure, and the prior that
# CausalImpact builds from prior.level.sd. Packages are run as black boxes.
# Data: opt27_ts_review_data.csv. Run: Rscript <this file>
.libPaths(c("~/.cache/statspai-refs/Rlib", "~/.statspai-rlib-pc-ts1", "~/.statspai-rlib-pc-ts2",
  "~/.statspai-rlib-pc-ts3", .libPaths()))
suppressPackageStartupMessages({ library(jsonlite); library(KFAS); library(leaps); library(urca)
  library(tsDyn); library(glarma); library(CausalImpact); library(cccp) })
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
setwd(dirname(normalizePath(f)))
quiet <- function(e) { sink(nullfile()); on.exit(sink()); suppressWarnings(suppressMessages(force(e))) }
D <- read.csv("opt27_ts_review_data.csv"); n <- nrow(D)
pk <- c("KFAS", "leaps", "urca", "tsDyn", "glarma", "CausalImpact", "bsts", "cccp")
out <- list(versions = c(list(R = R.version.string),
  sapply(pk, function(p) as.character(packageVersion(p)), simplify = FALSE)))

# ---- the best subset of each size: what summary() of regsubsets prints --------------
y <- D$a; e <- as.numeric(ar.ols(y, order.max = 5, aic = FALSE)$resid)
L <- function(v, k) sapply(1:k, function(j) c(rep(NA, j), head(v, -j)))
W <- data.frame(y = y, a = L(y, 2), e = L(e, 2)); W <- W[stats::complete.cases(W), ]
s <- summary(regsubsets(y ~ ., W, nbest = 1))
out$leaps <- s[c("bic", "cp", "adjr2", "rss")]

# ---- ARMA(2, 1) plus noise from its stationary law, three dates missing --------------
phi <- c(.5, .3); r <- ARMAacf(ar = phi, lag.max = 2); P <- 1.2 / (1 - sum(phi * r[2:3])) * toeplitz(r[1:2])
m <- SSModel(D$bm ~ -1 + SSMcustom(Z = matrix(c(1, -.4), 1), T = matrix(c(phi, 1, 0), 2, byrow = TRUE), R = matrix(c(1, 0), 2),
  Q = matrix(1.2), a1 = c(0, 0), P1 = P, P1inf = matrix(0, 2, 2)), H = .3)
k <- KFS(m); at <- c(1, 21, 22, 78, n)
out$gaps <- list(at = at - 1, loglik = as.numeric(logLik(m)), filtered = unname(k$att[at, ]), smoothed = unname(k$alphahat[at, ]))

# ---- Johansen: exogenous columns with a restricted constant and a restricted trend ----
Z <- as.matrix(D[, c("l1", "l2", "l3")]); du <- as.matrix(D[, c("x1", "x2")])
out$johansen <- lapply(c(rc = "const", rt = "trend"), function(ec) {
  j <- ca.jo(Z, type = "trace", ecdet = ec, K = 2, spec = "transitory", dumvar = du)
  H <- matrix(c(1, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1), 4, 3)
  a <- quiet(alrtest(j, A = diag(3)[, 1:2], r = 1)); b <- quiet(blrtest(j, H = H, r = 1))
  list(trace = rev(j@teststat), H = H, alpha = c(a@teststat, a@pval[1]), beta = c(b@teststat, b@pval[1])) })

# ---- a threshold on another series with ties, two lags in both regimes -------------------
m <- quiet(setar(D$b, m = 2, mL = 2, mH = 2, thVar = c(D$z[2:n], D$z[n]), trim = .15))
out$setar <- list(th = as.numeric(getTh(m)), b = unname(coef(m)[1:6]), ssr = deviance(m))

# ---- counts with an exposure, residuals divided by the mean ---------------------------------
g <- quiet(glarma(D$cnt, cbind(one = 1, x1 = D$x1), offset = D$off, type = "Poi", method = "NR", residuals = "Score",
  thetaLags = 1, maxit = 500, grad = 1e-10))
out$glarma <- list(delta = as.numeric(g$delta), loglik = as.numeric(logLik(g)))

# ---- prior.level.sd: the prior of the level's innovation in the model CausalImpact returns ---
x <- zoo::zoo(cbind(D$a, D$b)); y0 <- D$a[1:120]
prior <- function(v) { set.seed(1); p <- CausalImpact(x, c(1, 120), c(121, n),
    model.args = list(niter = 20, prior.level.sd = v))$model$bsts.model$state.specification[[1]]$sigma.prior
  c(p$prior.guess, p$prior.df, p$upper.limit) }
out$level <- list(sd = c(.1, .003), prior = lapply(c(.1, .003), prior))

# ---- risk budgets: cccp::rp minimises w'Sw / 2 - sum(b log w); the weights add up to one after scaling ---
S <- cov(D[, c("a", "b", "c", "x1", "x2")]); b <- c(.4, .25, .15, .1, .1)
r <- rp(rep(1, 5), S, b, optctrl = ctrl(trace = FALSE, maxiters = 200L, abstol = 1e-14, reltol = 1e-14, feastol = 1e-14))
w <- drop(getx(r)); out$budgets <- list(b = b, w = w / sum(w))
write(toJSON(out, digits = NA, auto_unbox = TRUE), "opt27_ts_review.json")
