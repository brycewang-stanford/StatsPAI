# Options of the multivariate-volatility, count, long-memory, subset and factor
# functions that no comparison had used (2026-12-25). Packages are run as black
# boxes. Data: mgarch_data.csv, nonlinear_ts_data.csv, varma/hmm fixtures.
# Run: Rscript <this file>
.libPaths(c("~/.cache/statspai-refs/Rlib", "~/.statspai-rlib-pc-ts1",
            "~/.statspai-rlib-pc-ts2", "~/.statspai-rlib-pc-ts3", .libPaths()))
suppressPackageStartupMessages({
  library(jsonlite); library(rmgarch); library(MTS); library(depmixS4)
  library(glarma); library(fracdiff); library(leaps)
})
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f)); setwd(here)
quiet <- function(e) { sink(nullfile()); on.exit(sink()); suppressWarnings(suppressMessages(force(e))) }
pk <- c("rmgarch", "rugarch", "MTS", "depmixS4", "glarma", "fracdiff", "leaps")
out <- list(versions = c(list(R = R.version.string),
  sapply(pk, function(p) as.character(packageVersion(p)), simplify = FALSE)))
step <- function(name, e) {
  r <- tryCatch(quiet(e), error = function(e) { message(name, ": ", conditionMessage(e)); NULL })
  out[[name]] <<- r
}
D <- read.csv("nonlinear_ts_data.csv"); Y <- as.matrix(read.csv("mgarch_data.csv")[, c("r1", "r2", "r3")])
low <- function(M) M[lower.tri(M, diag = TRUE)]
dates <- c(1, 2, 3, 50, 400, 799, 800)

# ---- normal copula; univariate variance equations of the first step ------------
step("copula_normal", {
  us <- ugarchspec(variance.model = list(model = "sGARCH", garchOrder = c(1, 1)),
                   mean.model = list(armaOrder = c(0, 0)))
  cf <- cgarchfit(cgarchspec(multispec(replicate(3, us)), dccOrder = c(1, 1),
    distribution.model = list(copula = "mvnorm", method = "ML", time.varying = TRUE,
                              transformation = "parametric")), data = Y,
    fit.control = list(eval.se = FALSE))
  list(b = as.numeric(cf@mfit$coef), ll = likelihood(cf),
       H = as.numeric(sapply(dates, function(t) low(rcov(cf)[, , t]))), Qbar = low(cf@mfit$Qbar)) })
# ---- window of the local correlations of Tse and Tsui ---------------------------
step("tsetsui", {
  z <- dccPre(Y, include.mean = TRUE, p = 0)$sresi; r <- list(z = z)
  for (m in c(6, 10)) { g <- dccFit(z, type = "TseTsui", m = m)
    r[[paste0("m", m)]] <- list(b = as.numeric(g$estimates), R = g$rho.t[c(20, 400, 800), ]) }
  r })
step("mchdiag", {
  E <- scale(Y, scale = FALSE); w9 <- EWMAvol(Y, lambda = 0.96)
  num <- function(s) as.numeric(strsplit(trimws(sub(".*p-value:", "", s)), " +")[[1]])[1]
  sapply(c("3", "7"), function(m) { txt <- capture.output(MCHdiag(E, w9$Sigma.t, m = as.integer(m)))
    unname(sapply(grep("p-value", txt, value = TRUE), num)) }, simplify = FALSE) })
# ---- hidden Markov model with one standard deviation ------------------------------
step("hmm_common", {
  y <- read.csv("option_values_ts_dax.csv")$y
  m <- depmix(y ~ 1, nstates = 2, data = data.frame(y = y), family = gaussian(), instart = c(1, 0))
  # parameters: 2 initial, 4 transition, then (mean, sd) of each state
  ll <- function(u, init) { P <- plogis(u[1:2])
    as.numeric(logLik(setpars(m, c(init, 1 - P[1], P[1], P[2], 1 - P[2], u[3], exp(u[5]), u[4], exp(u[5]))))) }
  best <- NULL
  for (init in list(c(1, 0), c(0, 1))) for (s in 1:12) { set.seed(s)
    u <- c(rnorm(2, -2), quantile(y, runif(2)), log(sd(y)))
    o <- try(optim(u, ll, init = init, method = "BFGS", control = list(fnscale = -1, maxit = 500, reltol = 1e-14)), silent = TRUE)
    if (!inherits(o, "try-error") && (is.null(best) || o$value > best$value)) { best <- o; best$init <- init } }
  u <- best$par; opt <- list(eps = 1e-2, d = 5e-2, r = 5); g <- function(u) ll(u, best$init)
  for (i in 1:8) { H <- numDeriv::hessian(g, u, method.args = opt)
    u <- u - as.numeric(solve(H, numDeriv::grad(g, u, method.args = opt))) }
  nat <- function(u) c(u[3:4], exp(u[5]), plogis(u[1:2]))
  J <- numDeriv::jacobian(nat, u)
  list(init = best$init, par = nat(u), loglik = g(u),
       se = sqrt(diag(J %*% solve(-numDeriv::hessian(g, u, method.args = opt)) %*% t(J)))) })
# ---- glarma without a constant ------------------------------------------------------
step("glarma_nocons", {
  y <- D$gl_y[1:400]; X <- cbind(gl_x = D$gl_x[1:400])
  g <- glarma(y, X, thetaLags = 1:2, type = "Poi", method = "NR", residuals = "Pearson", maxit = 200, grad = 1e-12)
  list(delta = as.numeric(g$delta), loglik = as.numeric(logLik(g)), se = sqrt(diag(g$cov))) })
# ---- fractional noise from given shocks -----------------------------------------------
step("fracdiff_sim", { set.seed(1); e <- rnorm(60)
  list(e = e, x = as.numeric(fracdiff.sim(60, d = 0.3, innov = e)$series)) })
# ---- subsets of lags and of the residuals of a long autoregression ---------------------
step("arma_subsets", { y <- as.numeric(na.omit(D$tar)); r <- list()
  for (o in c(6, 12)) {
    n <- length(y); B <- embed(y, o + 1); e <- c(rep(NA, o), resid(lm(B[, 1] ~ B[, -1])))
    L <- function(x, k) c(rep(NA, k), x[1:(n - k)])
    Z <- sapply(1:4, function(k) L(y, k)); W <- sapply(1:3, function(k) L(e, k))
    ok <- complete.cases(Z, W); X <- cbind(Z, W)[ok, ]; v <- y[ok]
    s <- summary(regsubsets(X, v, nvmax = 5, nbest = 1))
    r[[as.character(o)]] <- list(n = sum(ok), rss = s$rss, bic = s$bic, cp = s$cp, adjr2 = s$adjr2) }
  r })
# ---- approximate factors: singular values of the panel ------------------------------------
step("pca", { set.seed(7); T <- 24; N <- 60
  X <- matrix(rnorm(T * 3), T) %*% matrix(rnorm(3 * N), 3) + matrix(rnorm(T * N), T) %*% diag(runif(N, .5, 2)) + 1
  one <- function(Z) { s <- svd(Z); ev <- s$d^2 / (N * T); V <- rev(cumsum(rev(ev)))[1:9]; k <- 0:8
    list(ev = ev, u = s$u[, 1:2], ic1 = log(V) + k * (N + T) / (N * T) * log(N * T / (N + T)),
         ic2 = log(V) + k * (N + T) / (N * T) * log(min(N, T)), ic3 = log(V) + k * log(min(N, T)) / min(N, T)) }
  C <- scale(X, scale = FALSE); s <- svd(C); fit <- s$u[, 1:2] %*% diag(s$d[1:2]) %*% t(s$v[, 1:2])
  sd2 <- sqrt(colMeans((C - fit)^2))
  list(X = X, none = one(X), series = one(C), refine = one(sweep(C, 2, sd2, "/"))) })
write(toJSON(out, digits = NA, auto_unbox = TRUE, na = "null", null = "null"), "option_values_ts2_R.json")
cat("done\n")
