# Options of the multivariate time-series functions that no comparison had used
# (2026-12-27). Packages are run as black boxes.
# Data: opt27_ts_data.csv, mts_varma_data.csv, tvp_var.csv, mgarch_data.csv,
# dec20_ts2_high.csv / _low.csv / _global.csv. Run: Rscript <this file>
.libPaths(c("~/.cache/statspai-refs/Rlib", "~/.statspai-rlib-pc-ts1", "~/.statspai-rlib-pc-ts2",
  "~/.statspai-rlib-pc-ts3", .libPaths()))
suppressPackageStartupMessages({ library(jsonlite); library(MTS); library(urca); library(KFAS)
  library(midasr); library(nnet); library(vars) })
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
setwd(dirname(normalizePath(f)))
quiet <- function(e) { sink(tempfile()); on.exit(sink()); suppressWarnings(force(e)) }
pk <- c("MTS", "urca", "KFAS", "midasr", "nnet", "vars")
out <- list(versions = c(list(R = R.version.string),
  sapply(pk, function(p) as.character(packageVersion(p)), simplify = FALSE)))
D <- read.csv("opt27_ts_data.csv"); M <- as.matrix(read.csv("mts_varma_data.csv"))
ll <- function(e) { e <- as.matrix(e); n <- nrow(e); S <- crossprod(e) / n
  -n / 2 * (ncol(e) * log(2 * pi) + log(det(S)) + ncol(e)) }

# ---- scalar components: another variable carries the unit weight --------------------
u <- M[, c("u1", "u2", "u3")]
sf <- quiet(MTS::SCMfit(u, matrix(c(1, 0, 1, 0, 1, 1), 3, 2), c(2, 1, 3)))
out$scm <- list(coef = sf$coef, se = sf$secoef, loglik = ll(sf$residuals), n = nrow(sf$residuals), sigma = sf$Sigma)

# ---- regression with VAR errors, without an intercept --------------------------------------
w <- M[, c("w1", "w2")]; xx <- M[, c("x1", "x2")]
m1 <- quiet(MTS::Mlm(w, xx, constant = FALSE, output = FALSE))
m2 <- quiet(MTS::VAR(m1$residuals, 2, include.mean = FALSE, output = FALSE))
rg <- quiet(MTS::REGts(w, 2, xx, include.mean = FALSE, par = c(m1$beta, m2$coef), fixed = matrix(1, 6, 2),
  se.par = 20 * c(m1$se.beta, m2$secoef)))
out$regts <- c(rg[c("beta", "se.beta", "Phi", "se.Phi", "Sigma")], list(loglik = ll(rg$residuals), n = nrow(rg$residuals)))

# ---- Cholesky volatility: other start of the recursive regressions ------------------------
Y <- as.matrix(read.csv("mgarch_data.csv")[, c("r1", "r2", "r3")])
ch <- quiet(MTS::MCholV(Y, size = 50)); k <- nrow(ch$bt); rows <- c(1, 2, 50, k)
out$chol <- list(n = nrow(ch$Sigma.t), k = k, rows = rows, bt = ch$bt[rows, ], betat = ch$betat[rows, ])

# ---- criteria for the number of factors, eigenvalues of prcomp (composed) ------------------
X <- as.matrix(cbind(D[, c("y1", "y2", "y3", "x1", "x2", "r1", "r2", "r3")], sweep(D[, c("y1", "y2", "x1")]^2, 2, c(3, 5, 7), "/")))
X <- scale(X)[1:60, ]; T <- nrow(X); N <- ncol(X); lam <- prcomp(X)$sdev^2 * (T - 1) / T / N
V <- sum(lam) - c(0, cumsum(lam)); r <- 0:4; g <- (N + T) / (N * T)
out$apca <- list(ic1 = log(V[r + 1]) + r * g * log(1 / g), ic2 = log(V[r + 1]) + r * g * log(min(N, T)),
  ic3 = log(V[r + 1]) + r * log(min(N, T)) / min(N, T))

# ---- Johansen with exogenous columns: rank statistics and both restrictions on them ---------
Z <- as.matrix(read.csv("var_dynamic_data.csv")[1:120, c("p", "q", "r")]); dum <- as.matrix(D[1:120, c("x1", "x2")])
jo <- ca.jo(Z, type = "trace", ecdet = "none", K = 3, spec = "transitory", dumvar = dum)
H <- matrix(c(1, -1, 0, 0, 0, 1), 3, 2); A <- diag(3)[, 1:2]
b <- quiet(blrtest(jo, H = H, r = 1)); a <- quiet(alrtest(jo, A = A, r = 1))
out$johansen <- list(H = H, A = A, trace = rev(jo@teststat), beta = list(stat = b@teststat, p = b@pval[1]),
  alpha = list(stat = a@teststat, p = a@pval[1]))

# ---- conjugate prior of a VAR, one prior variance per row (composed) -------------------------
yy <- as.matrix(D[, c("y2", "y3")]); n <- nrow(yy)
XX <- cbind(yy[2:(n - 1), ], yy[1:(n - 2), ], 1); Yy <- yy[3:n, ]; v0 <- c(.5, 2, .1, .3, 50); b0 <- matrix(0, 5, 2)
prec <- diag(1 / v0) + crossprod(XX); bn <- solve(prec, crossprod(XX, Yy)); df0 <- 6; S0 <- diag(c(.7, .7))
Sn <- S0 + crossprod(Yy) - t(bn) %*% prec %*% bn; dfn <- df0 + nrow(Yy)
out$conjugate <- list(v0 = v0, coef = bn, sigma = Sn / (dfn - 3), sd = sqrt(outer(diag(solve(prec)), diag(Sn)) / (dfn - 3)))

# ---- VAR with drifting coefficients, one innovation variance per equation --------------------
T1 <- as.matrix(read.csv("tvp_var.csv")); n <- nrow(T1)
X1 <- cbind(T1[1:(n - 1), ], 1); C0 <- 25
like <- function(p, y, both = FALSE) { q <- exp(p[2])
  mod <- SSModel(y ~ -1 + SSMregression(~ -1 + X1, Q = diag(q, 4), a1 = rep(0, 4), P1 = diag(C0 + q, 4)), H = exp(p[1]))
  if (both) return(KFS(mod, smoothing = "state")); -as.numeric(logLik(mod)) }
out$common <- list(C0 = C0, eq = lapply(1:3, function(i) { y <- T1[2:n, i]; best <- NULL
  for (s in c(-8, -5, -3)) { o <- optim(c(0, s), like, y = y, control = list(reltol = 1e-15, maxit = 5000))
    for (j in 1:3) o <- optim(o$par, like, y = y, control = list(reltol = 1e-15, maxit = 5000))
    if (is.null(best) || o$value < best$value) best <- o }
  k <- like(best$par, y, TRUE)
  list(par = exp(best$par), loglik = -best$value, last = k$alphahat[n - 1, ], mid = k$alphahat[60, ]) }))

# ---- MIDAS lag matrix of the first low-frequency periods -----------------------------------------
hi <- read.csv("dec20_ts2_high.csv")$x; low <- 20
out$mls <- list(n_low = low, X = unname(midasr::mls(hi[1:(3 * low)], 0:4, 3)))

# ---- neural autoregression from given weights --------------------------------------------------------
y <- D$y1; m <- mean(y); s <- sd(y); z <- (y - m) / s; n <- length(z)
XN <- cbind(z[2:(n - 1)], z[1:(n - 2)]); st <- c(.1, -.2, .3, .2, .1, -.4, .05, .6, -.5)
nn <- nnet(XN, z[3:n], size = 2, decay = .1, linout = TRUE, Wts = st, trace = FALSE, maxit = 20000, reltol = 1e-15, abstol = 0)
for (i in 1:5) nn <- nnet(XN, z[3:n], size = 2, decay = .1, linout = TRUE, Wts = nn$wts, trace = FALSE, maxit = 20000, reltol = 1e-16, abstol = 0)
out$nnet <- list(start = st, center = m, spread = s, wts = nn$wts, value = nn$value, fitted = as.numeric(nn$fitted.values)[1:5])

# ---- a dominant unit of a global VAR is a VAR of its own ----------------------------------------------
G <- read.csv("dec20_ts2_global.csv"); one <- G[G$unit == G$unit[1], ]; one <- one[order(one$period), ]
v <- vars::VAR(one[, c("gdp", "inf")], p = 2, type = "const")
out$dominant <- list(unit = G$unit[1], coef = t(sapply(coef(v), function(m) m[, 1])), se = t(sapply(coef(v), function(m) m[, 2])))

# ---- order of subset models under the other criteria: AIC() of lm() ---------------------------------
y <- D$y1; e <- as.numeric(ar.ols(y, order.max = 6, aic = FALSE)$resid); lagm <- function(v, k) sapply(1:k, function(j) c(rep(NA, j), head(v, -j)))
W <- data.frame(y = y, a = lagm(y, 3), e = lagm(e, 3)); W <- W[stats::complete.cases(W), ]
sets <- unlist(lapply(1:6, function(k) combn(names(W)[-1], k, simplify = FALSE)), recursive = FALSE)
fits <- lapply(sets, function(s) lm(reformulate(s, "y"), W)); base <- AIC(lm(y ~ 1, W))
full <- summary(fits[[length(fits)]])$sigma^2
out$subsets <- lapply(1:6, function(k) { i <- which(lengths(sets) == k); i <- i[which.min(sapply(fits[i], deviance))]; m <- fits[[i]]
  list(size = k, terms = I(sets[[i]]), aic = AIC(m) - base, bic = BIC(m) - BIC(lm(y ~ 1, W)), adj_r2 = summary(m)$adj.r.squared,
       cp = deviance(m) / full - nrow(W) + 2 * (k + 1)) })
write(toJSON(out, digits = NA, auto_unbox = TRUE), "opt27_ts_multivariate.json")
