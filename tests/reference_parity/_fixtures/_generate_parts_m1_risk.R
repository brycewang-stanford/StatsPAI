# R reference for test_parts_m1_risk_parity.py: fitted return distributions and
# portfolio programmes, solved to the optimum.
#   R_LIBS=~/.cache/statspai-refs/Rlib:~/.statspai-rlib-pc-nonpar2 \
#     Rscript tests/reference_parity/_fixtures/_generate_parts_m1_risk.R
suppressMessages({library(jsonlite); library(numDeriv); library(fGarch)
                  library(GeneralizedHyperbolic); library(gld)})
fix <- "tests/reference_parity/_fixtures"
r <- read.csv(file.path(fix, "risk_tail_returns.csv"))$r
out <- list()

# --- maximum likelihood with package densities ---------------------------------
# optim first, then Newton steps until the gradient is flat
mle <- function(nll, start) {
  o <- list(par = start)
  for (k in 1:3) o <- optim(o$par, nll, method = "Nelder-Mead", control = list(reltol = 1e-14, maxit = 5000))
  p <- o$par
  for (k in 1:8) {
    s <- tryCatch(solve(hessian(nll, p), grad(nll, p)), error = function(e) 0 * p)
    if (nll(p - s) <= nll(p) + 1e-9) p <- p - s
  }
  list(par = p, loglik = -nll(p))
}
z <- 100 * r                                  # percent, for the optimiser
tail_of <- function(q, d, a, w = 60) {        # quantile and tail mean of a density
  v <- if (is.null(q)) uniroot(function(v) integrate(d, -Inf, v, rel.tol = 1e-12, subdivisions = 5000)$value - a,
                               c(-15, 0), tol = 1e-13)$root else q(a)
  es <- integrate(function(t) t * d(t), -Inf, v, rel.tol = 1e-12, subdivisions = 5000)$value / a
  c(v, es) / 100
}
laws <- list(
  std  = list(function(p, y) dstd(y, p[1], exp(p[2]), 2 + exp(p[3])),
              function(p) function(a) qstd(a, p[1], exp(p[2]), 2 + exp(p[3])), c(0, 0, .5)),
  sstd = list(function(p, y) dsstd(y, p[1], exp(p[2]), 2 + exp(p[3]), exp(p[4])),
              function(p) function(a) qsstd(a, p[1], exp(p[2]), 2 + exp(p[3]), exp(p[4])), c(0, 0, .5, 0)),
  ged  = list(function(p, y) dged(y, p[1], exp(p[2]), exp(p[3])),
              function(p) function(a) qged(a, p[1], exp(p[2]), exp(p[3])), c(0, 0, 0)),
  sged = list(function(p, y) dsged(y, p[1], exp(p[2]), exp(p[3]), exp(p[4])),
              function(p) function(a) qsged(a, p[1], exp(p[2]), exp(p[3]), exp(p[4])), c(0, 0, 0, 0)))
gh <- function(y, mu, ld, la, tb, lambda) { al <- exp(la)
  dghyp(y, mu = mu, delta = exp(ld), alpha = al, beta = al * tanh(tb), lambda = lambda) }
laws$ghyp <- list(function(p, y) gh(y, p[1], p[2], p[3], p[4], p[5]), NULL, c(0, 0, 0, 0, -.5))
laws$hyp  <- list(function(p, y) gh(y, p[1], p[2], p[3], p[4], 1), NULL, c(0, -.7, .3, 0))
laws$nig  <- list(function(p, y) gh(y, p[1], p[2], p[3], p[4], -.5), NULL, c(0, 0, 0, 0))
laws$hyp0 <- list(function(p, y) gh(y, p[1], p[2], p[3], 0, 1), NULL, c(0, -.7, .3))
laws$nig0 <- list(function(p, y) gh(y, p[1], p[2], p[3], 0, -.5), NULL, c(0, 0, 0))
laws$vg <- list(function(p, y) suppressMessages(ghyp::dghyp(y, ghyp::VG(lambda = exp(p[1]), psi = 2 * exp(p[1]),
             mu = p[2], sigma = exp(p[3]), gamma = p[4]))), NULL, c(.4, 0, 0, 0))
fit_law <- function(name, y, al = c(.01, .05)) {
  L <- laws[[name]]
  m <- mle(function(p) { v <- -sum(log(L[[1]](p, y))); if (is.finite(v)) v else 1e10 }, L[[3]])
  q <- if (is.null(L[[2]])) NULL else L[[2]](m$par)
  t_ <- sapply(al, function(a) tail_of(q, function(t) L[[1]](m$par, t), a))
  list(loglik = m$loglik + length(y) * log(100), k = length(m$par), var = t_[1, ], es = t_[2, ])
}
for (n in names(laws)) { out$fit[[n]] <- fit_law(n, z); cat(n, out$fit[[n]]$loglik, "\n") }
# generalised lambda distribution, FMKL and RS: tail mean from the quantile function
for (k in c("fmkl", "rs")) {
  st <- if (k == "fmkl") c(0, .7, -.1, -.1) else c(0, log(.23), log(.11), log(.11))
  full <- function(p) if (k == "fmkl") c(p[1], exp(p[2]), p[3], p[4]) else c(p[1], -exp(p[2]), -exp(p[3]), -exp(p[4]))
  nll <- function(p) { v <- -sum(log(dgl(z, full(p), param = k, inverse.eps = 1e-14))); if (is.finite(v)) v else 1e10 }
  m <- mle(nll, st); p <- full(m$par)
  q <- function(a) qgl(a, p, param = k)
  out$gld[[k]] <- list(loglik = m$loglik + length(z) * log(100), var = q(c(.01, .05)) / 100,
    es = sapply(c(.01, .05), function(a) integrate(q, 0, a, rel.tol = 1e-12, subdivisions = 5000)$value / a) / 100,
    params = p)
}
# rolling fits: windows of 300, refitted every second period
roll <- list(); keep <- NULL
for (i in 0:4) {
  if (i %% 2 == 0) keep <- fit_law("std", z[(i + 1):(i + 300)], .05)
  roll$var[i + 1] <- keep$var; roll$es[i + 1] <- keep$es
}
out$roll <- roll

# --- portfolios -----------------------------------------------------------------
X <- as.matrix(read.csv(file.path(fix, "portfolio_returns.csv"))[, 1:5]); N <- 5; TT <- nrow(X)
S <- cov(X); mu <- colMeans(X); w0 <- c(.3, .25, .2, .15, .1)
pr <- as.vector(X %*% w0)
out$weighted <- list(hist = unname(quantile(pr, .05)), hist_es = mean(pr[pr < quantile(pr, .05)]),
  normal = c(mean(pr) + qnorm(.05) * sd(pr), mean(pr) - dnorm(qnorm(.05)) / .05 * sd(pr)),
  roll = sapply(1:(TT - 100), function(i) unname(quantile(pr[i:(i + 99)], .05))))
suppressMessages(library(PerformanceAnalytics))
xx <- xts::xts(X, as.Date("2020-01-01") + 1:TT)
es <- ES(xx, p = .95, method = "historical", portfolio_method = "component", weights = w0)
out$hist_es <- list(component = list(es = es[[1]], n = es[[2]], pct = unname(es[[3]])),
  single = as.numeric(ES(xts::xts(pr, zoo::index(xx)), p = .95, method = "historical")),
  assets = as.vector(ES(xx, p = .95, method = "historical")))
va <- VaR(xx, p = .95, method = "historical", portfolio_method = "component", weights = w0)
out$hist_var <- list(var = as.numeric(va[[1]]), contribution = unname(va$contribution))

# equal risk contributions: the scaled log-barrier problem, Newton to the root
y <- 1 / sqrt(diag(S)) / sum(1 / sqrt(diag(S))) * 100
for (k in 1:100) { g <- S %*% y - 1 / y; y <- y - as.vector(solve(S + diag(1 / y^2), g)) }
out$parity <- list(newton = y / sum(y), frapo = unname(FRAPO::Weights(FRAPO::PERC(S, percentage = FALSE))))
# minimum tail dependence
V <- FRAPO::tdc(X, method = "EmpTC")
qp <- quadprog::solve.QP(2 * V, rep(0, N), cbind(1, diag(N)), c(1, rep(0, N)), meq = 1)$solution
qp <- qp / sqrt(diag(S)); out$mtd <- list(tdc = unname(V), weights = qp / sum(qp),
  frapo = unname(FRAPO::Weights(FRAPO::PMTD(X, percentage = FALSE))))
# smallest CVaR, and the highest mean with a CVaR limit: Rockafellar-Uryasev programmes
ru <- function(a, target = NULL) {              # w, t+, t-, u
  A <- cbind(X, 1, -1, diag(TT)); cv <- c(rep(0, N), 1, -1, rep(1 / (a * TT), TT))
  con <- rbind(A, c(rep(1, N), 0, 0, rep(0, TT))); dir <- c(rep(">=", TT), "=="); rhs <- c(rep(0, TT), 1)
  if (is.null(target)) s <- Rglpk::Rglpk_solve_LP(cv, con, dir, rhs, max = FALSE, control = list(canonicalize_status = TRUE))
  else s <- Rglpk::Rglpk_solve_LP(c(mu, 0, 0, rep(0, TT)), rbind(con, cv), c(dir, "<="), c(rhs, target), max = TRUE)
  list(weights = s$solution[1:N], value = s$optimum)
}
out$cvar <- list(min = ru(.05), limit = ru(.05, 0.018))
suppressMessages({library(ROI); library(ROI.plugin.symphony); library(PortfolioAnalytics)})
spec <- PortfolioAnalytics::portfolio.spec(assets = colnames(X))
spec <- PortfolioAnalytics::add.constraint(spec, type = "full_investment")
spec <- PortfolioAnalytics::add.constraint(spec, type = "long_only")
spec <- PortfolioAnalytics::add.objective(spec, type = "risk", name = "ES", arguments = list(p = .95))
pa <- tryCatch(PortfolioAnalytics::optimize.portfolio(xx, spec, optimize_method = "symphony"), error = function(e) {print(e); NULL})
if (!is.null(pa)) out$cvar$pa <- unname(pa$weights)
# quadratic utility, long only
u <- quadprog::solve.QP(4 * S, mu, cbind(1, diag(N)), c(1, rep(0, N)), meq = 1)
out$utility <- list(weights = u$solution, value = -u$value)
writeLines(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE), file.path(fix, "parts_m1_risk_R.json"))
