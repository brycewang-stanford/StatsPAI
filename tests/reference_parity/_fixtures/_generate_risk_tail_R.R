# References for sp.value_at_risk, sp.hill, sp.extremal_index, sp.rolling_var,
# sp.var_backtest and sp.compare_distributions
# (tests/reference_parity/test_risk_tail_parity.py). Packages are run as black
# boxes on risk_tail_returns.csv; entries under "definition" are the textbook
# rule written in base R, where no package states it.
#   R_LIBS=~/.statspai-rlib-pc-nonpar2 Rscript _generate_risk_tail_R.R <fixture dir>
suppressMessages({
  library(evir); library(evd); library(ReIns); library(texmex); library(MASS)
  library(PerformanceAnalytics); library(rugarch); library(GAS); library(ghyp)
  library(jsonlite)
})
dir <- commandArgs(TRUE)[1]
x <- read.csv(file.path(dir, "risk_tail_returns.csv"))$r
L <- -x
n <- length(x)
pdf(NULL)
out <- list(versions = list(
  R = R.version.string,
  evir = as.character(packageVersion("evir")), evd = as.character(packageVersion("evd")),
  ReIns = as.character(packageVersion("ReIns")), texmex = as.character(packageVersion("texmex")),
  MASS = as.character(packageVersion("MASS")),
  PerformanceAnalytics = as.character(packageVersion("PerformanceAnalytics")),
  rugarch = as.character(packageVersion("rugarch")), GAS = as.character(packageVersion("GAS")),
  ghyp = as.character(packageVersion("ghyp"))))

# -- value at risk ---------------------------------------------------------
alphas <- c(0.01, 0.05, 0.95, 0.99)
out$var$quantile <- lapply(alphas, function(a)
  sapply(1:9, function(t) unname(quantile(x, a, type = t))))
out$var$pa <- lapply(c(0.95, 0.99), function(p) list(
  p = p,
  hist_var = as.numeric(PerformanceAnalytics::VaR(x, p = p, method = "historical")),
  hist_es = as.numeric(PerformanceAnalytics::ES(x, p = p, method = "historical")),
  norm_var = as.numeric(PerformanceAnalytics::VaR(x, p = p, method = "gaussian")),
  norm_es = as.numeric(PerformanceAnalytics::ES(x, p = p, method = "gaussian"))))
# Student t by maximum likelihood (MASS), quantile and tail mean of the fit
ft <- fitdistr(x, "t", control = list(reltol = 1e-15, maxit = 5000))
m <- ft$estimate[["m"]]; s <- ft$estimate[["s"]]; df <- ft$estimate[["df"]]
out$var$t <- list(m = m, s = s, df = df, loglik = ft$loglik,
  var = sapply(c(0.01, 0.05), function(a) m + s * qt(a, df)),
  es = sapply(c(0.01, 0.05), function(a)
    integrate(function(p) m + s * qt(p, df), 0, a, rel.tol = 1e-13,
              subdivisions = 2000)$value / a))
# generalised Pareto tail of the losses beyond 0.015 (evir)
g <- evir::gpd(L, 0.015, control = list(reltol = 1e-15, maxit = 5000))
rm <- riskmeasures(g, c(0.99, 0.995))
out$var$gpd <- list(threshold = 0.015, xi = g$par.ests[["xi"]], beta = g$par.ests[["beta"]],
                    p = rm[, "p"], var = rm[, "quantile"], es = rm[, "sfall"])

# -- Hill ------------------------------------------------------------------
h <- evir::hill(L, option = "xi", start = 15, end = 200)
ha <- evir::hill(L, option = "alpha", start = 15, end = 200)
hq <- evir::hill(L, option = "quantile", p = 0.99, start = 15, end = 200)
out$hill$evir <- list(k = h$x, xi = h$y, alpha = ha$y, quantile_k = hq$x, quantile = hq$y)
A <- abs(x)[abs(x) > 0]             # ReIns needs positive data
hr <- ReIns::Hill(A)
out$hill$reins <- list(n = length(A), k = 15:200, xi = hr$gamma[15:200],
                       quantile = ReIns::Weissman.q(A, hr$gamma, p = 0.01)$Q[15:200])

# -- extremal index --------------------------------------------------------
us <- c(0.010, 0.015, 0.020)
out$exi$evd <- lapply(us, function(u) list(u = u,
  upper = sapply(0:4, function(r) evd::exi(L, u = u, r = r)),
  gains = sapply(0:4, function(r) evd::exi(x, u = u, r = r))))
out$exi$texmex <- sapply(us, function(u) texmex::extremalIndex(L, threshold = u)$EIintervals)
e <- evir::exindex(L, 20)
out$exi$evir <- list(block = 20, N = e[, "N"], K = e[, "K"], un = e[, "un"], theta = e[, 5],
                     theta_name = colnames(e)[5])

# -- rolling forecasts -------------------------------------------------------
W <- 250
roll <- function(f) sapply((W + 1):n, function(t) f(x[(t - W):(t - 1)]))
out$roll <- list(window = W)
for (p in c(0.95, 0.99)) {
  key <- sprintf("p%02d", round(100 * p))
  out$roll[[key]] <- list(
    hist_var = roll(function(w) as.numeric(PerformanceAnalytics::VaR(w, p = p, method = "historical"))),
    hist_es = roll(function(w) as.numeric(PerformanceAnalytics::ES(w, p = p, method = "historical"))),
    norm_var = roll(function(w) as.numeric(PerformanceAnalytics::VaR(w, p = p, method = "gaussian"))),
    norm_es = roll(function(w) as.numeric(PerformanceAnalytics::ES(w, p = p, method = "gaussian"))))
}
# RiskMetrics: integrated GARCH with omega = 0 and alpha1 = 0.06 (rugarch)
spec <- ugarchspec(variance.model = list(model = "iGARCH"),
                   mean.model = list(armaOrder = c(0, 0), include.mean = FALSE),
                   fixed.pars = list(omega = 0, alpha1 = 0.06))
sig <- as.numeric(sigma(ugarchfilter(spec, x)))
out$roll$ewma <- list(lam = 0.94, init = sig[1]^2, sigma = sig[(W + 1):n],
                      var05 = sig[(W + 1):n] * qnorm(0.05),
                      es05 = -sig[(W + 1):n] * dnorm(qnorm(0.05)) / 0.05)
# definition (Danielsson, Financial Risk Forecasting, Listings 8.5 / 8.15)
p <- 0.05
out$roll$definition <- list(
  hs_type1_var = roll(function(w) sort(w)[ceiling(W * p)]),
  hs_order_es = roll(function(w) mean(sort(w)[1:ceiling(W * p)])),
  normal0_var = roll(function(w) sd(w) * qnorm(p)),
  normal0_es = roll(function(w) -sd(w) * dnorm(qnorm(p)) / p))

# -- backtests ---------------------------------------------------------------
actual <- x[(W + 1):n]
bt <- function(alpha, v, a = actual) {
  r <- VaRTest(alpha, a, v)
  g <- BacktestVaR(a, v, alpha)
  list(alpha = alpha, expected = r$expected.exceed, actual = r$actual.exceed,
       uc = r$uc.LRstat, uc_p = r$uc.LRp, cc = r$cc.LRstat, cc_p = r$cc.LRp,
       gas_uc = unname(g$LRuc[1]), gas_uc_p = unname(g$LRuc[2]),
       gas_cc = unname(g$LRcc[1]), gas_cc_p = unname(g$LRcc[2]), gas_ae = g$AE)
}
out$backtest <- list(
  hist05 = bt(0.05, out$roll$p95$hist_var), norm05 = bt(0.05, out$roll$p95$norm_var),
  hist01 = bt(0.01, out$roll$p99$hist_var), norm01 = bt(0.01, out$roll$p99$norm_var),
  ewma05 = bt(0.05, out$roll$ewma$var05),
  const05 = bt(0.05, rep(-0.017, n), x), const01 = bt(0.01, rep(-0.03, n), x))
# normalised expected shortfall (definition, Danielsson Listing 8.17)
hit <- actual < out$roll$ewma$var05
out$backtest$ewma05$nes <- mean(actual[hit] / out$roll$ewma$es05[hit])

# -- distribution comparison (ghyp) --------------------------------------------
s <- stepAIC.ghyp(x, dist = c("ghyp", "hyp", "NIG", "VG", "t", "gauss"), symmetric = NULL,
                  silent = TRUE, control = list(reltol = 1e-14, maxit = 50000))
tab <- s$fit.table
out$compare <- list(
  model = as.character(tab$model), symmetric = tab$symmetric, llh = tab$llh, aic = tab$aic,
  lambda = tab$lambda, mu = tab$mu, sigma = tab$sigma, gamma = tab$gamma,
  converged = tab$converged, best = as.character(tab$model[1]),
  best_symmetric = tab$symmetric[1],
  var01 = sapply(s$all.models, function(f) qghyp(0.01, f)),
  es01 = sapply(s$all.models, function(f) ESghyp(0.01, f, distr = "return")),
  all_names = sapply(s$all.models, function(f) paste(ghyp.name(f, abbr = TRUE, skew.attr = TRUE))))
write(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
      file.path(dir, "risk_tail_R.json"))
