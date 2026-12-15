# Portfolio references: quadprog, FRAPO, PerformanceAnalytics.
# Reads portfolio_returns.csv, writes portfolio_parity.json, both beside this file.
suppressMessages({
  library(quadprog); library(FRAPO); library(PerformanceAnalytics)
  library(xts); library(jsonlite)
})
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE)))
n <- function(v) as.numeric(unlist(v))
d <- read.csv(file.path(here, "portfolio_returns.csv"))
R <- as.matrix(d[, c("A", "B", "C", "D", "E")])
S <- cov(R); mu <- colMeans(R); N <- ncol(R); one <- rep(1, N)
qp <- function(D, A, b, meq) solve.QP(D * 1e4, rep(0, N), A, b, meq = meq)$solution
out <- list()
# ------------------------------------------------------------ mean-variance
out$gmv <- qp(S, cbind(one, diag(N)), c(1, rep(0, N)), 1)
out$gmv_shorts <- qp(S, cbind(one), 1, 1)
out$gmv_box <- qp(S, cbind(one, diag(N), -diag(N)), c(1, rep(.1, N), rep(-.35, N)), 1)
target <- mean(sort(mu, decreasing = TRUE)[1:3])
out$target <- target
out$efficient <- qp(S, cbind(one, mu, diag(N)), c(1, target, rep(0, N)), 2)
out$efficient_shorts <- qp(S, cbind(one, mu), c(1, target), 2)
rf <- 1e-4
tan <- qp(S, cbind(mu - rf, diag(N)), c(1e-3, rep(0, N)), 1)
out$tangency <- tan / sum(tan)
md <- qp(S, cbind(sqrt(diag(S)), diag(N)), c(1e-2, rep(0, N)), 1)
out$max_diversification <- md / sum(md)
# ------------------------------------------------------------------- FRAPO
P <- rbind(100, 100 * apply(1 + R, 2, cumprod))
lp <- function(o) n(Weights(o))
out$maxdd <- lp(PMaxDD(P, MaxDD = .08))
out$avedd <- lp(PAveDD(P, AveDD = .03))
out$cdar <- lp(PCDaR(P, alpha = .95, bound = .06))
out$mincdar <- lp(PMinCDaR(P, alpha = .95))
w <- c(.3, .1, .25, .2, .15)
out$w <- w
out$dr <- dr(w, S); out$cr <- cr(w, S); out$rhow <- rhow(w, S)
out$tdc_lower <- tdc(R, method = "EmpTC", lower = TRUE, k = 30)
out$tdc_upper_evt <- tdc(R, method = "EVT", lower = FALSE, k = 30)
# ---------------------------------------------------- PerformanceAnalytics
x <- xts(as.matrix(d), as.Date("2020-01-01") + seq_len(nrow(d)))
X <- x[, colnames(R)]
out$sd_contrib <- n(StdDev(X, weights = w, portfolio_method = "component")$contribution)
for (m in c("gaussian", "modified")) {
  v <- VaR(X, p = .95, weights = w, portfolio_method = "component", method = m)
  e <- ES(X, p = .95, weights = w, portfolio_method = "component", method = m)
  out[[paste0("var_", m)]] <- list(total = n(v[[1]]), contribution = n(v[[2]]))
  out[[paste0("es_", m)]] <- list(total = n(e[[1]]), contribution = n(e[[2]]))
}
b <- x[, "bench"]; y <- x[, "B"]; f <- 1e-4
out$perf <- list(
  annual_return = n(Return.annualized(y, scale = 252)),
  annual_volatility = n(StdDev.annualized(y, scale = 252)),
  sharpe_ratio = n(SharpeRatio(y, Rf = f, FUN = "StdDev")),
  annual_sharpe_ratio = n(SharpeRatio(y, Rf = f, FUN = "StdDev")) * sqrt(252),
  sortino_ratio = n(SortinoRatio(y, MAR = f)),
  downside_deviation = n(DownsideDeviation(y, MAR = f)),
  max_drawdown = n(maxDrawdown(y)), calmar_ratio = n(CalmarRatio(y, scale = 252)),
  average_drawdown = n(AverageDrawdown(y)), pain_index = n(PainIndex(y)),
  ulcer_index = n(UlcerIndex(y)), omega_ratio = n(Omega(y, L = f)),
  tracking_error = n(TrackingError(y, b, scale = 252)),
  information_ratio = n(InformationRatio(y, b, scale = 252)),
  beta = n(CAPM.beta(y, b, Rf = f)), alpha = n(CAPM.alpha(y, b, Rf = f)),
  up_capture = n(UpDownRatios(y, b, method = "Capture", side = "Up")),
  down_capture = n(UpDownRatios(y, b, method = "Capture", side = "Down")),
  var_normal = n(VaR(y, p = .95, method = "gaussian")),
  var_modified = n(VaR(y, p = .95, method = "modified")),
  es_normal = n(ES(y, p = .95, method = "gaussian")),
  es_modified = n(ES(y, p = .95, method = "modified")))
out$versions <- sapply(c("quadprog", "FRAPO", "PerformanceAnalytics"),
                       function(k) as.character(packageVersion(k)))
write_json(out, file.path(here, "portfolio_parity.json"), digits = 15, auto_unbox = TRUE)
