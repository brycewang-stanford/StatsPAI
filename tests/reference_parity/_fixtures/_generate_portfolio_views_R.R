# References for sp.portfolio_frontier, sp.black_litterman, sp.entropy_pooling
# and sp.copula_opinion_pooling (tests/reference_parity/
# test_portfolio_views_parity.py) on portfolio_returns.csv. Packages are run
# as black boxes: fPortfolio (quadprog and Rglpk underneath), BLCOP 0.3.3
# (CRAN archive) and PortfolioAnalytics.
#   R_LIBS=~/.statspai-rlib-pc-nonpar2 Rscript _generate_portfolio_views_R.R <fixture dir>
suppressMessages({
  library(fPortfolio); library(BLCOP); library(PortfolioAnalytics); library(mvtnorm)
  library(jsonlite)
})
dir <- commandArgs(TRUE)[1]
d <- read.csv(file.path(dir, "portfolio_returns.csv"))
X <- as.matrix(d[, 1:5])
S <- cov(X); mu <- colMeans(X); J <- nrow(X)
out <- list(versions = list(
  R = R.version.string, fPortfolio = as.character(packageVersion("fPortfolio")),
  quadprog = as.character(packageVersion("quadprog")),
  Rglpk = as.character(packageVersion("Rglpk")),
  BLCOP = as.character(packageVersion("BLCOP")),
  PortfolioAnalytics = as.character(packageVersion("PortfolioAnalytics")),
  nloptr = as.character(packageVersion("nloptr")),
  mvtnorm = as.character(packageVersion("mvtnorm"))))

# -- efficient frontier (fPortfolio) -----------------------------------------
ts <- as.timeSeries(d[, 1:5])
front <- function(spec, constraints) {
  f <- portfolioFrontier(ts, spec, constraints)
  r <- getTargetRisk(f)
  list(weights = unname(getWeights(f)), target = unname(getTargetReturn(f)[, "mean"]),
       sigma = unname(r[, "Sigma"]), cvar = unname(r[, "CVaR"]))
}
s1 <- portfolioSpec(); setNFrontierPoints(s1) <- 12
out$frontier$long_only <- front(s1, "LongOnly")
s2 <- portfolioSpec(); setNFrontierPoints(s2) <- 12; setSolver(s2) <- "solveRshortExact"
out$frontier$shorts <- front(s2, "Short")
s3 <- portfolioSpec(); setNFrontierPoints(s3) <- 12
out$frontier$box <- front(s3, c("minW[1:5]=0.05", "maxW[1:5]=0.6"))
s4 <- portfolioSpec(); setType(s4) <- "CVaR"; setSolver(s4) <- "solveRglpk.CVAR"
setAlpha(s4) <- 0.05; setNFrontierPoints(s4) <- 12
out$frontier$cvar <- front(s4, "LongOnly")
mv <- minvariancePortfolio(ts, portfolioSpec(), "LongOnly")
out$frontier$gmv <- list(weights = unname(getWeights(mv)),
                         target = unname(getTargetReturn(mv)["mean"]))

# -- Black-Litterman ---------------------------------------------------------
P <- rbind(c(1, -1, 0, 0, 0), c(0, 0, 1, 0, 0.5))
q <- c(0.001, 0.0008)
conf <- c(2e5, 5e4)                      # BLCOP: confidence = 1 / view variance
bl <- function(tau, kappa, P, q, conf) {
  v <- BLViews(P, q, confidences = conf, assetNames = colnames(X))
  e <- posteriorEst(v, mu = mu, tau = tau, sigma = S, kappa = kappa)
  list(tau = tau, kappa = kappa, mean = unname(e@posteriorMean),
       cov = unname(e@posteriorCovar))
}
out$bl <- list(P = P, q = q, confidences = conf,
  blcop = list(bl(0.05, 0, P, q, conf), bl(0.5, 0, P, q, conf), bl(0.05, 1, P, q, conf),
               bl(0.05, 0.3, P, q, conf)),
  one_view = bl(0.05, 0, P[1, , drop = FALSE], q[1], conf[1]))
m <- PortfolioAnalytics::black.litterman(X, P, Mu = mu, Sigma = S, Views = q)
out$bl$meucci <- list(mean = c(m$BLMu), cov = unname(m$BLSigma))

# -- entropy pooling (PortfolioAnalytics::EntropyProg) -------------------------
p0 <- rep(1 / J, J)
one <- rep(1, J)
ep <- function(...) {
  capture.output(r <- EntropyProg(p0, ...))
  list(p = c(r$p_), converged = r$optimizationPerformance$converged)
}
out$entropy <- list(
  mean_view = ep(Aeq = rbind(one, X[, 1]), beq = c(1, 0.002)),
  two_means = ep(Aeq = rbind(one, X[, 1], X[, 4]), beq = c(1, 0.002, 0.0004)),
  ranking = ep(A = rbind(X[, 5] - X[, 4]), b = 0, Aeq = rbind(one), beq = 1),
  mean_and_variance = ep(A = rbind((X[, 2] - 0.0005)^2), b = 1.5e-4,
                         Aeq = rbind(one, X[, 2]), beq = c(1, 0.0005)),
  slack = ep(A = rbind(X[, 2] - X[, 1]), b = 0.01, Aeq = rbind(one, X[, 3]),
             beq = c(1, 0.001)))
pr <- seq(1, 2, length.out = J); pr <- pr / sum(pr)
capture.output(r <- EntropyProg(pr, Aeq = rbind(one, X[, 1]), beq = c(1, 0.002)))
out$entropy$prior <- list(prior = pr, p = c(r$p_))

# -- copula opinion pooling (BLCOP) --------------------------------------------
# COPPosterior draws the market scenarios and then the pooled view marginal at
# random. With confidence 0 the posterior scenarios are the market draws, so
# the same seed gives the market scenarios behind each posterior.
md <- mvdistribution("mvnorm", mean = mu, sigma = S)
vd <- list(distribution("norm", mean = 0.001, sd = 0.004))
pick <- matrix(c(1, -1, 0, 0, 0), 1)
cop <- function(conf, seed, n) {
  set.seed(seed)
  COPPosterior(md, COPViews(pick, vd, confidences = conf, assetNames = colnames(X)),
               numSimulations = n)@posteriorSims
}
n <- 500
market <- cop(0, 7, n)
out$cop <- list(pick = c(pick), view_mean = 0.001, view_sd = 0.004,
  market = unname(signif(market, 12)), post_full = unname(cop(1, 7, n)),
  post_half = unname(cop(0.5, 7, n)))
# Monte Carlo spread of the view-portfolio mean and sd over seeds, confidence 1
reps <- sapply(1:200, function(s) { z <- cop(1, 1000 + 100 * s, n) %*% c(pick)
                                    c(mean(z), sd(z)) })
out$cop$mc <- list(mean_of_mean = mean(reps[1, ]), sd_of_mean = sd(reps[1, ]),
                   mean_of_sd = mean(reps[2, ]), sd_of_sd = sd(reps[2, ]), reps = 200)
write(toJSON(out, digits = I(17), auto_unbox = TRUE), file.path(dir, "portfolio_views_R.json"))
