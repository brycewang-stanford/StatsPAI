# R references of test_dec20_design1_parity.py.
#
#   R_LIBS=~/.statspai-rlib-pc-design1 \
#     Rscript tests/reference_parity/_fixtures/_generate_dec20_design1_R.R
#
# Reads the dec20_design1_*.csv files next to this script (written by
# _generate_dec20_design1_data.py) and writes dec20_design1_R.json.
#
# Packages (versions are stored in the fixture): banditsCI, bandit, mvtnorm,
# estimatr, lmtest, DeclareDesign, randomizr from CRAN; mixtureSPRT from
# GitHub (erik-giertz/mixtureSPRT, commit 65eb0762); the switchback
# functions of the companion code of Bojinov, Simchi-Levi and Zhao
# (github.com/jinglongzhao/DASE, commit 44d34919), downloaded at run time and
# not redistributed. All are run as black boxes.
suppressMessages({
  library(jsonlite); library(banditsCI); library(bandit); library(mvtnorm)
  library(estimatr); library(lmtest); library(DeclareDesign); library(randomizr)
  library(mixtureSPRT)
})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("--file=", "", args[grep("--file=", args)]))
rd <- function(name) read.csv(file.path(here, paste0("dec20_design1_", name, ".csv")))
out <- list()

# ---------------------------------------------------------------------------
# 1. sp.adaptive_inference: banditsCI scores, estimate and variance
# ---------------------------------------------------------------------------
d <- rd("adaptive")
A <- nrow(d); K <- 3
ws <- d$arm + 1; yobs <- d$reward
probs <- as.matrix(d[, paste0("prob_", 0:2)])
balwts <- calculate_balwts(ws, probs)
ind <- outer(ws, 1:K, "==") * 1
# plug-in of the AIPW score: the arm's mean over earlier periods (0 before
# the arm was first assigned)
run_sum <- apply(ind * yobs, 2, function(v) c(0, cumsum(v)[-A]))
run_n <- apply(ind, 2, function(v) c(0, cumsum(v)[-A]))
mu_hat <- ifelse(run_n > 0, run_sum / pmax(run_n, 1), 0)
aipw <- aw_scores(yobs = yobs, ws = ws, balwts = balwts, K = K, mu_hat = mu_hat)
ipw <- aw_scores(yobs = yobs, ws = ws, balwts = balwts, K = K)
arm_rows <- function(scores, weights) {
  t(sapply(1:K, function(k) {
    pol <- matrix(0, A, K); pol[, k] <- 1
    h <- weights(k)
    e <- aw_estimate(scores = scores, policy = pol, evalwts = h)
    v <- aw_var(scores = scores, estimate = e, policy = pol, evalwts = h)
    c(estimate = e, variance = v)
  }))
}
out$adaptive <- list(
  n = A,
  # evaluation weights sqrt(e_t(w)), AIPW scores
  aipw = arm_rows(aipw, function(k) sqrt(probs[, k])),
  # uniform weights, IPW scores; aw_var divides by A^2 (no A / (A - 1))
  ipw = arm_rows(ipw, function(k) rep(1, A)),
  mean = t(sapply(1:K, function(k) {
    y <- yobs[ws == k]; c(estimate = mean(y), variance = var(y) / length(y))
  }))
)

# ---------------------------------------------------------------------------
# 2. sp.bandit_allocate: probability that each arm is best
# ---------------------------------------------------------------------------
b <- rd("bandit")
# mvtnorm's quasi-Monte Carlo integral; its own error estimate is stored
p_best_normal <- function(m, s) {
  k <- length(m)
  if (k == 2) {
    p <- pnorm((m[1] - m[2]) / sqrt(sum(s^2)))
    return(list(p = c(p, 1 - p), error = c(0, 0)))
  }
  r <- sapply(1:k, function(i) {
    mu <- m[i] - m[-i]
    sig <- matrix(s[i]^2, k - 1, k - 1) + diag(s[-i]^2)
    set.seed(1)
    v <- pmvnorm(lower = rep(0, k - 1), upper = rep(Inf, k - 1), mean = mu,
                 sigma = sig,
                 algorithm = GenzBretz(maxpts = 2e6, abseps = 1e-9, releps = 0))
    c(as.numeric(v), attr(v, "error"))
  })
  list(p = r[1, ], error = r[2, ])
}
cases <- list()
for (cs in unique(b$case)) {
  s <- b[b$case == cs, ]
  n <- as.numeric(tapply(s$y, s$arm, length)); x <- as.numeric(tapply(s$y, s$arm, sum))
  m <- x / n
  if (startsWith(cs, "bern")) {
    cases[[cs]] <- list(model = "bernoulli", n = n, x = x,
                        thompson = as.numeric(best_binomial_bandit(x, n)))
  } else {
    within <- sum(tapply(s$y, s$arm, function(v) sum((v - mean(v))^2)))
    pooled <- sqrt(within / (nrow(s) - length(n)))
    cases[[cs]] <- list(model = "gaussian", n = n, mean = m, pooled_sd = pooled,
                        thompson_sigma1 = p_best_normal(m, 1 / sqrt(n)),
                        thompson_pooled = p_best_normal(m, pooled / sqrt(n)))
  }
}
out$bandit <- cases

# ---------------------------------------------------------------------------
# 3. sp.cuped: pooled slope by lm, estimatr on the adjusted outcome
# ---------------------------------------------------------------------------
cu <- rd("cuped")
tidy1 <- function(fit, term) {
  r <- tidy(fit); r <- r[r$term == term, ]
  list(estimate = r$estimate, se = r$std.error, df = r$df, pvalue = r$p.value,
       ci = c(r$conf.low, r$conf.high))
}
cuped_ref <- function(y, d, covs, cl = NULL, theta = NULL) {
  X <- as.matrix(cu[, covs, drop = FALSE])
  if (is.null(theta)) theta <- unname(coef(lm(cu[[y]] ~ X))[-1])
  dat <- data.frame(d = cu[[d]], cl = cu$cl, raw = cu[[y]],
                    adj = cu[[y]] - as.numeric(scale(X, scale = FALSE) %*% theta))
  f <- function(v) if (is.null(cl)) difference_in_means(reformulate("d", v), dat) else
    difference_in_means(reformulate("d", v), dat, clusters = cl)
  list(theta = theta, adjusted = tidy1(f("adj"), "d"), raw = tidy1(f("raw"), "d"))
}
out$cuped <- list(
  one = cuped_ref("y", "d", "pre1"),
  two = cuped_ref("y", "d", c("pre1", "pre2")),
  fixed_theta = cuped_ref("y", "d", c("pre1", "pre2"), theta = c(0.8, 0.25)),
  cluster = cuped_ref("yc", "dc", c("pre1", "pre2"), cl = "cl"),
  lin = tidy1(lm_lin(y ~ d, covariates = ~ pre1 + pre2, data = cu), "d"),
  lin_cluster = tidy1(lm_lin(yc ~ dc, covariates = ~ pre1 + pre2, data = cu,
                             clusters = cl), "dc")
)

# ---------------------------------------------------------------------------
# 4. sp.msprt / sp.msprt_lambda: mixtureSPRT, known sigma, paired stream
# ---------------------------------------------------------------------------
ms <- rd("msprt")
x0 <- ms$y[ms$d == 0]; y1 <- ms$y[ms$d == 1]
# mixtureSPRT tests mean(x) - mean(y) = theta (its output with theta = 0.2
# is ours with theta0 = -0.2 when the arms are passed the other way round),
# so the treated stream goes in as x
one_msprt <- function(theta, tau, sigma) {
  m <- mSPRT.default(x = y1, y = x0, sigma = sigma, tau = tau, theta = theta,
                     distribution = "normal", alpha = 0.05)
  list(theta = theta, tau = tau, sigma = sigma, spr = m$spr,
       n_rejection = m$n.rejection, decision = m$decision)
}
out$msprt <- list(
  null0 = one_msprt(0, 0.4, 1.5),
  null_shift = one_msprt(0.2, 0.4, 1.5),
  wide_tau = one_msprt(0, 1.2, 1.5),
  running_difference = cumsum(y1 - x0) / seq_along(x0)
)

# ---------------------------------------------------------------------------
# 5. sp.switchback / sp.switchback_design: the authors' companion code
# ---------------------------------------------------------------------------
dase_sha <- "44d349190b7d47d6c848d36f9237bbee9f1a2f65"
dase <- tempfile("dase"); dir.create(dase)
for (f in c("Experiment_setup", "Experiment4_SpecialCases_HypothesisTesting.R")) {
  download.file(sprintf("https://raw.githubusercontent.com/jinglongzhao/DASE/%s/%s",
                        dase_sha, f), file.path(dase, f), quiet = TRUE)
}
# keep the function definitions only; the scripts' simulations are not run
load_functions <- function(path) {
  for (e in parse(path)) {
    is_fun <- is.call(e) && as.character(e[[1]]) %in% c("<-", "=") &&
      is.call(e[[3]]) && identical(e[[3]][[1]], as.name("function"))
    if (is_fun) eval(e, envir = globalenv())
  }
}
load_functions(file.path(dase, "Experiment_setup"))
load_functions(file.path(dase, "Experiment4_SpecialCases_HypothesisTesting.R"))
# the line of the companion script that writes down the optimal design
opt_line <- grep("^\\s*randomization.points = c\\(1,seq", readLines(
  file.path(dase, "Experiment4_SpecialCases_HypothesisTesting.R")), value = TRUE)[1]
sw <- rd("switchback")
sb <- list()
for (cs in unique(sw$case)) {
  s <- sw[sw$case == cs, ]
  time.horizon <- nrow(s); p.lag.length <- s$m[1]
  points <- which(s$randomize == 1)
  est <- generate_estimator(points, s$treat, s$y, p.lag.length)
  item <- list(m = p.lag.length, n_periods = time.horizon, points = points,
               estimate = est)
  if (startsWith(cs, "opt")) {
    eval(parse(text = opt_line))  # sets randomization.points
    item$optimal_points_of_the_script <- randomization.points
    v2 <- generate_variance_UB_OPTDesign(points, s$treat, s$y, p.lag.length, 2)
    v1 <- generate_variance_UB_OPTDesign(points, s$treat, s$y, p.lag.length, 1)
    item$variance_bound_2 <- v2
    item$variance_bound_1 <- v1
    item$neyman_pvalue <- my_neyman_test(points, s$treat, s$y, est, 2)
  }
  sb[[cs]] <- item
}
out$switchback <- sb
# the optimal design for other horizons and carryover orders
grid <- list()
for (tm in list(c(12, 2), c(40, 5), c(120, 1), c(96, 4), c(60, 15))) {
  time.horizon <- tm[1]; p.lag.length <- tm[2]
  eval(parse(text = opt_line))
  grid[[sprintf("T%d_m%d", tm[1], tm[2])]] <- randomization.points
}
out$switchback_design <- grid

# ---------------------------------------------------------------------------
# 6. sp.nnest: lmtest::jtest and lmtest::coxtest
# ---------------------------------------------------------------------------
pe <- rd("postest")
m1 <- lm(ly ~ x1 + x2, pe); m2 <- lm(ly ~ z1 + z2, pe)
tab <- function(t) lapply(as.list(as.data.frame(unclass(t)[1:4])), as.numeric)
out$nnest <- list(jtest = tab(jtest(m1, m2)), coxtest = tab(coxtest(m1, m2)),
                  df_j = c(m1$df.residual - 1, m2$df.residual - 1))

# ---------------------------------------------------------------------------
# 7. sp.declare_design / sp.redesign: DeclareDesign on the same data
# ---------------------------------------------------------------------------
dd <- rd("declare")
design <- declare_model(data = dd) +
  declare_inquiry(ATE = mean(Y1 - Y0)) +
  declare_estimator(Y ~ Z, inquiry = "ATE", label = "plain") +
  declare_estimator(Y ~ Z + X, inquiry = "ATE", label = "adjusted")
run <- as.data.frame(run_design(design))
out$declare <- lapply(split(run, run$estimator), function(r) list(
  estimand = r$estimand, estimate = r$estimate, se = r$std.error, df = r$df,
  pvalue = r$p.value, ci = c(r$conf.low, r$conf.high)))
N <- 30; tau <- 0.3; prob <- 0.5
param <- declare_model(N = N, U = rnorm(N), potential_outcomes(Y ~ tau * Z + U)) +
  declare_inquiry(ATE = mean(Y_Z_1 - Y_Z_0)) +
  declare_assignment(Z = complete_ra(N, prob = prob)) +
  declare_measurement(Y = reveal_outcomes(Y ~ Z)) +
  declare_estimator(Y ~ Z, inquiry = "ATE")
grid_of <- function(designs) {
  if (inherits(designs, "design")) designs <- list(designs)
  unname(lapply(designs, function(x) attr(x, "parameters")))
}
out$redesign <- list(
  crossed = grid_of(redesign(param, N = c(30, 60, 90), tau = c(0.1, 0.3))),
  paired = grid_of(redesign(param, N = c(30, 60), tau = c(0.1, 0.3), .expand = FALSE)),
  single = grid_of(redesign(param, prob = 0.4))
)

# ---------------------------------------------------------------------------
# 8. sp.randomize / sp.random_sample: what the design fixes in randomizr
# ---------------------------------------------------------------------------
blocks <- rep(c("a", "b", "c"), c(10, 20, 7))
clusters <- rep(1:12, each = 3); cl_blocks <- rep(c("u", "v"), c(15, 21))
pu <- ifelse(blocks == "a", .5, ifelse(blocks == "b", .1, .3))
# the range of the arm counts of each block over 400 assignments, and the
# exact assignment probabilities of the declaration
count_range <- function(draw, by, arms) {
  set.seed(1)
  tabs <- replicate(400, {
    z <- factor(draw(), levels = arms); as.vector(table(by, z))
  })
  lv <- sort(unique(by))
  list(blocks = lv, arms = arms,
       min = matrix(apply(tabs, 1, min), length(lv)),
       max = matrix(apply(tabs, 1, max), length(lv)))
}
probs_of <- function(decl, by) {
  pm <- decl$probabilities_matrix
  unname(as.matrix(aggregate(pm, list(by), function(v) v[1])[, -1, drop = FALSE]))
}
ra <- list(
  block_prob = c(count_range(function() block_ra(blocks, block_prob = c(.3, .75, .5)),
                             blocks, 0:1),
                 list(prob = probs_of(declare_ra(blocks = blocks,
                                                 block_prob = c(.3, .75, .5)), blocks))),
  block_m = count_range(function() block_ra(blocks, block_m = c(2, 15, 3)), blocks, 0:1),
  block_m_each = count_range(function() block_ra(
    blocks, block_m_each = rbind(c(2, 3, 5), c(10, 5, 5), c(1, 1, 5)),
    conditions = 0:2), blocks, 0:2),
  block_prob_each = c(count_range(function() block_ra(
    blocks, block_prob_each = rbind(c(.2, .3, .5), c(.5, .25, .25), c(.4, .2, .4)),
    conditions = 0:2), blocks, 0:2),
    list(prob = probs_of(declare_ra(blocks = blocks, block_prob_each = rbind(
      c(.2, .3, .5), c(.5, .25, .25), c(.4, .2, .4))), blocks))),
  prob_unit = count_range(function() block_ra(blocks, prob_unit = pu), blocks, 0:1),
  block_default = count_range(function() block_ra(blocks), blocks, 0:1),
  complete = count_range(function() complete_ra(37, prob = 0.3), rep("all", 37), 0:1),
  complete_3 = count_range(function() complete_ra(
    37, prob_each = c(.2, .3, .5), conditions = 0:2), rep("all", 37), 0:2),
  cluster = count_range(function() cluster_ra(clusters, prob = 0.4),
                        rep("all", 36), 0:1),
  block_cluster = count_range(function() block_and_cluster_ra(
    blocks = cl_blocks, clusters = clusters), cl_blocks, 0:1)
)
rs <- list(
  strata_n = count_range(function() strata_rs(blocks, strata_n = c(2, 3, 1)),
                         blocks, 0:1),
  strata_prob = count_range(function() strata_rs(
    blocks, strata_prob = c(.3, .25, 1 / 7)), blocks, 0:1),
  complete_n = count_range(function() complete_rs(100, n = 30), rep("all", 100), 0:1),
  complete_prob = count_range(function() complete_rs(7, prob = .3), rep("all", 7), 0:1),
  cluster_n = count_range(function() cluster_rs(clusters, n = 4), rep("all", 36), 0:1),
  complete_prob_exact = declare_rs(N = 7, prob = .3)$probabilities_vector[1]
)
out$randomizr <- list(randomize = ra, random_sample = rs)

pk <- c("banditsCI", "bandit", "mvtnorm", "estimatr", "lmtest", "DeclareDesign",
        "randomizr", "mixtureSPRT")
out$versions <- c(list(R = R.version.string),
                  setNames(lapply(pk, function(p) as.character(packageVersion(p))), pk),
                  list(mixtureSPRT_commit = "65eb0762b671ace3258d2a20a503fe6913cb8e42",
                       DASE_commit = dase_sha))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           file.path(here, "dec20_design1_R.json"))
cat("wrote dec20_design1_R.json\n")
