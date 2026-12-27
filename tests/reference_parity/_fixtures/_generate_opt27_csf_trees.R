# Single trees of grf's causal survival forest under every growing option.
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_csf_trees.R
# grf is used as a black box: the fitted trees come from get_tree(), the
# censoring-adjusted moments, the predictions and the variances from the
# returned object. A tree is random only through the rows it is given and the
# candidate variables; the rows are part of the output and mtry = 50 makes
# every variable a candidate, so the splits themselves are deterministic.
suppressPackageStartupMessages({library(grf); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
set.seed(20261227)
n <- 420
x1 <- round(rnorm(n), 2); x2 <- round(runif(n), 3)
e0 <- round(plogis(.6 * x1), 4); w <- rbinom(n, 1, e0)
T <- ceiling(rexp(n, exp(-1.2 + .6 * x1 - .5 * w)) * 20) / 20
C <- ceiling(rexp(n, .18) * 20) / 20
d <- data.frame(x1, x2, treat = w, time = pmin(T, C), event = as.integer(T <= C),
  e = e0, wt = round(rgamma(n, 2, 2) + .05, 4),
  cl = c(3, 8, 9, 14)[1 + (seq_len(n) %% 4)] * 100 + sample(1:15, n, TRUE))
write.csv(d, file.path(fx, "opt27_csf_trees.csv"), row.names = FALSE)
X <- as.matrix(d[, c("x1", "x2")])
grow <- function(..., trees = 6) causal_survival_forest(X, d$time, d$treat, d$event,
  W.hat = d$e, horizon = 4, num.trees = trees, mtry = 50, seed = 7, num.threads = 1, ...)
flat <- function(f, which = seq_len(f$`_num_trees`)) lapply(which, function(k) {
  t <- get_tree(f, k); nd <- t$nodes; leaf <- vapply(nd, function(z) z$is_leaf, TRUE)
  g <- function(key, z) if (is.null(z[[key]])) -1 else z[[key]]
  list(drawn = t$drawn_samples - 1, leaf = as.integer(leaf),
    var = vapply(nd, function(z) g("split_variable", z), 1),
    val = vapply(nd, function(z) if (z$is_leaf) 0 else z$split_value, 1),
    left = vapply(nd, function(z) g("left_child", z), 1),
    right = vapply(nd, function(z) g("right_child", z), 1),
    samples = lapply(nd, function(z) if (z$is_leaf) z$samples - 1 else numeric(0)))
})
one <- list(honesty = FALSE, ci.group.size = 1)
cfg <- list(
  base = one,
  survival_probability = c(one, target = "survival.probability"),
  weights = c(one, list(sample.weights = d$wt)),
  min_samples_leaf = c(one, min.node.size = 15),
  small_leaf = c(one, min.node.size = 1),
  split_alpha = c(one, alpha = .15),
  alpha_zero = c(one, alpha = 0),
  imbalance_penalty = c(one, imbalance.penalty = .003),
  unstabilized = c(one, stabilize.splits = FALSE),
  unstabilized_penalty = c(one, stabilize.splits = FALSE, imbalance.penalty = .01, alpha = .1),
  max_samples = c(one, sample.fraction = .8),
  weights_all = c(one, list(sample.weights = d$wt), stabilize.splits = FALSE,
    alpha = .02, min.node.size = 3),
  clusters = c(one, list(clusters = d$cl)),
  honest = list(ci.group.size = 1, sample.fraction = .7, honesty.fraction = .6),
  honest_small = list(ci.group.size = 1, sample.fraction = .6, honesty.fraction = .85,
    min.node.size = 2),
  honest_no_prune = list(ci.group.size = 1, sample.fraction = .6, honesty.fraction = .85,
    honesty.prune.leaves = FALSE, min.node.size = 2))
out <- lapply(cfg, function(a) { f <- do.call(grow, a)
  list(A = f$`_psi`$numerator, B = f$`_psi`$denominator, trees = flat(f)) })
# whole forests: out-of-bag predictions, variances and average effects
bags <- list(two = list(trees = 60), four = list(trees = 60, ci.group.size = 4,
    sample.fraction = .4, sample.weights = d$wt),
  no_prune = list(trees = 60, honesty.prune.leaves = FALSE, honesty.fraction = .7),
  cluster = list(trees = 60, clusters = d$cl),
  cluster_equal = list(trees = 60, clusters = d$cl, equalize.cluster.weights = TRUE),
  cluster_weight = list(trees = 60, clusters = d$cl, sample.weights = d$wt))
out$forests <- lapply(bags, function(a) { f <- do.call(grow, a)
  v <- predict(f, estimate.variance = TRUE)
  a1 <- average_treatment_effect(f); b <- best_linear_projection(f, X)
  list(A = f$`_psi`$numerator, B = f$`_psi`$denominator, trees = flat(f),
    ci_group_size = f$`_ci_group_size`, predictions = v$predictions,
    variance = v$variance.estimates, ate = unname(a1),
    scores = as.numeric(get_scores(f)), blp = b[, 1], blp_se = b[, 2]) })
out$grf <- as.character(packageVersion("grf"))
con <- gzfile(file.path(fx, "opt27_csf_trees_R.json.gz"), "w")
writeLines(toJSON(out, digits = 17, auto_unbox = TRUE), con); close(con)
