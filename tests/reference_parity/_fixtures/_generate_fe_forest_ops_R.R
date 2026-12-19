#!/usr/bin/env Rscript
# Reference numbers for sp.cate_pretrend_test, sp.forest_group_effects and
# sp.forest_policy_tree on a causal forest with two-way fixed effects.
#
#   Rscript tests/reference_parity/_fixtures/_generate_fe_forest_ops_R.R
#
# Reads _fixtures/fe_forest_ops.csv, writes _fixtures/fe_forest_ops_R.json.
#
# None of these numbers depends on the forest when the groups are supplied
# and the variance is the imputation ("bjs") one:
# * pre-trend regression on untreated cells: fixest::feols, clustered by unit;
# * group ATTs: didimputation::did_imputation with one weight column per
#   group (Borusyak, Jaravel and Spiess imputation estimator and its
#   standard error);
# * policy tree: policytree::policy_tree (exact search) on the fitting
#   half's imputation scores, priced on the other half by did_imputation
#   with the rule's cells as weights;
# * support diagnostics: FNN::knnx.dist and base R on the effect modifiers.
suppressMessages({
  library(fixest)
  library(didimputation)
  library(policytree)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
d <- read.csv(file.path(here, "fe_forest_ops.csv"))

# ---------------------------------------------------------------- pre-trends
u <- d[d$d == 0, ]
u$rel <- ifelse(u$cohort > 0, u$time - u$cohort, NA)
lead_names <- c()
for (g in c("hi", "lo")) for (k in 1:2) {
  nm <- paste0(g, "_m", k)
  u[[nm]] <- as.numeric(u$grp == g & !is.na(u$rel) & u$rel == -k)
  lead_names <- c(lead_names, nm)
}
wald <- function(b, V, R) {
  r <- R %*% b
  drop(t(r) %*% solve(R %*% V %*% t(R)) %*% r)
}
pretrend <- function(fml) {
  m <- feols(fml, u, cluster = ~unit)
  b <- coef(m)[lead_names]
  V <- vcov(m)[lead_names, lead_names]
  R_equal <- rbind(c(-1, 0, 1, 0), c(0, -1, 0, 1))
  list(
    coef = as.list(b), se = as.list(se(m)[lead_names]),
    joint_zero = wald(b, V, diag(4)), equal_across_groups = wald(b, V, R_equal),
    n_obs = nobs(m), n_clusters = length(unique(u$unit))
  )
}
rhs <- paste(lead_names, collapse = " + ")
pre <- list(
  common = pretrend(as.formula(paste("y ~", rhs, "| unit + time"))),
  by_group = pretrend(as.formula(paste("y ~", rhs, "| unit + time^grp"))),
  common_z = pretrend(as.formula(paste("y ~", rhs, "+ z | unit + time")))
)

# ----------------------------------------------------------------- group ATT
d$w_hi <- as.numeric(d$d == 1 & d$grp == "hi")
d$w_lo <- as.numeric(d$d == 1 & d$grp == "lo")
d$w_all <- as.numeric(d$d == 1)
bjs <- function(data, wtr, first_stage = NULL) {
  r <- as.data.frame(did_imputation(
    data, yname = "y", gname = "cohort", tname = "time", idname = "unit",
    wtr = wtr, first_stage = first_stage
  ))
  out <- lapply(seq_len(nrow(r)), function(i)
    list(estimate = r$estimate[i], se = r$std.error[i]))
  names(out) <- r$term
  out
}
groups <- list(
  none = bjs(d, c("w_hi", "w_lo", "w_all")),
  z = bjs(d, c("w_hi", "w_lo", "w_all"), first_stage = ~ z | unit + time)
)
groups$n_rows <- list(hi = sum(d$w_hi), lo = sum(d$w_lo))

# --------------------------------------------------------------- policy tree
impute <- function(half) {
  fs <- feols(y ~ 1 | unit + time, half[half$d == 0, ])
  tr <- half[half$d == 1, ]
  tr$score <- tr$y - predict(fs, newdata = tr)
  tr
}
policy <- function(cost, depth) {
  fit <- impute(d[d$train == 1, ])
  ev_half <- d[d$train == 0, ]
  ev <- impute(ev_half)
  leaf <- max(10, floor(0.05 * nrow(ev)))
  X <- as.matrix(fit[, c("x1", "x2")])
  tree <- policy_tree(X, cbind(0, fit$score - cost), depth = depth,
                      split.step = 1, min.node.size = leaf)
  pi_fit <- predict(tree, X) - 1
  pi_ev <- predict(tree, as.matrix(ev[, c("x1", "x2")])) - 1
  m <- nrow(ev)
  # weights of the three functionals, as columns of the evaluation half
  ev_half$w_policy <- 0
  ev_half$w_all <- as.numeric(ev_half$d == 1)
  ev_half$w_withheld <- 0
  ev_half$w_policy[ev_half$d == 1] <- pi_ev
  ev_half$w_withheld[ev_half$d == 1] <- 1 - pi_ev
  att <- bjs(ev_half, c("w_policy", "w_all", "w_withheld"))
  share <- mean(pi_ev)
  nodes <- lapply(tree$nodes, function(nd) {
    if (nd$is_leaf) list(leaf = TRUE, action = nd$action - 1)
    else list(leaf = FALSE, variable = c("x1", "x2")[nd$split_variable],
              value = nd$split_value)
  })
  list(
    cost = cost, depth = depth, min_leaf_size = leaf,
    n_cells_fitted = nrow(fit), n_cells_priced = m,
    nodes = nodes, policy = as.integer(pi_ev), share_treated = share,
    # the fitted rule on the cells it was fitted on, and the objective it
    # attains there (the maximum over depth-`depth` trees)
    policy_fit = as.integer(pi_fit),
    reward_fit = sum((fit$score - cost)[pi_fit == 1]),
    scores_eval = ev$score,
    # did_imputation reports the mean effect over the weighted cells
    att_policy_cells = att$w_policy, att_all_cells = att$w_all,
    att_withheld_cells = att$w_withheld
  )
}

# ------------------------------------------------------------------- support
# Reference rows: rows of units whose treatment varies. New rows: one row
# per never-treated unit. Effect modifiers standardised by the reference
# rows' mean and population standard deviation; k-th nearest-neighbour
# distances by FNN, the benchmark (k-th nearest row of ANOTHER unit) by
# brute force on the full distance matrix.
k_nn <- 10
is_ref <- d$cohort > 0
ref <- as.matrix(d[is_ref, c("x1", "x2")])
ref_unit <- d$unit[is_ref]
new <- as.matrix(d[d$cohort == 0 & d$time == 2001, c("x1", "x2")])
mu <- colMeans(ref)
sd_pop <- sqrt(colMeans(sweep(ref, 2, mu)^2))
standardise <- function(m) sweep(sweep(m, 2, mu), 2, sd_pop, "/")
ref_s <- standardise(ref)
new_s <- standardise(new)
knn_new <- FNN::knnx.dist(ref_s, new_s, k = k_nn)[, k_nn]
D <- as.matrix(dist(ref_s))
bench <- sapply(seq_len(nrow(D)), function(i) sort(D[i, ref_unit != ref_unit[i]])[k_nn])
cutoff <- unname(quantile(bench, 0.95, type = 7))
lo <- apply(ref, 2, min)
hi <- apply(ref, 2, max)
outside <- rowSums(sweep(new, 2, lo, "<") | sweep(new, 2, hi, ">"))
support <- list(
  k = k_nn, quantile = 0.95, n_reference_rows = nrow(ref), n_new = nrow(new),
  knn_distance = as.numeric(knn_new), knn_cutoff = cutoff,
  knn_ratio = as.numeric(knn_new / cutoff),
  n_outside_range = as.integer(outside),
  supported = as.logical(outside == 0 & knn_new / cutoff <= 1)
)

res <- list(
  meta = list(
    R = R.version.string,
    FNN = as.character(packageVersion("FNN")),
    fixest = as.character(packageVersion("fixest")),
    didimputation = as.character(packageVersion("didimputation")),
    policytree = as.character(packageVersion("policytree")),
    n = nrow(d)
  ),
  pretrend = pre,
  group_att = groups,
  policy = list(depth2 = policy(0.2, 2), depth1 = policy(0.2, 1)),
  support = support
)
writeLines(toJSON(res, digits = 17, auto_unbox = TRUE, pretty = TRUE),
           file.path(here, "fe_forest_ops_R.json"))
