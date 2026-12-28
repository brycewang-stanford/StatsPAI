# Reference numbers for tests/reference_parity/test_opt27_forest_R_parity.py.
# grf as a black box. Run from the repository root.
#
# 1. "tree": with sample.fraction = 1, honesty = FALSE and mtry far above the
#    number of covariates nothing in a grf tree is random (checked below with a
#    second seed), so every option of the split search is comparable as is.
# 2. "honest": one honest tree with the rows that grf drew for growing and for
#    the leaves.
# 3. "bags": small forests with their trees, for the little-bag variance.
# 4. "mean": averages of grf's own scores under weights and clusters.
# 5. "count": how many rows grf draws and how many it grows on.
suppressMessages({library(grf); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
num <- function(x) unname(as.numeric(x))
set.seed(20261227)
n <- 400
d <- data.frame(x1 = rnorm(n), x2 = round(rnorm(n), 1), x3 = sample(0:2, n, TRUE),
                x4 = runif(n))
u <- rnorm(n)
d$z <- rbinom(n, 1, 0.5)
d$w <- as.integer(0.9 * d$z + 0.6 * u + 0.3 * d$x2 > 0.4)
d$a <- sample(0:2, n, TRUE, prob = c(0.5, 0.3, 0.2))
d$r1 <- 0.5 * d$x4 + rnorm(n); d$r2 <- 0.4 * d$r1 + rnorm(n)
d$y <- d$x1 + (1 + d$x2) * d$w + u + rnorm(n)
d$ya <- d$x4 + (1 + d$x1) * (d$a == 1) - d$x2 * (d$a == 2) + rnorm(n)
d$yl <- d$x1 + (d$x2 > 0) * d$r1 - d$x4 * d$r2 + rnorm(n)
d$y2 <- d$x3 - d$x1^2 + rnorm(n)
d$k <- cut(d$x1 + 0.7 * rnorm(n), c(-Inf, -0.6, 0.6, Inf), labels = FALSE) - 1
tt <- rexp(n, exp(0.5 * d$x1)); cc <- rexp(n, 0.4)
d$t <- pmax(round(pmin(tt, cc), 1), 0.1); d$e <- as.integer(tt <= cc)
d$v <- round(runif(n, 0.2, 3), 3)
d$c <- sample(rep(1:40, times = rep(c(4, 7, 10, 19), each = 10)))
for (v in names(d)) if (is.double(d[[v]])) d[[v]] <- signif(d[[v]], 15)
write.csv(format(d, digits = 15, trim = TRUE), file.path(fx, "opt27_forest.csv"),
          row.names = FALSE, quote = FALSE)
d <- read.csv(file.path(fx, "opt27_forest.csv"))
# whole clusters of 2 to 5 identical rows: equal cluster weights then keep the
# same rows whichever two of a cluster are drawn
s <- d[1:120, ]
g <- s[rep(1:120, times = rep(2:5, 30)), ]; g$c <- rep(1:120, times = rep(2:5, 30))
rownames(g) <- NULL

X <- function(q) as.matrix(q[c("x1", "x2", "x3", "x4")])
hats <- function(q) list(y = 0.8 * q$x1, w = plogis(0.3 * q$x2), z = rep(0.5, nrow(q)),
                         ya = 0.7 * q$x4, yl = 0.5 * q$x1,
                         a = cbind(0.5, 0.3, rep(0.2, nrow(q))),
                         r = cbind(0.5 * q$x4, 0.2 * q$x4))
fit <- list(
  causal = function(q, ...) causal_forest(X(q), q$y, q$w, Y.hat = hats(q)$y, W.hat = hats(q)$w, ...),
  iv = function(q, ...) instrumental_forest(X(q), q$y, q$w, q$z, Y.hat = hats(q)$y,
                                            W.hat = hats(q)$w, Z.hat = hats(q)$z, ...),
  arms = function(q, ...) multi_arm_causal_forest(X(q), q$ya, factor(q$a), Y.hat = hats(q)$ya,
                                                  W.hat = hats(q)$a, ...),
  lm = function(q, ...) lm_forest(X(q), q$yl, as.matrix(q[c("r1", "r2")]), Y.hat = hats(q)$yl,
                                  W.hat = hats(q)$r, ...),
  one = function(q, ...) lm_forest(X(q), q$yl, q$r1, Y.hat = hats(q)$yl,
                                   W.hat = hats(q)$r[, 1], stabilize.splits = TRUE, ...),
  reg = function(q, ...) regression_forest(X(q), q$y, ...),
  multi = function(q, ...) multi_regression_forest(X(q), as.matrix(q[c("y", "y2")]), ...),
  prob = function(q, ...) probability_forest(X(q), factor(q$k), ...),
  quant = function(q, ...) quantile_forest(X(q), q$y, quantiles = c(0.1, 0.5, 0.9), ...),
  surv = function(q, ...) survival_forest(X(q), q$t, q$e, ...))
pred <- function(f, q, ...) {
  # quantiles that no count of rows hits exactly: at 10 of 20 rows the rounding
  # of its running sum decides which row grf reports
  p <- if (inherits(f, "quantile_forest"))
    predict(f, X(q), quantiles = c(0.137, 0.5317, 0.9113))$predictions else
    predict(f, X(q), ...)$predictions
  if (length(dim(p)) == 3) p <- p[, , 1]
  if (is.matrix(p) && ncol(p) > 1) unname(p) else num(p)
}
det <- list(num.trees = 1, sample.fraction = 1, honesty = FALSE, mtry = 1000,
            ci.group.size = 1, num.threads = 1, compute.oob.predictions = FALSE)
nobag <- c("quant", "surv", "multi")
# Two covariates that cut off the same rows tie exactly, and grf breaks the tie
# by its random order of the covariates. Class counts and small nodes tie often,
# so these forests stop earlier.
size <- function(kind, k) if (kind %in% c("prob", "quant")) c(50, 60, 90)[k] else
  if (kind %in% c("surv", "iv")) c(12, 20, 40)[k] else c(3, 5, 25)[k]
grow <- function(kind, q, opts, seed = 1, base = det) {
  a <- modifyList(base, opts); a$seed <- seed
  if (is.null(a$min.node.size)) a$min.node.size <- size(kind, 2)
  if (kind %in% nobag) a$ci.group.size <- NULL
  if (kind == "quant") a$sample.weights <- NULL   # not in quantile_forest
  do.call(fit[[kind]], c(list(q), a))
}
pen <- list(causal = 10, iv = 10, arms = 0.05, lm = 0.03, one = 0.05, reg = 500,
            multi = 100, prob = 30, quant = 100, surv = 1)
opts <- function(kind) list(
  base = list(), small = list(min.node.size = size(kind, 1)),
  large = list(min.node.size = size(kind, 3)),
  # sizes at which the penalty removes some of the splits but not all of them
  penalty = list(imbalance.penalty = pen[[kind]]), alpha0 = list(alpha = 0), alpha20 = list(alpha = 0.2),
  weights = list(sample.weights = d$v),
  mix = list(sample.weights = d$v, min.node.size = if (size(kind, 1) > 12) 70 else 13, alpha = 0.11, imbalance.penalty = pen[[kind]] / 3),
  clusters = list(clusters = d$c),
  equal = list(clusters = g$c, equalize.cluster.weights = TRUE,
               min.node.size = if (size(kind, 1) > 12) 60 else 20))
own <- list(causal = list(raw = list(stabilize.splits = FALSE, alpha = 0.2, min.node.size = 15)),
            iv = list(raw = list(stabilize.splits = FALSE, alpha = 0.2, min.node.size = 15), form3 = list(reduced.form.weight = 0.3),
                      form1 = list(reduced.form.weight = 1),
                      formw = list(reduced.form.weight = 0.6, sample.weights = d$v, stabilize.splits = FALSE, alpha = 0.2, min.node.size = 15)),
            arms = list(raw = list(stabilize.splits = FALSE, alpha = 0.2, min.node.size = 40),
                        raww = list(stabilize.splits = FALSE, alpha = 0.2, min.node.size = 40, sample.weights = d$v, imbalance.penalty = 0.01)),
            lm = list(stable = list(stabilize.splits = TRUE),
                      stablew = list(stabilize.splits = TRUE, sample.weights = d$v, imbalance.penalty = 0.01)),
            quant = list(plain = list(regression.splitting = TRUE)),
            surv = list(nelson = list(), nelsonw = list(sample.weights = d$v)))
out <- list(version = as.character(packageVersion("grf")))
show <- c(1:60, 341:400)
for (kind in names(fit)) {
  todo <- c(opts(kind), own[[kind]])
  if (kind %in% c("quant", "prob")) todo$weights <- NULL
  if (kind == "prob") todo$mix$sample.weights <- NULL    # see "onehot" below
  if (kind == "surv") todo$penalty <- NULL       # survival_forest has no penalty
  if (kind == "surv") todo$mix$imbalance.penalty <- NULL
  for (o in names(todo)) {
    q <- if (o == "equal") g else d
    f <- grow(kind, q, todo[[o]])
    type <- if (startsWith(o, "nelson")) list(prediction.type = "Nelson-Aalen") else list()
    p <- do.call(pred, c(list(f, q), type))
    # nothing random is left: a second seed gives the same tree. Leaves hold
    # the same rows in another order, so the sums agree to rounding only.
    p2 <- do.call(pred, c(list(grow(kind, q, todo[[o]], seed = 9713), q), type))
    same <- isTRUE(all.equal(p, p2, tolerance = 1e-9))
    tr <- get_tree(f, 1)
    cut_at <- sapply(tr$nodes, function(z) if (z$is_leaf) NA else z$split_value)
    if (!same) cat("random:", kind, o, "\n")
    keep <- show[show <= nrow(q)]
    out$tree[[kind]][[o]] <- list(
      deterministic = same, leaves = sum(is.na(cut_at)),
      pred = if (is.matrix(p)) p[keep, ] else p[keep])
    if (kind == "surv") {
      out$tree[[kind]][[o]]$grid <- num(f$failure.times)
      out$tree[[kind]][[o]]$pred <- p[keep[seq(1, length(keep), 6)], ]
    }
  }
}

# the trees themselves, from the fitted object
trees <- function(f) lapply(seq_len(f[["_num_trees"]]), function(i) list(
  root = f[["_root_nodes"]][[i]], left = num(f[["_child_nodes"]][[i]][[1]]),
  right = num(f[["_child_nodes"]][[i]][[2]]), var = num(f[["_split_vars"]][[i]]),
  value = num(f[["_split_values"]][[i]]), drawn = num(f[["_drawn_samples"]][[i]]),
  leaf = lapply(f[["_leaf_samples"]][[i]], num)))

# one honest tree each: which rows filled the leaves, which were drawn. Splits
# that tie on the growing rows place the other rows differently, so the nodes
# are large where small ones tie, except in the unpruned trees, which are to
# have empty leaves.
node <- c(causal = 2, iv = 2, arms = 2, lm = 20, reg = 20, multi = 20, prob = 40,
          quant = 40, surv = 15)
for (kind in setdiff(names(fit), "one")) for (o in c("prune", "keep", "third")) {
  a <- list(sample.fraction = 0.8, honesty = TRUE, sample.weights = d$v, 
            min.node.size = if (o == "keep") 2 else node[[kind]],
            honesty.prune.leaves = o != "keep", honesty.fraction = if (o == "third") 0.7 else 0.5)
  f <- grow(kind, d, a, seed = 77)
  p <- pred(f, d)
  keep <- if (kind == "surv") seq(1, 400, 25) else seq(1, 400, 4)
  out$honest[[kind]][[o]] <- list(
    tree = trees(f)[[1]], rows = keep,
    pred = if (is.matrix(p)) p[keep, ] else p[keep])
}

# little bags of 2, 3 and 5 trees, with weights and clusters
for (kind in setdiff(names(fit), c(nobag, "one"))) for (L in c(2, 3, 5)) {
  q <- s
  a <- list(num.trees = 30, sample.fraction = 0.4, honesty = TRUE, mtry = 3, ci.group.size = L,
            sample.weights = q$v, min.node.size = 2, compute.oob.predictions = TRUE)
  if (L == 3) a$clusters <- q$c
  f <- grow(kind, q, a, seed = 5)
  p <- predict(f, estimate.variance = TRUE)
  flat <- function(z) { z <- unclass(z); if (length(dim(z)) == 3) z <- z[, , 1]; unname(as.matrix(z)) }
  out$bags[[kind]][[paste0("L", L)]] <- list(
    trees = trees(f), pred = flat(p$predictions), var = flat(p$variance.estimates))
}

# the same for the forests without a variance: many trees, out of bag
for (kind in nobag) {
  a <- list(num.trees = 30, sample.fraction = 0.4, honesty = TRUE, mtry = 3,
            sample.weights = s$v, min.node.size = 2, clusters = s$c,
            compute.oob.predictions = TRUE)
  f <- grow(kind, s, a, seed = 5)
  p <- if (kind == "quant") predict(f, quantiles = c(0.137, 0.5317, 0.9113)) else predict(f)
  out$bags[[kind]]$L1 <- list(trees = trees(f), pred = unname(as.matrix(p$predictions)),
                              grid = num(f$failure.times))
}

# Class probabilities with sample weights. For copies of a row, grf's
# regression_forest and its multi_regression_forest on class indicators split as
# they do for the matching weight; probability_forest does not. "onehot" is the
# weighted forest on indicators, "root" the first split under weights and copies.
hot <- sapply(0:2, function(j) as.numeric(d$k == j))
for (o in c("weights", "mix")) {
  a <- modifyList(det, opts("prob")[[o]]); a$ci.group.size <- NULL; a$sample.weights <- d$v
  if (is.null(a$min.node.size)) a$min.node.size <- 60
  f <- do.call(multi_regression_forest, c(list(X(d), hot, seed = 1), a))
  out$onehot[[o]] <- list(pred = pred(f, d)[show, ])
}
first <- function(f) { z <- get_tree(f, 1)$nodes[[1]]; c(z$split_variable, z$split_value) }
a <- modifyList(det, list(alpha = 0, min.node.size = 399, seed = 1)); a$honesty <- FALSE
b <- a; b$ci.group.size <- NULL
out$root_weights <- do.call(rbind, lapply(1:25, function(r) {
  set.seed(r); w <- sample(1:4, n, TRUE); i <- rep(1:n, w)
  k <- factor(ifelse(runif(n) < 0.6, d$k, sample(d$k))); h <- sapply(0:2, function(j) as.numeric(k == j))
  c(first(do.call(probability_forest, c(list(X(d), k, sample.weights = w), a))),
    first(do.call(probability_forest, c(list(X(d)[i, ], k[i]), a))),
    first(do.call(multi_regression_forest, c(list(X(d), h, sample.weights = w), b))))
}))
out$root_data <- lapply(1:25, function(r) {
  set.seed(r); w <- sample(1:4, n, TRUE)
  list(w = w, k = ifelse(runif(n) < 0.6, d$k, sample(d$k))) })

# causal survival trees on the rows grf drew and the scores it formed (its
# survival forests need out-of-bag rows, so a full sample is not possible)
i <- 0
for (st in c(TRUE, FALSE)) for (p in c(0, 0.0004, 0.0007)) {
  f <- causal_survival_forest(X(d), d$t, d$w, d$e, horizon = 1.5, W.hat = hats(d)$w,
         num.trees = 1, sample.fraction = 0.8, honesty = FALSE, mtry = 1000, ci.group.size = 1,
         min.node.size = 15, alpha = if (st) 0.05 else 0.2, imbalance.penalty = p, seed = 1,
         sample.weights = if (p == 0) NULL else d$v, num.threads = 1,
         stabilize.splits = st, compute.oob.predictions = FALSE)
  z <- get_tree(f, 1); cut_at <- sapply(z$nodes, function(q) if (q$is_leaf) NA else q$split_value)
  out$csf[[i <- i + 1]] <- list(
    stable = st, penalty = p, weighted = p > 0, drawn = num(z$drawn_samples),
    A = num(f[["_psi"]]$numerator), B = num(f[["_psi"]]$denominator),
    split = sort(cut_at[!is.na(cut_at)]))
}

# averages of the scores: weights, clusters, equal cluster weights
for (kind in c("iv", "arms", "causal")) for (o in c("weights", "clusters", "both", "equal")) {
  a <- list(num.trees = 60, seed = 3, num.threads = 1, compute.oob.predictions = TRUE)
  if (o %in% c("weights", "both")) a$sample.weights <- d$v
  if (o != "weights") a$clusters <- d$c
  if (o == "equal") a$equalize.cluster.weights <- TRUE
  f <- do.call(fit[[kind]], c(list(d), a))
  extra <- if (kind == "iv") list(compliance.score = 0.4 + 0.1 * d$x4) else list()
  sc <- do.call(get_scores, c(list(f), extra))
  m <- do.call(average_treatment_effect, c(list(f), extra))
  A <- as.matrix(d[c("x1", "x4")])
  b <- if (kind == "arms") NULL else do.call(best_linear_projection, c(list(f, A), extra))
  out$mean[[kind]][[o]] <- list(
    scores = if (length(dim(sc)) == 3) unname(sc[, , 1]) else num(sc),
    estimate = if (is.data.frame(m)) m$estimate else num(m[1]),
    se = if (is.data.frame(m)) m$std.err else num(m[2]),
    blp = if (is.null(b)) NULL else list(coef = num(b[, 1]), se = num(b[, 2])),
    cate = if (length(dim(f$predictions)) == 3) unname(f$predictions[, , 1]) else num(f$predictions))
}

# Which options reach the auxiliary forests: grf's nuisances rebuilt by its own
# regression_forest from the same seed. The trees that follow honesty = FALSE and
# honesty.fraction do not rebuild them, honest ones with one half do.
o <- list(sample.fraction = 0.4, mtry = 2, alpha = 0.1, imbalance.penalty = 0.4,
          honesty.prune.leaves = FALSE, sample.weights = d$v, clusters = d$c)
main <- c(o, list(honesty = FALSE, honesty.fraction = 0.7, min.node.size = 30,
                  num.trees = 200, seed = 1, num.threads = 1))
rebuilt <- function(target, trees, ..., many = FALSE) {
  a <- c(list(X(d), target, num.trees = trees, min.node.size = 5, seed = 1,
              num.threads = 1), o, list(...))
  if (!many) a$ci.group.size <- 1
  num(predict(do.call(if (many) multi_regression_forest else regression_forest, a))$predictions)
}
eq <- function(a, b) isTRUE(all.equal(num(a), num(b), tolerance = 1e-10))
f <- do.call(causal_forest, c(list(X(d), d$y, d$w), main))
g <- do.call(lm_forest, c(list(X(d), d$yl, d$r1), main))
h <- do.call(instrumental_forest, c(list(X(d), d$y, d$w, d$z), main))
# trees of the nuisance forests: min(500, num.trees) in instrumental_forest,
# max(50, num.trees / 4) in the others
size_of <- function(trees) {
  k <- instrumental_forest(X(d), d$y, d$w, d$z, num.trees = trees, seed = 1, num.threads = 1)
  same <- function(m) eq(k$Y.hat, predict(regression_forest(X(d), d$y, num.trees = m,
    ci.group.size = 1, min.node.size = 5, seed = 1, num.threads = 1))$predictions)
  tried <- unique(c(trees, 500, trees / 4)); tried[sapply(tried, same)]
}
nuisance_trees <- c(size_of(120), size_of(800))
rest <- list(sample.weights = d$v, clusters = d$c, num.trees = 500, seed = 1, num.threads = 1)
comp <- do.call(causal_forest, c(list(X(d), d$w, d$z, Y.hat = h$W.hat, W.hat = h$Z.hat), rest))
u <- do.call(causal_forest, c(list(X(d), d$yl, d$r1), main))
vf <- do.call(regression_forest, c(list(X(d), (d$r1 - u$W.hat)^2, ci.group.size = 1), rest))
out$auxiliary <- list(
  iv_trees = nuisance_trees,
  honest = c(eq(f$Y.hat, rebuilt(d$y, 50)), eq(f$W.hat, rebuilt(d$w, 50)),
             eq(g$Y.hat, rebuilt(d$yl, 50)), eq(g$W.hat, rebuilt(cbind(d$r1), 50, many = TRUE)),
             eq(h$Y.hat, rebuilt(d$y, 200)), eq(h$Z.hat, rebuilt(d$z, 200))),
  as_given = c(eq(f$Y.hat, rebuilt(d$y, 50, honesty = FALSE)),
               eq(f$Y.hat, rebuilt(d$y, 50, honesty.fraction = 0.7))),
  compliance = eq(average_treatment_effect(h),
                  average_treatment_effect(h, compliance.score = predict(comp)$predictions)),
  variance = eq(average_treatment_effect(u), average_treatment_effect(u,
                debiasing.weights = (d$r1 - u$W.hat) / predict(vf)$predictions)))

# sizes of the subsample and of the growing half
out$count <- list()
for (nn in c(53, 101, 400)) for (sf in c(0.13, 0.35, 0.5)) for (hf in c(0.3, 0.5, 0.8)) for (L in 1:3) {
  f <- regression_forest(X(d)[1:nn, ], d$y[1:nn], num.trees = L, sample.fraction = sf,
                         honesty.fraction = hf, ci.group.size = L, seed = 4, num.threads = 1,
                         compute.oob.predictions = FALSE, honesty.prune.leaves = FALSE)
  t1 <- trees(f)[[1]]
  out$count[[length(out$count) + 1]] <- c(nn, sf, hf, L, length(t1$drawn), length(unlist(t1$leaf)))
}
out$count <- do.call(rbind, out$count)

# how often grf splits the root on the strong covariate when mtry variables are
# tried (6 covariates, only the first one matters)
set.seed(3); XX <- matrix(rnorm(300 * 6), 300, 6); yy <- 3 * XX[, 1] + rnorm(300) / 4
out$root <- sapply(1:6, function(m) {
  f <- regression_forest(XX, yy, num.trees = 4000, sample.fraction = 0.5, mtry = m, seed = 12,
                         num.threads = 2, compute.oob.predictions = FALSE)
  mean(split_frequencies(f, 1)[1, 1] / 4000)
})
writeLines(toJSON(out, digits = I(15), auto_unbox = TRUE, na = "null"),
           file.path(fx, "opt27_forest_R.json"))
