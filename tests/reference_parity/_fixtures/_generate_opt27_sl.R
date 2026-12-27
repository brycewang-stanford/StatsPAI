# Reference for tests/reference_parity/test_opt27_sl_R_parity.py on
# opt27_dml.csv (columns made by _generate_opt27_dml_data.py), sl_tools.csv and
# long_ipw.csv: SuperLearner and sl3 for the screeners and for the importance by
# removal, rpart for the importance of a tree, and least squares on the committed
# permutations opt27_sl_permutations.csv for the importance by permutation.
#   Rscript _generate_opt27_sl.R <fixture dir>
suppressMessages({library(SuperLearner); library(sl3); library(origami)
                  library(rpart); library(glmnet); library(jsonlite)})
dir <- commandArgs(TRUE)[1]
out <- list(versions = list(R = R.version.string,
  SuperLearner = as.character(packageVersion("SuperLearner")),
  sl3 = as.character(packageVersion("sl3")), rpart = as.character(packageVersion("rpart"))))

# -- screeners --------------------------------------------------------------------
s <- read.csv(file.path(dir, "sl_tools.csv"))
X <- s[, paste0("x", 1:6)]; n <- nrow(s)
kept <- function(learner, task) sort(match(unlist(suppressWarnings(
  learner$train(task))$fit_object$selected), names(X)))
task <- sl3_Task$new(data.table::data.table(s), covariates = names(X), outcome = "y")
coefs <- function(...) Lrnr_screener_coefs$new(Lrnr_glm_fast$new(), ...)
rank2 <- Lrnr_screener_correlation$new(type = "rank", num_screen = 2)
out$coefs <- list(threshold = kept(coefs(threshold = 0.2), task),
                  at_most = kept(coefs(threshold = 0.01, max_screen = 2), task))
out$always <- kept(Lrnr_screener_augment$new(rank2, c("x5", "x6")), task)
out$min_keep <- which(screen.corP(s$y, X, gaussian(), rep(1, n), 1:n,
                                  minPvalue = 1e-12, minscreen = 4))
out$beta <- unname(coef(lm(y ~ . - fold, s))[-1])
# screen.glmnet keeps the non-zero coefficients of a lasso; the fixed penalty
# replaces its cross-validation
g <- glmnet(as.matrix(X), s$y, lambda = 0.2, thresh = 1e-14)
out$lasso <- list(selected = which(as.numeric(coef(g))[-1] != 0))
tree <- rpart(y ~ . - fold, s, control = rpart.control(cp = 0, minsplit = 2, minbucket = 1,
  maxdepth = 3, xval = 0, maxcompete = 0, maxsurrogate = 0))
v <- tree$variable.importance[names(X)]; v[is.na(v)] <- 0
out$tree <- list(importance = unname(v / sum(v)), top3 = sort(order(-v)[1:3]))

# -- importance by removal ----------------------------------------------------------
d <- read.csv(file.path(dir, "opt27_dml.csv"))
cv <- lapply(0:3, function(k) make_fold(k + 1, which(d$fold != k), which(d$fold == k)))
who <- c("x1", "x2", "x3", "z")
ensemble <- function(outcome, learner, weights = NULL)
  suppressWarnings(Lrnr_sl$new(learners = list(learner, Lrnr_mean$new()),
    metalearner = Lrnr_nnls$new(convex = TRUE))$train(
      sl3_Task$new(data.table::data.table(d[, c(who, outcome, "wt")]), covariates = who,
                   outcome = outcome, folds = cv, weights = weights,
                   outcome_type = if (outcome == "db") "binomial" else "continuous")))
gone <- function(sl, loss, metric, groups = NULL) {
  r <- suppressWarnings(importance(sl, eval_fun = loss, type = "remove",
    fold_number = "validation", importance_metric = metric, covariate_groups = groups))
  setNames(as.list(r[[2]]), r[[1]])
}
gaussian_sl <- ensemble("y", Lrnr_glm$new())
binary <- ensemble("db", Lrnr_glm$new())
weighted <- ensemble("y", Lrnr_glm$new(), "wt")
out$ratio <- gone(gaussian_sl, loss_squared_error, "ratio")
out$groups <- gone(gaussian_sl, loss_squared_error, "difference",
                   list(both = c("x1", "x2"), third = "x3", last = "z"))
out$log <- gone(binary, loss_loglik_binomial, "difference")
out$log_ratio <- gone(binary, loss_loglik_binomial, "ratio")
# With weights sl3's non-negative least squares gives the ensemble weights of
# unweighted rows, so the weighted ensemble is written out: weighted lm in every
# fold, nnls on rows times sqrt(weight), weighted squared error.
stacked <- function(covariates, w, w_meta = w) {
  p <- matrix(0, nrow(d), 2)
  for (k in 0:3) {
    a <- d$fold != k
    fit <- lm(reformulate(covariates, "y"), cbind(d, .w = w)[a, ], weights = .w)
    p[!a, ] <- cbind(predict(fit, d[!a, ]), weighted.mean(d$y[a], w[a]))
  }
  b <- nnls::nnls(p * sqrt(w_meta), d$y * sqrt(w_meta))$x
  b <- b / sum(b)
  list(b = b, risk = weighted.mean((d$y - p %*% b)^2, w))
}
ones <- rep(1, nrow(d))
stopifnot(
  all.equal(gaussian_sl$coefficients, stacked(who, ones)$b, check.attributes = FALSE, tolerance = 1e-10),
  all.equal(weighted$coefficients, stacked(who, d$wt, ones)$b, check.attributes = FALSE, tolerance = 1e-10))
out$weighted <- lapply(setNames(who, who), function(v)
  stacked(setdiff(who, v), d$wt)$risk - stacked(who, d$wt)$risk)

# -- importance by permutation --------------------------------------------------------
perm <- as.matrix(read.csv(file.path(dir, "opt27_sl_permutations.csv")))
f <- reformulate(who, "y")
fits <- lapply(0:3, function(k) lm(f, d[d$fold != k, ]))
mse <- function(data) mean(unlist(lapply(0:3, function(k)
  (d$y - predict(fits[[k + 1]], data))[d$fold == k]^2)))
out$permute <- lapply(setNames(who, who), function(v) mean(apply(perm, 2, function(p) {
  e <- d; e[[v]] <- d[[v]][p]; mse(e)
})) - mse(d))

# -- weighted mean of one arm with a bound on the score --------------------------------
l <- read.csv(file.path(dir, "long_ipw.csv"))
l <- l[!duplicated(l$id, fromLast = TRUE), ]
p <- fitted(glm(A ~ B, binomial, l, control = glm.control(1e-14, 100)))
out$trim <- lapply(c(always = 1, never = 0), function(a) {
  q <- pmin(pmax(p, 0.35), 0.65)
  w <- (1 / ifelse(l$A == 1, q, 1 - q))[l$A == a]
  m <- lm(Y ~ 1, l[l$A == a, ], weights = w)
  list(est = unname(coef(m)), se = sqrt(sandwich::vcovHC(m, type = "HC0")[1, 1]),
       share = mean(p < 0.35 | p > 0.65))
})
write(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
      file.path(dir, "opt27_sl_R.json"))
