# Option values of the learners (test_option_values_ml_R_parity.py).
#   cd tests/reference_parity/_fixtures
#   R_LIBS=~/.cache/statspai-refs/Rlib Rscript _generate_option_values_ml_R.R
# Data of the older fixtures ml_R_data.csv, local_gp_R_data.csv and
# rules_R_data.csv. All packages run as black boxes.
suppressPackageStartupMessages({
  library(gbm); library(e1071); library(FNN); library(rpart); library(laGP)
  library(arules); library(jsonlite)
})
v <- function(p) as.character(packageVersion(p))
out <- list(versions = as.list(sapply(c("gbm", "e1071", "FNN", "rpart", "laGP", "arules"), v)))
d <- read.csv("ml_R_data.csv"); d$k01 <- as.integer(d$k); d$g <- factor(d$g); d$k <- factor(d$k)
new <- data.frame(a = c(.2, .5, .8), b = c(-1, 0, 1), c = c(.5, 1, 2))

# ---- boosting(loss = , quantile = , learning_rate = ) without sampling ------
# Weights that make every sample quantile unique (see the test).
d$u <- d$a + 0.5
boo <- function(dist, form = y ~ a + b + c, shrink = 0.1, depth = 2, min = 10, case = rep(1, nrow(d))) {
  environment(form) <- environment()
  f <- gbm(form, weights = case, data = d, distribution = dist, n.trees = 40, interaction.depth = depth,
           shrinkage = shrink, bag.fraction = 1, n.minobsinnode = min)
  list(pred = predict(f, d, 40), error = f$train.error, init = f$initF)
}
out$gbm_laplace <- boo("laplace", case = d$u)
for (q in c(0.25, 0.9)) out[[paste0("gbm_q", 100 * q)]] <-
  boo(list(name = "quantile", alpha = q), case = d$u)
out$gbm_ada <- boo("adaboost", k01 ~ a + b + c)
out$gbm_rate <- boo("gaussian", shrink = 0.37)

# ---- svm(degree = , class_weights = , epsilon = , task = ) -------------------
S <- function(form, ...) svm(form, d, cost = 2, tolerance = 1e-9, ...)
dv <- function(m) as.data.frame(unclass(attr(predict(m, new, decision.values = TRUE), "decision.values")))
for (g in c(2, 4)) {
  m <- S(y ~ a + b + c, kernel = "polynomial", degree = g, coef0 = 1)
  out[[paste0("svm_deg", g)]] <- unname(predict(m, new))
}
w <- c(1, 4); names(w) <- levels(d$k)
out$svm_weights <- list(levels = levels(d$k), dv = dv(S(k ~ a + b + c, kernel = "radial", class.weights = w)))
out$svm_eps <- unname(predict(S(y ~ a + b + c, kernel = "radial", epsilon = 0.5), new))
# cross-validated error over given folds, by refitting without each fold
cv <- function(fit, loss) {
  e <- numeric(nrow(d))
  for (f in unique(d$fold)) { i <- d$fold == f; e[i] <- loss(fit(d[!i, ]), d[i, ]) }
  mean(e)
}
out$svm_cv <- cv(function(t) svm(y ~ a + b + c, t, cost = 2, kernel = "radial",
                                 gamma = 1 / 3, tolerance = 1e-9),
                 function(m, t) (t$y - predict(m, t))^2)

# ---- knn(kernel = "distance", foldid = ) -------------------------------------
X <- as.matrix(d[, c("a", "b", "c")])
nn <- get.knnx(X, as.matrix(new), k = 7)
iw <- 1 / nn$nn.dist
out$knn_reg <- rowSums(iw * matrix(d$y[nn$nn.index], 3)) / rowSums(iw)
lab <- matrix(as.character(d$g)[nn$nn.index], 3)
out$knn_prob <- sapply(levels(d$g), function(l) rowSums(iw * (lab == l)) / rowSums(iw))
out$knn_levels <- levels(d$g)
out$knn_cv <- cv(function(t) t, function(t, s)
  (s$y - knn.reg(as.matrix(t[, c("a", "b", "c")]), as.matrix(s[, c("a", "b", "c")]), t$y, k = 7)$pred)^2)

# ---- tree(task = "regression") of a 0 / 1 outcome ----------------------------
f <- rpart(k01 ~ a + b + c, d, method = "anova", cp = 0.01, xval = 0)
out$tree_reg01 <- list(pred = unname(predict(f, d)), cptable = unname(f$cptable))

# ---- local_gp(start = , close = ) --------------------------------------------
L <- read.csv("local_gp_R_data.csv"); Z <- as.matrix(L[, c("a", "b")])
nw <- data.frame(a = c(.1, .5, .93, .3), b = c(.2, .55, .9, .8))
for (cf in list(c(6, 60), c(12, 100))) {
  o <- aGP(Z, L$y, as.matrix(nw), start = cf[1], end = 40, method = "alc",
           d = list(mle = FALSE, start = 0.3), g = 1e-3, close = cf[2], verb = 0)
  out[[paste("lagp", cf[1], cf[2], sep = "_")]] <- list(mean = o$mean, var = o$var,
    design = lapply(1:4, function(i) sort(o$Xi[i, ])))
}

# ---- association_rules(items = , lhs = , rhs = ) -----------------------------
long <- read.csv("rules_R_data.csv")
tr <- as(split(long$item, long$id), "transactions")
rules <- function(tr, app) {
  r <- apriori(tr, parameter = list(supp = 0.1, conf = 0.6, minlen = 2),
               appearance = app, control = list(verbose = FALSE))
  data.frame(lhs = sapply(as(lhs(r), "list"), paste, collapse = " "),
             rhs = unlist(as(rhs(r), "list")), quality(r))
}
wide <- as(tr, "matrix") * 1
out$items <- colnames(wide)
out$rules_lhs <- rules(tr, list(both = c("a", "b", "c", "d", "e"), default = "rhs"))
out$rules_rhs <- rules(tr, list(both = c("a", "h"), default = "lhs"))
out$rules_both <- rules(tr, list(lhs = c("b", "c", "d", "e"), rhs = c("a", "h"), default = "none"))
out$rules_items <- rules(as(wide[, 1:7] > 0, "transactions"), NULL)
write_json(out, "option_values_ml_R.json", digits = NA, auto_unbox = TRUE,
           dataframe = "columns", null = "null", na = "null")
