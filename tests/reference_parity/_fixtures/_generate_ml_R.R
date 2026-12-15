# R reference values for sp.tree, sp.random_forest, sp.boosting, sp.svm, sp.knn,
# sp.neural_net. Run in this folder: Rscript _generate_ml_R.R
# Writes ml_R_data.csv and ml_R.json (versions inside).
suppressMessages({library(rpart); library(randomForest); library(gbm); library(e1071)
library(class); library(FNN); library(nnet); library(jsonlite)})
set.seed(3); n <- 200
d <- data.frame(a = runif(n), b = rnorm(n), c = rexp(n))
d$q <- sample(c("n", "s", "e", "w", "c"), n, TRUE)
eff <- c(n = 0, s = 1, e = -1, w = .5, c = 2)[d$q]
d$y <- 3 * d$a + d$b^2 + .6 * eff + rnorm(n) * .5
d$k <- rbinom(n, 1, plogis(3 * d$a - 2 + d$b + eff / 2))
d$g <- ifelse(d$b > .5, "u", ifelse(d$a + rnorm(n) * .2 + .2 * eff > .6, "v", "z"))
d$w <- round(runif(n, .5, 2), 3)
d$fold <- sample(rep(1:5, length.out = n))
num <- sapply(d, is.numeric); d[num] <- lapply(d[num], round, 4)
write.csv(d, "ml_R_data.csv", row.names = FALSE)
d <- read.csv("ml_R_data.csv")
for (v in c("q", "g", "k")) d[[v]] <- factor(d[[v]])
new <- data.frame(a = c(.2, .5, .8), b = c(-1, 0, 1), c = c(.5, 1, 2)); out <- list()
# ---- rpart
tree <- function(form, w = NULL, ...) {
  ctl <- rpart.control(maxsurrogate = 0, xval = d$fold, ...)
  f <- if (is.null(w)) rpart(form, d, control = ctl) else
    do.call(rpart, list(form, d, weights = w, control = ctl))
  f
}
pack <- function(f) list(number = as.integer(rownames(f$frame)), var = as.character(f$frame$var),
  n = f$frame$n, risk = f$frame$dev, yval = f$frame$yval, complexity = f$frame$complexity,
  cptable = unname(f$cptable), importance = as.list(f$variable.importance))
f <- tree(y ~ a + b + c + q, cp = .005); out$tree_reg <- pack(f)
out$tree_reg$pruned <- unname(predict(prune(f, cp = .03), d)[1:20])
f <- tree(y ~ a + b + c + q, w = d$w); out$tree_weighted <- pack(f)
f <- tree(g ~ a + b + c + q, cp = 0, minsplit = 10); out$tree_class3 <- pack(f)
out$tree_class3$prob <- unname(predict(f, d)[1:20, ])
ctl <- rpart.control(maxsurrogate = 0, xval = d$fold, cp = .005)
f <- rpart(k ~ a + b + c + q, d, parms = list(split = "information"), control = ctl)
out$tree_info <- pack(f)
# ---- randomForest without randomness, and large random ones
one <- function(form, ...) randomForest(form, d, ntree = 1, replace = FALSE,
  sampsize = n, mtry = 3, ...)
out$rf_one_reg <- unname(predict(one(y ~ a + b + c, nodesize = 5), d))
out$rf_one_class <- as.character(predict(one(g ~ a + b + c, nodesize = 15), d))
runs <- lapply(1:8, function(s) {set.seed(s)
  r <- randomForest(y ~ a + b + c, d, ntree = 1000, importance = TRUE, mtry = 2)
  k <- randomForest(g ~ a + b + c, d, ntree = 1000, importance = TRUE, mtry = 2)
  c(mse = r$mse[1000], importance(r, scale = FALSE), err = k$err.rate[1000, 1],
    importance(k, scale = FALSE)[, c("MeanDecreaseAccuracy", "MeanDecreaseGini")])})
out$rf_random <- list(mean = unname(rowMeans(do.call(cbind, runs))),
  sd = unname(apply(do.call(cbind, runs), 1, sd)))
# ---- gbm without sampling
for (dep in c(1, 3)) {
  f <- gbm(y ~ a + b + c, data = d, distribution = "gaussian", n.trees = 60,
    interaction.depth = dep, bag.fraction = 1, shrinkage = .1)
  out[[paste0("gbm_reg_", dep)]] <- list(pred = predict(f, d, 60)[1:20],
    error = f$train.error, influence = relative.influence(f, 60))
  f <- gbm(as.numeric(as.character(k)) ~ a + b + c, data = d, distribution = "bernoulli",
    n.trees = 60, interaction.depth = dep, bag.fraction = 1, shrinkage = .1)
  out[[paste0("gbm_class_", dep)]] <- list(pred = predict(f, d, 60, type = "response")[1:20],
    error = f$train.error, influence = relative.influence(f, 60))
}
# ---- e1071
for (K in c("radial", "linear", "polynomial", "sigmoid")) {
  fit <- function(form) svm(form, d, kernel = K, cost = 2, tolerance = 1e-8)
  dv <- function(m) as.data.frame(unclass(attr(predict(m, new, decision.values = TRUE), "decision.values")))
  m3 <- fit(g ~ a + b + c); m2 <- fit(k ~ a + b + c); mr <- fit(y ~ a + b + c)
  out[[paste0("svm_", K)]] <- list(three = dv(m3), two = dv(m2),
    reg = unname(predict(mr, new)), n_support = c(m3$tot.nSV, m2$tot.nSV, mr$tot.nSV))
}
# ---- class / FNN
X <- d[, c("a", "b", "c")]
p <- knn(X, new, d$g, k = 7, prob = TRUE)
out$knn <- list(class = as.character(p), prob = attr(p, "prob"),
  reg = knn.reg(X, new, d$y, k = 7)$pred, press = knn.reg(X, NULL, d$y, k = 7)$PRESS,
  loo = mean(knn.cv(X, d$k, k = 7) != d$k))
# ---- nnet
net <- function(form, ...) {
  m <- nnet(form, d, decay = .1, maxit = 20000, reltol = 1e-14, abstol = 1e-14,
    trace = FALSE, ...)
  list(value = m$value, wts = m$wts, pred = unname(predict(m, new)))
}
set.seed(5)
out$nnet_reg <- net(y ~ a + b + c, size = 3, linout = TRUE)
out$nnet_class3 <- net(g ~ a + b + c, size = 2)
out$nnet_class2 <- net(k ~ a + b + c, size = 2)
v <- function(q) as.character(packageVersion(q))
out$versions <- as.list(sapply(c("rpart", "randomForest", "gbm", "e1071", "class", "FNN",
  "nnet"), v)); out$versions$R <- R.version.string
write_json(out, "ml_R.json", digits = 12, auto_unbox = TRUE, dataframe = "columns")
