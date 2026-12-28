# R reference values for the options of sp.tree, sp.random_forest, sp.boosting,
# sp.svm, sp.knn, sp.neural_net and sp.local_gp that test_ml_r_parity.py and
# test_option_values_ml_R_parity.py leave out: formulas (computed terms, a text
# column, missing values), depth and leaf limits, folds, activations, weights.
# Run at the root of the repository:
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_learners_R.R
# Reads ml_R_data.csv; writes opt27_learners.csv and opt27_learners_R.json.
suppressMessages({library(rpart); library(randomForest); library(gbm); library(e1071)
library(FNN); library(nnet); library(jsonlite)})
here <- "tests/reference_parity/_fixtures/"
d <- read.csv(paste0(here, "ml_R_data.csv"))
d$b[c(3, 50, 51)] <- NA; d$q[c(8, 90)] <- NA; d$y[c(17, 120)] <- NA
d$id <- 5000 - 3 * seq_len(nrow(d))
set.seed(27); d$h <- round(1 + 3 * pmax(d$a - .45, 0) + .3 * rnorm(nrow(d)), 4)
write.csv(d, paste0(here, "opt27_learners.csv"), row.names = FALSE, na = "")
d <- read.csv(paste0(here, "opt27_learners.csv"), na.strings = "")
raw <- d
for (v in c("q", "g")) d[[v]] <- factor(d[[v]])
new <- data.frame(a = c(.2, .5, .8, .35), b = c(-1, 0, 1, .4), c = c(.5, 1, 2, .8),
                  q = factor(c("n", "s", "e", "c"), levels = levels(d$q)))
out <- list()
form <- log(y + 5) ~ a + I(a * b) + sqrt(c) + q

# ---- rpart: a formula and maxdepth
ctl <- function(...) rpart.control(maxsurrogate = 0, xval = 0, ...)
for (m in 1:3) {
  f <- rpart(form, d, weights = w, na.action = na.omit,
             control = ctl(cp = 0, minsplit = 6, minbucket = 2, maxdepth = m))
  k <- rpart(factor(k) ~ a + b + q, d, na.action = na.omit,
             control = ctl(cp = 0, minsplit = 6, minbucket = 2, maxdepth = m))
  out[[paste0("tree_", m)]] <- list(pred = unname(predict(f, new)), n = f$frame$n,
    dev = f$frame$dev, prob = unname(predict(k, new)), kn = k$frame$n)
}

# ---- the indicators that the other learners use
full <- function(frame) { # one column per level
  M <- model.matrix(~ 0 + q, frame)
  cbind(a = frame$a, ab = frame$a * frame$b, sc = sqrt(frame$c), M) }
ok <- complete.cases(d[, c("y", "a", "b", "c", "q")]); e <- d[ok, ]
Z <- data.frame(full(e)); N <- data.frame(full(new)); ly <- log(e$y + 5)

# ---- randomForest: maxnodes, one tree on all rows
single <- function(...) randomForest(Z, ly, ntree = 1, replace = FALSE,
  sampsize = nrow(Z), mtry = ncol(Z), ...)
f <- single(nodesize = 8); out$forest <- list(pred = unname(predict(f, N)),
  size = f$forest$ndbigtree)
for (m in c(2, 3, 6)) {
  f <- single(nodesize = 5, maxnodes = m)
  out[[paste0("forest_", m)]] <- list(pred = unname(predict(f, Z)),
    size = f$forest$ndbigtree)
}

# ---- one tree of gbm: it opens the most useful node first, as the trees of
# sp.random_forest do and those of randomForest do not
for (m in c(4, 6, 12, 25)) {
  f <- gbm(ly ~ ., data = cbind(ly = ly, Z), distribution = "gaussian", n.trees = 1,
    interaction.depth = m - 1, shrinkage = 1, bag.fraction = 1, n.minobsinnode = 1)
  out[[paste0("forest_gbm_", m)]] <- predict(f, Z, 1)
}
# weights of randomForest draw the rows and enter nowhere else: on a constant
# predictor each tree is the mean of its rows
set.seed(6); f <- randomForest(data.frame(one = rep(1, nrow(Z))), ly, ntree = 4000,
  weights = e$w)
out$forest_weights <- list(mean = unname(predict(f, data.frame(one = 1))),
  mse_is_plain = isTRUE(all.equal(tail(f$mse, 1), mean((ly - f$predicted)^2))))

# ---- gbm: formula, smallest leaf, folds, weights
G <- cbind(ly = ly, k = e$k, Z)
for (leaf in c(1, 3, 25)) for (dist in c("gaussian", "bernoulli")) {
  lhs <- if (dist == "gaussian") "ly" else "k"
  f <- gbm(as.formula(paste(lhs, "~", paste(names(Z), collapse = "+"))), data = G,
    distribution = dist, n.trees = 30, interaction.depth = 2, bag.fraction = 1,
    shrinkage = .2, n.minobsinnode = leaf, weights = e$w)
  p <- predict(f, N, 30)
  out[[paste0("gbm_", dist, "_", leaf)]] <- list(pred = p, error = f$train.error)
}
cv <- function(dist, lhs) {
  err <- 0
  for (j in 1:5) {
    f <- gbm(as.formula(paste(lhs, "~", paste(names(Z), collapse = "+"))),
      data = G[e$fold != j, ], distribution = dist, n.trees = 30,
      interaction.depth = 2, bag.fraction = 1, shrinkage = .2, n.minobsinnode = 5,
      weights = e$w[e$fold != j])
    t <- e$fold == j; P <- predict(f, G[t, ], 1:30)
    y <- G[t, lhs]
    err <- err + if (dist == "gaussian") colSums(e$w[t] * (y - P)^2) else
      colSums(-2 * e$w[t] * (y * P - log1p(exp(P))))
  }
  unname(err / sum(e$w))
}
out$gbm_cv <- list(gaussian = cv("gaussian", "ly"), bernoulli = cv("bernoulli", "k"))

# ---- e1071: formula, regression on a 0/1 outcome
f <- svm(form, d, cost = 2, tolerance = 1e-9, na.action = na.omit)
out$svm_formula <- unname(predict(f, new))
f <- svm(factor(k) ~ log(c) + b + q, d, cost = 2, tolerance = 1e-9, na.action = na.omit)
out$svm_class <- as.numeric(attr(predict(f, new, decision.values = TRUE),
  "decision.values"))
out$svm_class_pair <- colnames(attr(predict(f, new, decision.values = TRUE),
  "decision.values"))
f <- svm(k ~ a + b + c, d, type = "eps-regression", tolerance = 1e-9, na.action = na.omit)
out$svm_regression01 <- unname(predict(f, new))

# ---- FNN on columns scaled by the training rows
z <- scale(Z)
out$knn_formula <- knn.reg(z, scale(N, attr(z, "scaled:center"), attr(z, "scaled:scale")),
  ly, k = 9)$pred
out$knn_loo <- sapply(c(3, 9), function(k) knn.reg(z, NULL, ly, k = k)$PRESS / nrow(z))
hit <- c()
for (j in 1:5) {
  t <- e$fold == j; z <- scale(Z[!t, ])
  p <- knn.reg(z, scale(Z[t, ], attr(z, "scaled:center"), attr(z, "scaled:scale")),
    ly[!t], k = 9)$pred
  hit <- c(hit, (p - ly[t])^2)
}
out$knn_cv <- mean(hit)

# ---- nnet: formula, case weights, folds
H <- data.frame(ly = ly, k = e$k, g = e$g, model.matrix(~ a + I(a * b) + sqrt(c) + q, e)[, -1])
names(H)[-(1:3)] <- paste0("x", 1:7)
P <- data.frame(model.matrix(~ a + I(a * b) + sqrt(c) + q, new)[, -1])
names(P) <- paste0("x", 1:7)
rhs <- paste(names(P), collapse = "+")
set.seed(11); wts <- runif(2 * 8 + 3, -.7, .7)
net <- function(lhs, rows = rep(TRUE, nrow(H)), decay = .5, ...) {
  best <- NULL # of four starts, each restarted from its own end point
  for (s in 0:3) {
    set.seed(s); at <- if (s) runif(length(wts), -.7, .7) else wts
    for (k in 1:4) {
      f <- nnet(as.formula(paste(lhs, "~", rhs)), H[rows, ], weights = e$w[rows],
        Wts = at, size = 2, decay = decay, maxit = 1e5, reltol = 1e-15,
        abstol = 1e-15, trace = FALSE, ...)
      at <- f$wts
    }
    if (is.null(best) || f$value < best$value * (1 - 1e-9)) best <- f
  }
  best
}
f <- net("ly", decay = .02, linout = TRUE)
out$nnet_weights <- list(value = f$value, wts = f$wts,
  pred = unname(predict(f, P))[, 1])
f <- net("k", decay = .02, entropy = TRUE)
out$nnet_weights_class <- list(value = f$value, wts = f$wts, pred = unname(predict(f, P))[, 1])
err <- 0; errk <- 0
for (j in 1:5) {
  t <- e$fold == j
  f <- net("ly", !t, linout = TRUE)
  err <- err + sum(e$w[t] * (predict(f, H[t, ]) - H$ly[t])^2)
  p <- predict(net("k", !t, entropy = TRUE), H[t, ])
  errk <- errk - 2 * sum(e$w[t] * (H$k[t] * log(p) + (1 - H$k[t]) * log(1 - p)))
}
out$nnet_cv <- c(err, errk) / sum(e$w)

# ---- tanh: 1 - 2 / (1 + exp(2 s)), so the same family as logistic units once
# there is no decay; composed from nnet
S <- data.frame(a = e$a, b = e$b); S$z <- sin(3 * S$a) + S$b^2 / 4
best <- NULL
for (s in 1:12) { set.seed(s)
  f <- nnet(z ~ a + b, S, size = 2, linout = TRUE, decay = 0, maxit = 1e5,
    reltol = 1e-16, abstol = 1e-16, trace = FALSE)
  if (is.null(best) || f$value < best$value) best <- f }
for (k in 1:5) best <- nnet(z ~ a + b, S, size = 2, linout = TRUE, decay = 0, maxit = 1e5,
  reltol = 1e-16, abstol = 1e-16, trace = FALSE, Wts = best$wts)
out$tanh <- list(value = best$value, wts = best$wts,
  pred = unname(predict(best, new[, c("a", "b")]))[, 1])

# ---- relu, one unit and one predictor: a line that is flat on one side of a
# kink; composed from lm() at every kink and optimize() between the data points
S <- data.frame(h = e$h, a = e$a, w = e$w)
rss <- function(at, side) deviance(lm(h ~ pmax(side * (a - at), 0), S, weights = w))
one <- function(side) {
  cuts <- sort(unique(S$a)); cuts <- cuts[3:(length(cuts) - 2)]
  tries <- lapply(seq_len(length(cuts) - 1), function(i)
    optimize(rss, cuts[i:(i + 1)], side = side, tol = 1e-12))
  tries[[which.min(sapply(tries, `[[`, "objective"))]]
}
fits <- lapply(c(1, -1), one); s <- which.min(sapply(fits, `[[`, "objective"))
kink <- fits[[s]]$minimum; side <- c(1, -1)[s]
m <- lm(h ~ pmax(side * (a - kink), 0), S, weights = w)
out$relu <- list(value = deviance(m), kink = kink, side = side,
  other = sapply(fits, `[[`, "objective"), pred = unname(coef(m)[1] + coef(m)[2] *
  pmax(side * (new$a - kink), 0)))
v <- function(q) as.character(packageVersion(q))
out$versions <- as.list(sapply(c("rpart", "randomForest", "gbm", "e1071", "FNN", "nnet"), v))
out$versions$R <- R.version.string
write_json(out, paste0(here, "opt27_learners_R.json"), digits = I(16), auto_unbox = TRUE)
