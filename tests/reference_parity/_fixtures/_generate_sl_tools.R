# Reference values for screeners, pipelines, folds and removal importance.
# R SuperLearner (screen.corP, screen.corRank) and sl3 (Lrnr_sl with a
# screener pipeline on given folds, importance(type = "remove")).
suppressMessages({library(SuperLearner); library(sl3); library(origami)})
set.seed(1)
n <- 60
X <- as.data.frame(matrix(round(rnorm(n * 6), 6), n))
names(X) <- paste0("x", 1:6)
y <- round(X$x1 - .5 * X$x2 + .3 * X$x3 + rnorm(n), 6)
f <- rep(1:4, length.out = n)
write.csv(cbind(X, y = y, fold = f), "sl_tools.csv", row.names = FALSE)
out <- list()
put <- function(case, name, value)
  out[[length(out) + 1]] <<- data.frame(case = case, name = name, value = value)
p <- screen.corP(y, X, gaussian(), rep(1, n), 1:n)
put("corP", names(X), as.numeric(p))
p <- screen.corP(y, X, gaussian(), rep(1, n), 1:n, minPvalue = 1e-12, minscreen = 2)
put("corP_min", names(X), as.numeric(p))
p <- screen.corRank(y, X, gaussian(), rank = 4)
put("corRank", names(X), as.numeric(p))
task_on <- function(folds) sl3_Task$new(data.table::data.table(X, y = y),
  covariates = names(X), outcome = "y", folds = folds)
learners <- function() list(
  Lrnr_glm$new(), Lrnr_mean$new(),
  make_learner(Pipeline,
    Lrnr_screener_correlation$new(type = "rank", num_screen = 2), Lrnr_glm$new()))
ensemble <- function(folds) suppressWarnings(Lrnr_sl$new(learners = learners(),
  metalearner = Lrnr_nnls$new(convex = TRUE))$train(task_on(folds)))
for (scheme in c("kfold", "rolling")) {
  folds <- if (scheme == "kfold")
    lapply(1:4, function(k) make_fold(k, which(f != k), which(f == k))) else
    folds_rolling_origin(n, first_window = 24, validation_size = 8, gap = 1,
                         batch = 5)
  sl <- ensemble(folds)
  who <- c("glm", "mean", "screened")
  put(paste0(scheme, "_weight"), who, unname(sl$coefficients))
  if (scheme == "kfold") {
    risk <- sl$cv_risk(loss_squared_error)
    put("kfold_risk", who, risk$MSE)
    imp <- suppressWarnings(importance(sl, type = "remove",
      fold_number = "validation", importance_metric = "difference"))
    put("remove_difference", imp$covariate, imp[[2]])
  }
}
res <- do.call(rbind, out)
res$versions <- paste0("SuperLearner ", packageVersion("SuperLearner"),
                       ", sl3 ", packageVersion("sl3"))
write.csv(res, "sl_tools_r.csv", row.names = FALSE)
