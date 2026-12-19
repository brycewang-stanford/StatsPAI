#!/usr/bin/env Rscript
# randomForest with every source of randomness switched off (one tree, all
# rows without replacement, every predictor tried at each split), on
# ml_R_data.csv: fitted values, predictions at new points and the
# node-purity importance. Continuous predictors and a continuous outcome,
# so no split is tied and the tree is unique.
#
#   Rscript tests/reference_parity/_fixtures/_generate_random_forest_core_R.R
suppressMessages({library(randomForest); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "ml_R_data.csv")); n <- nrow(d)
new <- data.frame(a = c(.2, .5, .8), b = c(-1, 0, 1), c = c(.5, 1, 2))
out <- list(versions = list(R = R.version.string,
                            randomForest = as.character(packageVersion("randomForest"))))
for (size in c(5, 20, 50)) {
  set.seed(1)
  f <- randomForest(y ~ a + b + c, d, ntree = 1, replace = FALSE, sampsize = n,
                    mtry = 3, nodesize = size)
  out[[paste0("nodesize_", size)]] <- list(
    nodes = f$forest$ndbigtree, fitted = unname(predict(f, d)),
    new = unname(predict(f, new)),
    purity = as.list(importance(f)[, "IncNodePurity"]))
}
write_json(out, file.path(here, "random_forest_core_R.json"), digits = 17, auto_unbox = TRUE)
cat("wrote random_forest_core_R.json\n")
