# Folds of R origami for the schemes that draw no random number.
# Writes cv_folds_r.csv: one row per (case, fold, role, row position from 0).
library(origami)
out <- list()
add <- function(case, folds) {
  for (k in seq_along(folds)) {
    f <- folds[[k]]
    for (role in c("train", "valid")) {
      rows <- if (role == "train") f$training_set else f$validation_set
      out[[length(out) + 1]] <<- data.frame(
        case = case, fold = k - 1, role = role,
        rows = paste(sort(rows) - 1, collapse = " "))
    }
  }
}
add("loo", folds_loo(7))
add("resub", folds_resubstitution(5))
add("origin", folds_rolling_origin(20, first_window = 6, validation_size = 3,
                                   gap = 2, batch = 4))
add("origin1", folds_rolling_origin(9, first_window = 5, validation_size = 1))
add("window", folds_rolling_window(20, window_size = 6, validation_size = 3,
                                   gap = 2, batch = 4))
id <- rep(1:5, each = 8); time <- rep(1:8, 5)
add("pooled_origin", suppressMessages(folds_rolling_origin_pooled(
  40, t = 8, id = id, time = time, first_window = 4, validation_size = 2,
  gap = 1, batch = 1)))
add("pooled_window", suppressMessages(folds_rolling_window_pooled(
  40, t = 8, id = id, time = time, window_size = 3, validation_size = 2,
  gap = 0, batch = 2)))
# folds_vfold_rolling_origin_pooled is left out: the positions origami 1.0.8
# returns do not index the rows of the data (the validation set of its first
# fold is rows 1 and 2, that is periods 1 and 2 of unit 1, training periods).
res <- do.call(rbind, out)
res$version <- as.character(packageVersion("origami"))
write.csv(res, "cv_folds_r.csv", row.names = FALSE)
