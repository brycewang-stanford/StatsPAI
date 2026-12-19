#!/usr/bin/env Rscript
# Reference numbers for sp.forest_group_effects (pooled forests),
# sp.calibrate_cate, sp.forest_diagnostics and sp.honest_variance, with the
# forest held fixed.
#
#   Rscript tests/reference_parity/_fixtures/_generate_forest_ops_R.R
#
# Reads _fixtures/ml_causal_cate.csv (written by _generate_ml_causal_data.py),
# writes _fixtures/forest_ops_R.json.
#
# The forest is the only stochastic factor. It is grown once, here, and its
# out-of-bag tau.hat, Y.hat and W.hat go into the fixture. Everything else is
# a deterministic function of those vectors and the data.
suppressMessages({
  library(grf)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
df <- read.csv(file.path(here, "ml_causal_cate.csv"))
X <- as.matrix(df[, paste0("x", 1:5)])
Y <- df$y
W <- df$w
n <- nrow(df)

cf <- causal_forest(X, Y, W, num.trees = 2000, seed = 20261220)
tau_hat <- as.numeric(predict(cf)$predictions)
w_hat <- as.numeric(cf$W.hat)

subset_ate <- function(mask) {
  r <- average_treatment_effect(cf, target.sample = "all", subset = mask)
  list(estimate = unname(r[["estimate"]]), se = unname(r[["std.err"]]),
       n = sum(mask), forest_mean = mean(tau_hat[mask]))
}

# Supplied labels: three groups of unequal size.
label <- ifelse(df$x1 > 0.5, "high", ifelse(df$x2 > 0, "mid", "low"))
by_label <- lapply(split(seq_len(n), label), function(idx) {
  subset_ate(seq_len(n) %in% idx)
})

# Quartiles of the out-of-bag prediction: ranks with ties broken by row
# order, group = floor((rank - 1) * 4 / n).
quartile <- pmin(((rank(tau_hat, ties.method = "first") - 1) * 4) %/% n, 3)
by_quartile <- lapply(0:3, function(q) subset_ate(quartile == q))

tc <- test_calibration(cf)  # HC3
b <- unname(tc[, 1])
tau_bar <- mean(tau_hat)
all_rows <- average_treatment_effect(cf, target.sample = "all")

res <- list(
  meta = list(
    R = R.version.string,
    grf = as.character(packageVersion("grf")),
    num_trees = 2000, seed = 20261220, n = n
  ),
  tau_hat = tau_hat,
  y_hat = as.numeric(cf$Y.hat),
  w_hat = w_hat,
  label = label,
  group_effects = list(by_label = by_label, by_quartile = by_quartile),
  ate_all = list(estimate = unname(all_rows[["estimate"]]),
                 se = unname(all_rows[["std.err"]])),
  calibration = list(
    coef = b, se = unname(tc[, 2]), t = unname(tc[, 3]),
    p_one_sided = unname(tc[, 4]), rows = rownames(tc),
    tau_bar = tau_bar,
    # fitted calibration map: mean coefficient times the mean prediction
    # plus the differential coefficient times the centred prediction
    calibrated = b[1] * tau_bar + b[2] * (tau_hat - tau_bar)
  ),
  describe = list(
    cate_mean = mean(tau_hat), cate_sd = sd(tau_hat),
    cate_min = min(tau_hat), cate_max = max(tau_hat),
    cate_iqr = IQR(tau_hat),  # quantile type 7
    pscore_min = min(w_hat), pscore_max = max(w_hat),
    overlap_share = mean(w_hat >= 0.3 & w_hat <= 0.7),
    n_low_pscore = sum(w_hat < 0.3), n_high_pscore = sum(w_hat > 0.7),
    n_treated = sum(W == 1), n_control = sum(W == 0)
  )
)
writeLines(toJSON(res, digits = 17, auto_unbox = TRUE, pretty = TRUE),
           file.path(here, "forest_ops_R.json"))
