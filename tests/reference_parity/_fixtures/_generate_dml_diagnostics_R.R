#!/usr/bin/env Rscript
# Reference numbers for sp.dml_diagnostics.
#
#   Rscript tests/reference_parity/_fixtures/_generate_dml_diagnostics_R.R
#
# Reads _fixtures/ml_causal_panel.csv (y, d, x1..x3 and a fold column),
# writes _fixtures/dml_diagnostics_R.json.
#
# DoubleML (R) fits the partially linear model with linear-regression
# learners on the folds in the CSV, so nothing is random. The diagnostics
# are then plain R summaries of DoubleML's own cross-fitted residuals:
# quantiles (type 7) of |d - m_hat|, the standard deviation, skewness and
# excess kurtosis (moment estimators, e1071 type 1) of the centred outcome
# residual, and the correlation of each covariate with both residuals.
suppressMessages({
  library(DoubleML)
  library(mlr3)
  library(mlr3learners)
  library(e1071)
  library(jsonlite)
})
lgr::get_logger("mlr3")$set_threshold("warn")

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
df <- read.csv(file.path(here, "ml_causal_panel.csv"))
xs <- c("x1", "x2", "x3")
dt <- double_ml_data_from_data_frame(df, y_col = "y", d_cols = "d", x_cols = xs)

folds <- sort(unique(df$fold))
smpls <- list(list(
  train_ids = lapply(folds, function(f) which(df$fold != f)),
  test_ids = lapply(folds, function(f) which(df$fold == f))
))
m <- DoubleMLPLR$new(dt, ml_l = lrn("regr.lm"), ml_m = lrn("regr.lm"),
                     score = "partialling out", draw_sample_splitting = FALSE)
m$set_sample_splitting(smpls)
m$fit(store_predictions = TRUE)

y_res <- df$y - as.numeric(m$predictions$ml_l[, 1, 1])
d_res <- df$d - as.numeric(m$predictions$ml_m[, 1, 1])
centred <- y_res - mean(y_res)
q <- function(p) unname(quantile(abs(d_res), p, type = 7))

res <- list(
  meta = list(
    R = R.version.string,
    DoubleML = as.character(packageVersion("DoubleML")),
    mlr3 = as.character(packageVersion("mlr3")),
    mlr3learners = as.character(packageVersion("mlr3learners")),
    e1071 = as.character(packageVersion("e1071")),
    n = nrow(df), n_folds = length(folds)
  ),
  estimate = unname(m$coef), se = unname(m$se),
  overlap = list(min = min(abs(d_res)), p10 = q(0.10), median = q(0.50),
                 p90 = q(0.90), max = max(abs(d_res))),
  score = list(sd = sd(centred), skew = skewness(centred, type = 1),
               kurtosis = kurtosis(centred, type = 1)),
  balance = lapply(setNames(xs, xs), function(v)
    list(corr_d_resid = cor(df[[v]], d_res), corr_y_resid = cor(df[[v]], y_res)))
)
writeLines(toJSON(res, digits = 17, auto_unbox = TRUE, pretty = TRUE),
           file.path(here, "dml_diagnostics_R.json"))
