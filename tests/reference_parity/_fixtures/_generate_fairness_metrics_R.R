# Reference values for tests/reference_parity/test_fairness_metrics_r_parity.py
#
# Three independent R implementations, all run as black boxes on
# fairness_metrics_data.csv (written by _generate_fairness_metrics_data.py):
#
# * fairness (Kozodoi and Varga; MIT): prop_parity / equal_odds / fpr_parity
#   report the positive-prediction rate, the true-positive rate and the
#   false-positive rate of every group.
# * mlr3fairness (LGPL-3): the measures fairness.cv, fairness.tpr and
#   fairness.fpr are the largest absolute between-group difference of the
#   same three rates; fairness.eod is the MEAN of the TPR and FPR gaps
#   (StatsPAI reports their MAX, the worst violation of either equality).
# * stats::lm residuals of each feature on the protected attribute, and
#   fairml::frrm (Scutari; MIT), whose auxiliary model is the same
#   regression of the predictors on the sensitive attributes (its
#   coefficients are used to form the decorrelated predictors).
#
# Install into a private library outside the repository, e.g.
#   R_LIBS=~/.statspai-rlib-pc-mlcausal2 Rscript -e \
#     'install.packages(c("fairness", "mlr3fairness", "fairml"))'
# Run from the repository root:
#   R_LIBS=~/.statspai-rlib-pc-mlcausal2 Rscript \
#     tests/reference_parity/_fixtures/_generate_fairness_metrics_R.R

fx <- "tests/reference_parity/_fixtures"
suppressPackageStartupMessages({
  library(fairness)
  library(mlr3)
  library(mlr3fairness)
  library(fairml)
  library(jsonlite)
})

d <- read.csv(file.path(fx, "fairness_metrics_data.csv"))
d$g3n <- as.character(d$g3n)
d$g2c <- as.character(d$g2)
groups <- c(g3 = "g3", g3n = "g3n", g2 = "g2c")

rates <- function(fun, row, g) {
  base <- sort(unique(d[[g]]))[1]
  m <- fun(data = d, outcome = "label", group = g, preds = "pred",
           base = base)$Metric
  as.list(m[row, ])
}

gaps <- function(g) {
  dd <- data.frame(label = factor(d$label, levels = c("1", "0")),
                   g = factor(d[[g]]))
  task <- TaskClassif$new("t", dd, target = "label", positive = "1")
  task$col_roles$pta <- "g"
  p <- PredictionClassif$new(
    row_ids = seq_len(nrow(dd)), truth = dd$label,
    response = factor(d$pred, levels = c("1", "0"))
  )
  one <- function(k) unname(p$score(msr(k), task = task))
  list(rate = one("fairness.cv"), tpr = one("fairness.tpr"),
       fpr = one("fairness.fpr"), eod_mean = one("fairness.eod"))
}

metrics <- list()
for (name in names(groups)) {
  g <- groups[[name]]
  metrics[[name]] <- list(
    rate = rates(prop_parity, "Proportion", g),
    tpr = rates(equal_odds, "Sensitivity", g),
    fpr = rates(fpr_parity, "FPR", g),
    gap = gaps(g)
  )
}

# orthogonal_to_bias: residuals of each feature on the protected attribute
X <- as.matrix(d[, c("x1", "x2")])
resid_lm <- function(rhs) {
  r <- residuals(lm(as.formula(paste("cbind(x1, x2) ~", rhs)), data = d))
  list(x1 = unname(r[, "x1"]), x2 = unname(r[, "x2"]))
}
d$g2num <- as.numeric(d$g2)
resid_fairml <- function(sens) {
  m <- frrm(response = d$score, predictors = d[, c("x1", "x2")],
            sensitive = sens, unfairness = 1)
  S <- model.matrix(~ ., data = sens)
  r <- X - S %*% m$auxiliary$coefficients
  list(x1 = unname(r[, "x1"]), x2 = unname(r[, "x2"]))
}
residuals_out <- list(
  g3 = list(lm = resid_lm("factor(g3)"),
            fairml = resid_fairml(data.frame(g = factor(d$g3)))),
  g3n = list(lm = resid_lm("factor(g3n)")),
  g2 = list(lm = resid_lm("g2num"),
            fairml = resid_fairml(data.frame(g = d$g2num)))
)

out <- list(
  versions = list(
    R = R.version.string,
    fairness = as.character(packageVersion("fairness")),
    mlr3fairness = as.character(packageVersion("mlr3fairness")),
    mlr3 = as.character(packageVersion("mlr3")),
    fairml = as.character(packageVersion("fairml"))
  ),
  n = nrow(d),
  metrics = metrics,
  residuals = residuals_out
)
write(toJSON(out, auto_unbox = TRUE, digits = I(17), pretty = TRUE),
      file.path(fx, "fairness_metrics_R.json"))
cat("wrote fairness_metrics_R.json\n")
