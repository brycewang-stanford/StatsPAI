# StatsPAI Changes-in-Changes parity (R side) -- Module 74.
#
# Reads data/74_cic.csv and runs qte::cic, the R implementation of the
# Athey-Imbens (2006) estimator. Tolerance: rel < 1e-6 on the ATT and on
# each quantile treatment effect.
#
# qte 2.1.0 replaced the two-period CiC(y ~ treat, t, tmin1, ...) with the
# staggered-adoption cic(yname, gname, tname, idname, ...): the treated
# group is coded by its first treated period (2) and the controls by 0.
# The ATT comes from gt_type = "att", the deciles from gt_type = "qtt";
# both are point estimates, so the bootstrap draws (biters) do not enter.
# qte 2.0.0's CiC() formed the counterfactual rank as ceil(k / n00 * n01)
# in floating point and took the next order statistic for 18 of the 288
# treated units here (ATT 1.9093840); 2.1.0 compares with a tolerance.

.args <- commandArgs(trailingOnly = FALSE)
.file_arg <- grep("^--file=", .args, value = TRUE)
.script_dir <- if (length(.file_arg) > 0) {
  dirname(normalizePath(sub("^--file=", "", .file_arg[1])))
} else {
  getwd()
}
source(file.path(.script_dir, "_common.R"))

suppressPackageStartupMessages({
  library(qte)
})

MODULE <- "74_cic"

df <- read_csv_strict(MODULE)
probs <- seq(0.1, 0.9, 0.1)

df$G <- ifelse(df$treat == 1, 2, 0)
fit_cic <- function(...) suppressWarnings(qte::cic(
  yname = "y", gname = "G", tname = "t", idname = "id", data = df,
  biters = 2, ...
))
att <- fit_cic()$attgt_results$att
qtt <- fit_cic(gt_type = "qtt", probs = probs)$overall$qtt
stopifnot(length(att) == 1, length(qtt) == length(probs))

rows <- list(
  parity_row(
    module    = MODULE,
    statistic = "cic_ATT",
    estimate  = as.numeric(att),
    se        = NA_real_,
    n         = nrow(df)
  )
)
for (k in seq_along(probs)) {
  rows[[length(rows) + 1]] <- parity_row(
    module    = MODULE,
    statistic = sprintf("qte_%02d", round(probs[k] * 100)),
    estimate  = as.numeric(qtt[k]),
    se        = NA_real_,
    n         = nrow(df)
  )
}

write_results(MODULE, rows, extra = list(
  package = "qte",
  version = as.character(utils::packageVersion("qte"))
))
