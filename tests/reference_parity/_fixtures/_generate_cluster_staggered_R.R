# Reference for tests/reference_parity/test_cluster_staggered_did_parity.py.
#
# did 2.5.1 (Callaway and Sant'Anna; GPL, black box) on the cluster-period
# means of cluster_staggered_data.csv:
#   att_gt(control_group = "nevertreated", base_period = "universal",
#          est_method = "reg", no covariates, bstrap = FALSE)
# gives the group-time effects ATT(g, t). Recorded:
#   * every ATT(g, t);
#   * aggte(type = "dynamic", min_e = -3, max_e = 4): the event-study
#     effects and their average over event times 0..4. The three cohorts
#     have 18 clusters each, so did's cohort-size weights are equal weights;
#   * the same computation on each of the 100 cluster resamples listed in
#     cluster_staggered_resamples.json (a resampled cluster gets a new id).
#     Cohorts are not of equal size in a resample; the event-study effect of
#     a resample is taken as the equal-weight mean of ATT(g, g + e) over the
#     cohorts observed at e (StatsPAI's documented aggregation), and the
#     standard deviation (divisor 99) across resamples is the bootstrap
#     standard error.
#
#   Rscript tests/reference_parity/_fixtures/_generate_cluster_staggered_R.R
suppressMessages({library(did); library(jsonlite)})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0) here <- "."
raw <- read.csv(file.path(here, "cluster_staggered_data.csv"))
cl <- aggregate(y ~ cluster + time + first_treat, data = raw, FUN = mean)
cl <- cl[order(cl$cluster, cl$time), ]
fit_gt <- function(d) suppressWarnings(suppressMessages(att_gt(
  yname = "y", tname = "time", idname = "cluster", gname = "first_treat",
  data = d, control_group = "nevertreated", base_period = "universal",
  est_method = "reg", bstrap = FALSE, cband = FALSE, print_details = FALSE)))
rel <- -3:4
equal_weight <- function(g) {
  e <- g$t - g$group
  sapply(rel, function(k) { v <- g$att[e == k]; if (length(v)) mean(v) else NA })
}
full <- fit_gt(cl)
dyn <- aggte(full, type = "dynamic", min_e = -3, max_e = 4, bstrap = FALSE,
             cband = FALSE)
ids <- sort(unique(cl$cluster))
res <- fromJSON(file.path(here, "cluster_staggered_resamples.json"),
                simplifyVector = FALSE)
boot <- t(sapply(res$index, function(idx) {
  idx <- unlist(idx) + 1
  d <- do.call(rbind, lapply(seq_along(idx), function(j) {
    s <- cl[cl$cluster == ids[idx[j]], ]
    s$cluster <- j
    s
  }))
  es <- equal_weight(fit_gt(d))
  c(es, mean(es[rel >= 0], na.rm = TRUE))
}))
write_json(list(
  R = R.version.string, did = as.character(packageVersion("did")),
  att_gt = list(group = full$group, time = full$t, att = full$att),
  rel_time = rel, equal_weight = equal_weight(full),
  aggte_egt = dyn$egt, aggte_att = dyn$att.egt, aggte_overall = dyn$overall.att,
  aggte_overall_se = dyn$overall.se,
  boot_se = apply(boot[, seq_along(rel)], 2, sd),
  boot_overall_se = sd(boot[, length(rel) + 1]),
  boot_overall = boot[, length(rel) + 1]),
  file.path(here, "cluster_staggered_R.json"), digits = NA, auto_unbox = TRUE)
