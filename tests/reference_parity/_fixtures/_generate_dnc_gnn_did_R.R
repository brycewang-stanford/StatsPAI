# Reference for tests/reference_parity/test_dnc_gnn_did_r_parity.py.
#
# What sp.dnc_gnn_did computes, written with base R only (stats::lm):
#   * post period: time >= treat for a treated unit; for a never-treated
#     unit, time >= the median first-treatment period over the treated rows;
#   * delta_i = mean post outcome - mean pre outcome of unit i;
#   * lm(delta ~ D + unit means of the negative controls [+ embedding]);
#     the estimate is the coefficient of D;
#   * the standard error is the standard deviation (divisor B - 1) of that
#     coefficient over the B = 100 unit resamples listed in
#     dnc_gnn_did_resamples.json (numpy's draws, which R cannot generate).
# Also recorded: lm's classical standard error (not what the function
# reports) and the unadjusted difference in mean deltas.
#
#   Rscript tests/reference_parity/_fixtures/_generate_dnc_gnn_did_R.R
suppressMessages(library(jsonlite))
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0) here <- "."
p <- read.csv(file.path(here, "dnc_gnn_did_panel.csv"))
emb <- read.csv(file.path(here, "dnc_gnn_did_embedding.csv"))
res <- fromJSON(file.path(here, "dnc_gnn_did_resamples.json"), simplifyVector = FALSE)
ref_time <- median(p$treat[p$treat > 0])
p$post <- ifelse(p$treat > 0, p$time >= p$treat, p$time >= ref_time)
ids <- sort(unique(p$id))
u <- data.frame(
  id = ids,
  delta = sapply(ids, function(i) mean(p$y[p$id == i & p$post]) -
                                  mean(p$y[p$id == i & !p$post])),
  D = sapply(ids, function(i) as.numeric(any(p$treat[p$id == i] > 0))),
  nco = sapply(ids, function(i) mean(p$nco[p$id == i])),
  nce = sapply(ids, function(i) mean(p$nce[p$id == i])))
u <- merge(u, emb, by = "id")
u <- u[order(u$id), ]
one <- function(f, seed) {
  fit <- lm(f, data = u)
  boot <- sapply(res[[as.character(seed)]], function(idx)
    coef(lm(f, data = u[unlist(idx) + 1, ]))[["D"]])
  list(estimate = coef(fit)[["D"]], se_boot = sd(boot),
       se_classical = summary(fit)$coefficients["D", "Std. Error"],
       n = nrow(u), seed = seed)
}
out <- list(
  R = R.version.string, ref_time = ref_time,
  naive = mean(u$delta[u$D == 1]) - mean(u$delta[u$D == 0]),
  plain_seed0 = one(delta ~ D + nco + nce, 0),
  plain_seed7 = one(delta ~ D + nco + nce, 7),
  embedding_seed0 = one(delta ~ D + nco + nce + deg + clust, 0),
  embedding_seed7 = one(delta ~ D + nco + nce + deg + clust, 7))
write_json(out, file.path(here, "dnc_gnn_did_R.json"), digits = NA, auto_unbox = TRUE)
