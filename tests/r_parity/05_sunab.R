# StatsPAI Sun-Abraham parity (R side) -- Module 05.
#
# Reads data/05_sunab.csv (the StatsPAI mpdta replica) and runs
# fixest::feols(lemp ~ sunab(first_treat, year) | countyreal + year,
#               cluster = ~countyreal).
#
# Rows emitted (taken from fixest's own aggregation; the one derived row
# is event_time_avg_ATT):
#   weighted_avg_ATT      summary(fit, agg = "att"): cohort-size weighted
#                         post-treatment ATT and its clustered SE.
#   event_time_avg_ATT    equal-weighted mean of the post att_rel_<e>,
#                         a linear combination of fixest's cell
#                         coefficients (see the block that builds it).
#   att_rel_<e>           coeftable(fit): fixest's default per-relative-
#                         time aggregation (cohort shares treated as fixed
#                         in the variance).
#   att_rel_<e>_fixedshare identical numbers under a second name, so the
#                         Python side can pin its share_variance=False
#                         path (fixest convention) at machine level while
#                         its default share_variance=True path (Sun &
#                         Abraham 2021 Prop. 3 / Stata eventstudyinteract)
#                         is compared to the att_rel_<e> rows and differs
#                         from fixest by exactly the documented cohort-share
#                         term at multi-cohort relative times.
#
# Tolerance: rel_est 1e-6 (machine level); rel_se budget registered in
# compare.py::TOLERANCES with the share-term mechanism.

.args <- commandArgs(trailingOnly = FALSE)
.file_arg <- grep("^--file=", .args, value = TRUE)
.script_dir <- if (length(.file_arg) > 0) {
  dirname(normalizePath(sub("^--file=", "", .file_arg[1])))
} else {
  getwd()
}
source(file.path(.script_dir, "_common.R"))

suppressPackageStartupMessages({
  library(fixest)
})

MODULE <- "05_sunab"

df <- read_csv_strict(MODULE)
df$first_treat <- as.numeric(df$first_treat)

fit <- fixest::feols(
  lemp ~ sunab(first_treat, year) | countyreal + year,
  data = df,
  cluster = ~ countyreal
)

# Aggregated post-treatment ATT (cohort-size weighted) with its SE.
agg_tab <- fixest::coeftable(summary(fit, agg = "att"))
att_row <- which(rownames(agg_tab) == "ATT")
if (length(att_row) != 1L) att_row <- 1L

rows <- list(
  parity_row(
    module    = MODULE,
    statistic = "weighted_avg_ATT",
    estimate  = unname(agg_tab[att_row, "Estimate"]),
    se        = unname(agg_tab[att_row, "Std. Error"]),
    n         = nrow(df)
  )
)

# Per-relative-time coefficients: fixest's native sunab aggregation.
es_tab <- fixest::coeftable(fit)
rel <- as.integer(sub("^year::(-?\\d+)$", "\\1", rownames(es_tab)))
keep <- !is.na(rel)
es_tab <- es_tab[keep, , drop = FALSE]
rel <- rel[keep]

for (j in order(rel)) {
  est <- unname(es_tab[j, "Estimate"])
  se  <- unname(es_tab[j, "Std. Error"])
  for (suffix in c("", "_fixedshare")) {
    rows[[length(rows) + 1L]] <- parity_row(
      module    = MODULE,
      statistic = paste0("att_rel_", rel[j], suffix),
      estimate  = est,
      se        = se,
      n         = nrow(df)
    )
  }
}

# Equal-weighted mean of the post-treatment event-time effects. fixest
# reports the per-relative-time aggregates and their SEs but not their
# joint covariance, so this row is a linear combination of fixest's own
# cell coefficients, coef(fit, agg = FALSE) and vcov(fit, agg = FALSE):
# each relative time weights its cohort cells by treated cell size, and the
# post relative times get equal weight. The weights are not taken on
# trust: they must reproduce fixest's own per-relative-time estimates and
# standard errors before the average is formed.
b_raw <- stats::coef(fit, agg = FALSE)
V_raw <- stats::vcov(fit, agg = FALSE)
cell <- regmatches(
  names(b_raw),
  # ":{2}" rather than a literal double colon after "cohort": the lock
  # coverage test reads `name::` in a script as a package reference.
  regexec("^year::(-?[0-9]+):cohort:{2}([0-9]+)$", names(b_raw))
)
stopifnot(all(lengths(cell) == 3L))
cell_rel <- as.integer(vapply(cell, `[`, "", 2))
cell_g <- as.numeric(vapply(cell, `[`, "", 3))
cell_n <- mapply(
  function(e, g) sum(df$first_treat == g & df$year - df$first_treat == e),
  cell_rel, cell_g
)
rels <- sort(unique(cell_rel))
A <- t(sapply(rels, function(e) {
  w <- ifelse(cell_rel == e, cell_n, 0)
  w / sum(w)
}))
b_agg <- drop(A %*% b_raw)
V_agg <- A %*% V_raw %*% t(A)
agg_names <- paste0("year::", rels)
stopifnot(
  max(abs(b_agg - es_tab[agg_names, "Estimate"])) < 1e-12,
  max(abs(sqrt(diag(V_agg)) / es_tab[agg_names, "Std. Error"] - 1)) < 1e-12
)
w_post <- as.numeric(rels >= 0) / sum(rels >= 0)
rows[[length(rows) + 1L]] <- parity_row(
  module    = MODULE,
  statistic = "event_time_avg_ATT",
  estimate  = sum(w_post * b_agg),
  se        = sqrt(drop(t(w_post) %*% V_agg %*% w_post)),
  n         = nrow(df)
)

write_results(
  MODULE, rows,
  extra = list(
    cluster = "countyreal",
    ssc = "fixest default: adj=TRUE, fixef.K='nested', cluster.adj=TRUE",
    event_time_avg_ATT = paste(
      "derived on the reference side: a linear combination of",
      "coef(fit, agg = FALSE) / vcov(fit, agg = FALSE) with cell-size",
      "weights checked against fixest's own per-relative-time table",
      "(estimates and SEs to 1e-12); shares held fixed."
    ),
    variance_convention = paste(
      "fixest::sunab treats the cohort shares as fixed when aggregating",
      "cohort-by-relative-time coefficients; Sun & Abraham (2021, Prop. 3)",
      "and Stata eventstudyinteract add the share-estimation term."
    )
  )
)
