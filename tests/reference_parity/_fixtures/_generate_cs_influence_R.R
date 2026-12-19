#!/usr/bin/env Rscript
# =====================================================================
#  Reference values for sp.influence_functions / sp.aggte_from_influence.
#
#  did::att_gt on the bundled Cheng-Hoekstra castle panel
#  (src/statspai/datasets/data/castle_2013.csv, the bytes the test reads):
#  never-treated controls, doubly robust, base_period = "universal"
#  (StatsPAI's default), no covariates, analytic inference.
#
#  Written to cs_influence_R.json:
#    * the n x (g, t) influence-function matrix att_gt returns (inffunc),
#      with the unit each row belongs to;
#    * ATT(g, t) and its standard error;
#    * did::aggte of each type (overall and per-cell estimate and SE).
#
#      Rscript tests/reference_parity/_fixtures/_generate_cs_influence_R.R
#
#  Environment: R 4.5.2 / did 2.5.1
# =====================================================================
suppressPackageStartupMessages({library(did); library(jsonlite)})
.a <- commandArgs(trailingOnly = FALSE)
.f <- sub("^--file=", "", .a[grep("^--file=", .a)])
OUT <- if (length(.f)) dirname(normalizePath(.f[1])) else "."
CSV <- file.path(OUT, "..", "..", "..", "src", "statspai", "datasets", "data",
                 "castle_2013.csv")
df <- read.csv(CSV)
df$gvar <- ifelse(is.na(df$effyear), 0, df$effyear)

out <- att_gt(yname = "l_homicide", tname = "year", idname = "sid",
              gname = "gvar", data = df, control_group = "nevertreated",
              bstrap = FALSE, cband = FALSE, est_method = "dr",
              base_period = "universal")
inf <- as.matrix(out$inffunc)
# Row i of inffunc belongs to the i-th unit of did's preprocessed data
# (sorted by cohort, then unit), not to the i-th unit of the input.
ids <- unique(out$DIDparams$data$sid)
stopifnot(nrow(inf) == length(ids), setequal(ids, df$sid))

agg <- list()
for (ty in c("simple", "dynamic", "group", "calendar")) {
  a <- aggte(out, type = ty, bstrap = FALSE, cband = FALSE)
  agg[[ty]] <- list(overall_att = a$overall.att, overall_se = a$overall.se,
                    egt = as.numeric(a$egt), att_egt = as.numeric(a$att.egt),
                    se_egt = as.numeric(a$se.egt))
}
a <- aggte(out, type = "dynamic", min_e = -3, max_e = 4, bstrap = FALSE,
           cband = FALSE)
agg[["dynamic_m3_4"]] <- list(
  overall_att = a$overall.att, overall_se = a$overall.se,
  egt = as.numeric(a$egt), att_egt = as.numeric(a$att.egt),
  se_egt = as.numeric(a$se.egt))

res <- list(
  `_meta` = list(R = R.version.string,
                 did = as.character(packageVersion("did")),
                 call = paste("att_gt(l_homicide, year, sid, gvar,",
                              "control_group='nevertreated', est_method='dr',",
                              "base_period='universal', bstrap=FALSE)")),
  unit = ids,
  group = as.numeric(out$group), time = as.numeric(out$t),
  att = as.numeric(out$att), se = as.numeric(out$se),
  inffunc = lapply(seq_len(ncol(inf)), function(j) as.numeric(inf[, j])),
  aggte = agg)
writeLines(toJSON(res, digits = 17, auto_unbox = TRUE, pretty = FALSE,
                  na = "null"),
           file.path(OUT, "cs_influence_R.json"))
cat("wrote", nrow(inf), "x", ncol(inf), "\n")
