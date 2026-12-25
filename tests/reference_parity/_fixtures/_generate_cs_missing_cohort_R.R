# Never-treated units whose cohort is missing (2026-12-25).
# Data: cs_missing_cohort.csv, the castle-doctrine panel; `effyear` is empty for
# the never-treated states. R `did` 2.5.1 as a black box, with the code 0.
# Run: Rscript _generate_cs_missing_cohort_R.R
suppressMessages({library(did); library(jsonlite)})
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f))
d <- read.csv(file.path(here, "cs_missing_cohort.csv"))
d$g <- ifelse(is.na(d$effyear), 0, d$effyear)
out <- list(version = as.character(packageVersion("did")))
fit <- function(x, cg, ...) {
  r <- suppressWarnings(suppressMessages(att_gt(yname = "l_homicide", gname = "g",
    tname = "year", data = x, control_group = cg, est_method = "dr",
    base_period = "varying", bstrap = FALSE, cband = FALSE, ...)))
  a <- suppressWarnings(aggte(r, type = "simple", na.rm = TRUE))
  list(att = a$overall.att, se = a$overall.se, g = r$group, t = r$t,
       att_gt = r$att, se_gt = r$se)
}
for (cg in c("nevertreated", "notyettreated")) {
  out$cross_section[[cg]] <- fit(d, cg, panel = FALSE)
  out$unbalanced[[cg]] <- fit(d[-c(4, 41, 78), ], cg, idname = "sid",
                              allow_unbalanced_panel = TRUE)
}
write_json(out, file.path(here, "cs_missing_cohort_R.json"), digits = NA,
           auto_unbox = TRUE, pretty = TRUE)
