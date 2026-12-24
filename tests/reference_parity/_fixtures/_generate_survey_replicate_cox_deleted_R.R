# Replicate Cox fits (Efron ties) with the deleted rows really deleted, for
# test_survey_replicate_parity.py. svycoxph keeps them with a tiny weight and
# they still count in Efron's number of tied deaths.
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_survey_replicate_cox_deleted_R.R
suppressMessages(library(survival))
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "survey_replicate_data.csv"))
ctl <- coxph.control(eps = 1e-14, toler.chol = 1e-16, iter.max = 100)
reps <- lapply(grep("^jk1_?[0-9]+$", names(d), value = TRUE), function(v) {
  d$ww <- d[[v]]
  coef(coxph(Surv(time, status) ~ x1 + x2, data = d[d$ww > 0, ], weights = ww,
             ties = "efron", control = ctl))
})
writeLines(jsonlite::toJSON(list(
  versions = c(R = R.version.string, survival = format(packageVersion("survival"))),
  jk1 = unname(do.call(rbind, reps))), digits = I(17), pretty = TRUE),
  file.path(here, "survey_replicate_cox_deleted_R.json"))
