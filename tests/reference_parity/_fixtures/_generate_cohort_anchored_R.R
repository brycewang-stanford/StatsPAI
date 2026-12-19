# Reference numbers for tests/reference_parity/test_cohort_anchored_parity.py
# sp.cohort_anchored_event_study computes, for each cohort g and relative
# time k, the difference in mean outcome changes between cohort g and the
# never-treated units from period g - 1 to g + k, then averages over cohorts
# with cohort-size weights. On a balanced panel without covariates that is
# did::att_gt(control_group = "nevertreated", base_period = "universal")
# followed by did::aggte(type = "dynamic"); R `did` is run here as a black box.
# Run from this directory: Rscript _generate_cohort_anchored_R.R
suppressPackageStartupMessages({
  library(did)
  library(jsonlite)
})
sim <- read.csv("design_robust_es_data.csv")
sim$g <- as.numeric(sim$g)
sub <- sim[sim$id <= 48, ]

run <- function(d, y, t, i, g, leads, lags, cluster = NULL) {
  a <- att_gt(
    yname = y, tname = t, idname = i, gname = g, data = d,
    control_group = "nevertreated", base_period = "universal",
    est_method = "reg", bstrap = FALSE, cband = FALSE,
    clustervars = cluster
  )
  e <- aggte(a, type = "dynamic", min_e = -leads, max_e = lags,
             bstrap = FALSE, cband = FALSE)
  list(
    leads = leads, lags = lags, cluster = cluster,
    rel_time = e$egt, att = e$att.egt, se_analytic = e$se.egt,
    overall_att = e$overall.att, overall_se_analytic = e$overall.se,
    n_units = length(unique(d[[i]]))
  )
}
out <- list(
  `_meta` = list(
    R = R.version.string, did = as.character(packageVersion("did")),
    DRDID = as.character(packageVersion("DRDID")),
    call = paste(
      "att_gt(control_group='nevertreated', base_period='universal',",
      "est_method='reg', bstrap=FALSE); aggte(type='dynamic', min_e, max_e)"
    )
  ),
  cases = list(
    # The first 48 units keep the test fast: the function draws a 200-fold
    # cluster bootstrap for its standard errors on every call.
    sub_w2 = c(list(data = "design_robust_es_data.csv", rows = "id <= 48"),
               run(sub, "y", "t", "id", "g", 2, 2)),
    sub_l1_g5_state = c(list(data = "design_robust_es_data.csv", rows = "id <= 48"),
                        run(sub, "y", "t", "id", "g", 1, 5, "st"))
  )
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null", na = "null"),
           "cohort_anchored_R.json")
