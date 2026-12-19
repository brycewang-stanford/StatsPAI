# R gfoRmula 1.1.1 (McGrath, Lin, Zhang, Petito, Logan, Hernan and Young;
# GPL-3, run as a black box) seed-replication reference for sp.gformula_mc
# on teffects_wide.csv (1000 units, two periods).
#   cd tests/reference_parity/_fixtures && Rscript _generate_gformula_mc_R.R
# The same parametric models as sp.gformula_mc fits on these columns:
#   L1 ~ L0 + A0              (normal, drawn with the residual SD)
#   Y  ~ L0 + A0 + L1 + A1    (linear, end of follow-up)
# baseline L0 resampled from the data, static interventions (1,1) and (0,0).
# sim_trunc = FALSE: gfoRmula otherwise truncates simulated covariates to
# their observed range, which sp.gformula_mc does not do.
# 40 well-separated seeds (1000 + 100000 k), 20000 simulated histories each.
suppressMessages({library(gfoRmula); library(data.table)})
w <- read.csv("teffects_wide.csv")
long <- rbind(
  data.frame(id = w$id, t0 = 0L, L = w$L0, A = w$A0, Y = NA_real_),
  data.frame(id = w$id, t0 = 1L, L = w$L1, A = w$A1, Y = w$Y)
)
long <- as.data.table(long[order(long$id, long$t0), ])
one <- function(seed) {
  g <- suppressWarnings(suppressMessages(gformula_continuous_eof(
    obs_data = long, id = "id", time_name = "t0",
    covnames = c("L", "A"), covtypes = c("normal", "binary"),
    covparams = list(covmodels = c(L ~ lag1_L + lag1_A,
                                   A ~ L + lag1_L + lag1_A)),
    histories = c(lagged), histvars = list(c("A", "L")),
    outcome_name = "Y", ymodel = Y ~ lag1_L + lag1_A + L + A,
    intvars = list("A", "A"),
    interventions = list(list(c(static, rep(1, 2))), list(c(static, rep(0, 2)))),
    int_descript = c("always", "never"),
    nsimul = 20000, seed = seed, nsamples = 0, sim_trunc = FALSE,
    show_progress = FALSE, model_fits = TRUE)))
  r <- as.data.frame(g$result)
  list(always = r[r[["Interv."]] == 1, "g-form mean"],
       never = r[r[["Interv."]] == 2, "g-form mean"], fits = g$fits)
}
seeds <- 1000 + 100000 * (0:39)
runs <- lapply(seeds, one)
f <- runs[[1]]$fits
res <- list(
  meta = list(R = R.version.string,
              gfoRmula = as.character(packageVersion("gfoRmula")),
              nsimul = 20000, sim_trunc = FALSE),
  seeds = seeds,
  always = sapply(runs, function(r) r$always),
  never = sapply(runs, function(r) r$never),
  coef_L = as.list(coef(f$L)), coef_Y = as.list(coef(f$Y))
)
writeLines(jsonlite::toJSON(res, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           "gformula_mc_R.json")
