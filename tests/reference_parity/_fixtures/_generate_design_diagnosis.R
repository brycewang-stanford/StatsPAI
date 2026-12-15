# Reference for sp.diagnose_design: DeclareDesign 2.0.0.
# Usage: Rscript _generate_design_diagnosis.R   (in this directory)
suppressMessages({library(DeclareDesign); library(jsonlite)})
set.seed(20261214)
tau <- 0.3; N <- 60
design <-
  declare_model(N = N, X = rnorm(N), U = rnorm(N),
                potential_outcomes(Y ~ tau * Z * (1 + 0.3 * X) + 0.8 * X + U)) +
  declare_inquiry(ATE = mean(Y_Z_1 - Y_Z_0), Y0bar = mean(Y_Z_0)) +
  declare_assignment(Z = complete_ra(N, prob = 0.4)) +
  declare_measurement(Y = reveal_outcomes(Y ~ Z)) +
  declare_estimator(Y ~ Z, inquiry = "ATE", label = "plain") +
  declare_estimator(Y ~ Z + X, inquiry = "ATE", label = "adjusted")
# 1. diagnosands of a fixed set of simulations, by R's formulas
small <- diagnose_design(redesign(design, N = c(30, 60)), sims = 60,
                         bootstrap_sims = 0)
sims <- as.data.frame(small$simulations_df)
keep <- c("design", "sim_ID", "estimator", "inquiry", "estimate", "std.error",
          "p.value", "conf.low", "conf.high", "estimand")
write.csv(format(sims[keep], digits = 15, trim = TRUE),
          "design_diagnosis_sims.csv", row.names = FALSE, quote = FALSE)
# 2. the same design simulated often, for a comparison with StatsPAI's own draws
big <- diagnose_design(design, sims = 4000, bootstrap_sims = 200)
clean <- function(x) { x <- as.data.frame(x); x[!sapply(x, is.list)] }
write_json(list(small = clean(small$diagnosands_df),
                big = clean(big$diagnosands_df),
                versions = list(R = R.version.string,
                  DeclareDesign = as.character(packageVersion("DeclareDesign")),
                  estimatr = as.character(packageVersion("estimatr")))),
           "design_diagnosis_R.json", digits = NA, pretty = TRUE)
