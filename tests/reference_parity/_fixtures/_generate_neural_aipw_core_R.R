# Reference values for tests/reference_parity/test_neural_aipw_core_r_parity.py
#
# drtmle (Benkeser; MIT) is run as a black box with the nuisance values
# supplied (Qn = outcome predictions under each arm, gn = propensities), so
# that nothing is estimated on the R side: its AIPTW marginal means, their
# covariance and the contrast E[Y(1)] - E[Y(0)] are functions of the same
# numbers StatsPAI's estimators ended with. tolg = 0 switches off drtmle's
# own propensity truncation (the propensities arrive already clipped).
#
# spdep (GPL, black box) builds the row-standardised spatial weights of the
# gnn block's network; lag.listw applied once and twice to each covariate
# gives the propagated features [X, WX, W^2 X] that sp.gnn_causal returns
# as feature_map. zero.policy = TRUE gives units without neighbours a lag
# of zero.
#
# Run from the repository root (drtmle 1.1.2 and spdep from CRAN):
#   Rscript tests/reference_parity/_fixtures/_generate_neural_aipw_core_R.R

fx <- "tests/reference_parity/_fixtures"
suppressPackageStartupMessages({
  library(drtmle)
  library(spdep)
  library(jsonlite)
})

dat <- read.csv(file.path(fx, "neural_aipw_core_data.csv"))
edges <- read.csv(file.path(fx, "neural_aipw_core_edges.csv"))

aiptw <- function(d) {
  fit <- drtmle(
    W = d[, c("x1", "x2")], A = d$d, Y = d$y, a_0 = c(1, 0),
    family = gaussian(), Qn = list(d$mu1, d$mu0), gn = list(d$e, 1 - d$e),
    glm_Qr = "gn", glm_gr = "Qn", maxIter = 1, tolg = 0, stratify = FALSE,
    returnModels = FALSE
  )
  ate <- ci(fit, est = "aiptw", contrast = c(1, -1))$aiptw
  wald <- wald_test(fit, est = "aiptw", contrast = c(1, -1))$aiptw
  list(
    ey1 = fit$aiptw$est[1], ey0 = fit$aiptw$est[2],
    cov = fit$aiptw$cov,
    ate = unname(ate[1, "est"]),
    se = sqrt(drop(c(1, -1) %*% fit$aiptw$cov %*% c(1, -1))),
    ci_low = unname(ate[1, "cil"]), ci_high = unname(ate[1, "ciu"]),
    z = unname(wald[1, "zstat"]), p = unname(wald[1, "pval"])
  )
}

gnn <- dat[dat$block == "gnn", ]
n <- nrow(gnn)
A <- matrix(0, n, n)
A[cbind(edges$i, edges$j)] <- 1
A[cbind(edges$j, edges$i)] <- 1
lw <- mat2listw(A, style = "W", zero.policy = TRUE)
lag1 <- function(v) lag.listw(lw, v, zero.policy = TRUE)
features <- cbind(
  gnn$x1, gnn$x2,
  lag1(gnn$x1), lag1(gnn$x2),
  lag1(lag1(gnn$x1)), lag1(lag1(gnn$x2))
)

out <- list(
  versions = list(
    R = R.version.string,
    drtmle = as.character(packageVersion("drtmle")),
    spdep = as.character(packageVersion("spdep"))
  ),
  aiptw = list(
    dragonnet = aiptw(dat[dat$block == "dragonnet", ]),
    gnn = aiptw(gnn)
  ),
  gnn_features = features,
  gnn_isolates = which(rowSums(A) == 0)
)
write(toJSON(out, auto_unbox = TRUE, digits = I(17), pretty = FALSE),
      file.path(fx, "neural_aipw_core_R.json"))
cat("wrote neural_aipw_core_R.json\n")
print(out$aiptw$dragonnet[c("ate", "se", "ci_low", "ci_high", "z", "p")])
