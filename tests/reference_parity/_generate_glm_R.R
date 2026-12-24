#!/usr/bin/env Rscript
# Frozen reference for sp.glm vs base R stats::glm (binomial logit + Poisson log).
# IRLS converges to the same unpenalized MLE, so coefficients and model-based
# SEs match to machine precision. epsilon is far below R's default 1e-8: glm()
# takes its covariance from the working weights of the iteration BEFORE the
# last, so at the default the standard errors lag the coefficients (8e-5
# relative here, against 1e-13 for the coefficients). The default fit is kept
# under `default_se` to show it. Regenerate:
#   Rscript tests/reference_parity/_generate_glm_R.R
suppressPackageStartupMessages({library(jsonlite)})
df <- read.csv("tests/reference_parity/_fixtures/glm_data.csv")

ctl <- glm.control(epsilon = 1e-15, maxit = 100)
fit_b <- glm(yb ~ x1 + x2, data = df, family = binomial(), control = ctl)
fit_p <- glm(yc ~ x1 + x2, data = df, family = poisson(), control = ctl)

pack <- function(fit) {
  d <- update(fit, control = glm.control())
  s <- summary(fit)
  list(
    coef = as.list(coef(fit)),
    se = as.list(s$coefficients[, "Std. Error"]),
    default_se = as.list(summary(d)$coefficients[, "Std. Error"]),
    default_iterations = d$iter,
    deviance = unname(fit$deviance),
    null_deviance = unname(fit$null.deviance),
    aic = unname(fit$aic),
    loglik = unname(as.numeric(logLik(fit)))
  )
}

out <- list(
  binomial = pack(fit_b),
  poisson = pack(fit_p),
  provenance = list(
    r_version = R.version.string,
    generated_by = "tests/reference_parity/_generate_glm_R.R"
  )
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = 16, pretty = TRUE),
           "tests/reference_parity/_fixtures/glm_R.json")
cat("wrote glm_R.json\n")
