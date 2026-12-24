#!/usr/bin/env Rscript
# Frozen reference for sp.cloglog / sp.fracreg / sp.hurdle vs R.
#   * cloglog : stats::glm(binomial("cloglog"))
#   * fracreg : stats::glm(quasibinomial("logit"))  [fractional response]
#   * hurdle  : pscl::hurdle(dist="poisson", zero.dist="binomial")
# Regenerate: Rscript tests/reference_parity/_generate_glm_ext_R.R
suppressPackageStartupMessages({library(pscl); library(jsonlite)})
df <- read.csv("tests/reference_parity/_fixtures/glm_ext_data.csv")
# epsilon: at R's default 1e-8 the cloglog IRLS (Fisher scoring, linear
# convergence) stops 1e-5 short of the maximum
cl <- glm(ybin ~ x1 + x2, data = df, family = binomial("cloglog"),
          control = glm.control(epsilon = 1e-16, maxit = 500))
cl0 <- glm(ybin ~ x1 + x2, data = df, family = binomial("cloglog"))
fr <- glm(frac ~ x1 + x2, data = df, family = quasibinomial("logit"))
hu <- hurdle(ycount ~ x1 + x2, data = df, dist = "poisson", zero.dist = "binomial")
out <- list(
  cloglog = as.list(coef(cl)),
  cloglog_se_expected = as.list(summary(cl)$coefficients[, "Std. Error"]),
  cloglog_loglik = as.numeric(logLik(cl)),
  cloglog_default = as.list(coef(cl0)),
  fracreg = as.list(coef(fr)),
  hurdle_count = as.list(coef(hu, "count")),
  hurdle_zero = as.list(coef(hu, "zero")),
  provenance = list(r_version = R.version.string,
                    pscl_version = as.character(packageVersion("pscl")),
                    generated_by = "tests/reference_parity/_generate_glm_ext_R.R")
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = 16, pretty = TRUE),
           "tests/reference_parity/_fixtures/glm_ext_R.json")
cat("wrote glm_ext_R.json\n")
