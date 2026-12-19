# Reference values for tests/reference_parity/test_diagnose_parity.py
# (sp.diagnose against lmtest::bptest, lmtest::resettest and car::vif).
# Run from this folder: Rscript _generate_diagnose_R.R
# Reads diagnose.csv; writes diagnose_R.json at 17 significant digits.
suppressPackageStartupMessages({
  library(lmtest)
  library(car)
  library(jsonlite)
})
d <- read.csv("diagnose.csv")
one <- function(formula) {
  fit <- lm(formula, data = d)  # na.action = na.omit: complete cases
  bp <- bptest(fit)             # studentized (Koenker), all regressors
  rs <- resettest(fit)          # power = 2:3, type = "fitted"
  v <- if (length(coef(fit)) > 2) car::vif(fit) else NULL
  list(
    nobs = nobs(fit),
    bp = list(statistic = unname(bp$statistic), df = unname(bp$parameter),
              pvalue = unname(bp$p.value)),
    reset = list(statistic = unname(rs$statistic), df1 = unname(rs$parameter[1]),
                 df2 = unname(rs$parameter[2]), pvalue = unname(rs$p.value)),
    vif = if (is.null(v)) NULL else as.list(v)
  )
}
out <- list(
  versions = list(R = R.version.string,
                  lmtest = as.character(packageVersion("lmtest")),
                  car = as.character(packageVersion("car"))),
  x123 = one(y ~ x1 + x2 + x3),
  x13 = one(y ~ x1 + x3),
  x32 = one(y ~ x3 + x2)
)
write(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE), "diagnose_R.json")
