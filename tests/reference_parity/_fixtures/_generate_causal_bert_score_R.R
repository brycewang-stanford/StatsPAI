# Reference values for tests/reference_parity/test_causal_bert_score_parity.py
#
# sp.causal_bert trains a network for the propensity and the two outcome
# regressions and puts the held-out predictions into the augmented
# inverse-probability score. The network is random; the score is not. The R
# package AIPW (CRAN; Zhong, Kennedy, Bodnar, Naimi) computes the same score
# from user-supplied nuisance values (AIPW_nuis), with the propensity
# truncated to [g.bound, 1 - g.bound]: its "Mean Difference" row is the
# average treatment effect and its standard error.
#
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_causal_bert_score_R.R

fx <- "tests/reference_parity/_fixtures"
suppressPackageStartupMessages({
  library(AIPW)
  library(jsonlite)
})
d <- read.csv(file.path(fx, "causal_bert_score.csv"))
num <- function(v) format(as.numeric(v), digits = 17)
one <- function(bound) {
  o <- AIPW_nuis$new(Y = d$y, A = d$t, mu0 = d$mu0, mu1 = d$mu1,
                     raw_p_score = d$ps, verbose = FALSE, stratified_fitted = FALSE)
  suppressMessages(o$summary(g.bound = bound))
  r <- o$result["Mean Difference", ]
  list(trim = bound, estimate = num(r[["Estimate"]]), se = num(r[["SE"]]),
       n_trimmed = sum(d$ps < bound | d$ps > 1 - bound))
}
out <- list(
  ate = list(t01 = one(0.01), t05 = one(0.05)),
  n = nrow(d),
  versions = list(R = R.version.string, AIPW = as.character(packageVersion("AIPW")))
)
writeLines(toJSON(out, auto_unbox = TRUE, pretty = TRUE, digits = NA),
           file.path(fx, "causal_bert_score_R.json"))
cat("wrote causal_bert_score_R.json\n")
