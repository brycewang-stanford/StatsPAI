#!/usr/bin/env Rscript
# ddecompose with observation weights, at three scales of the weights:
#   sp.ffl_decompose(weights=, quantile_convention="rifreg")  ob_decompose
#   sp.dfl_decompose(weights=, stat_convention="hmisc")       dfl_decompose
# The weights are w_i = 1/2 + ((i - 1) mod 7) / 6, divided by their mean and
# multiplied by the scale; the test builds them the same way.
#   Rscript tests/reference_parity/_fixtures/_generate_decomp_weighted_R.R
suppressMessages({library(jsonlite); library(ddecompose)})
here <- "tests/reference_parity/_fixtures"
v <- function(p) as.character(packageVersion(p))
d <- read.csv(file.path(here, "decomp_cps.csv"))
d$female <- factor(d$female)
w <- 0.5 + ((seq_len(nrow(d)) - 1) %% 7) / 6
fx <- log_wage ~ education + experience + tenure
out <- list(`_meta` = list(R = R.version.string, ddecompose = v("ddecompose"),
                           rifreg = v("rifreg"), Hmisc = v("Hmisc")))
for (s in c(0.1, 1, 10)) for (ref in c(TRUE, FALSE)) {
  d$ww <- w / mean(w) * s
  tag <- sprintf("%s_%g", if (ref) "ref0" else "ref1", s)
  for (p in c(0.1, 0.5, 0.9)) {
    r <- suppressMessages(suppressWarnings(ob_decompose(fx, data = d, group = female,
      weights = ww, reweighting = TRUE, reference_0 = ref, trimming = FALSE,
      rifreg_statistic = "quantiles", rifreg_probs = p)))
    x <- r[[1]]$decomposition_terms[1, ]
    out[[sprintf("ffl_q%02d_%s", round(100 * p), tag)]] <-
      list(observed = x$Observed_difference, composition = x$Composition_effect,
           structure = x$Structure_effect, specification = x$Specification_error,
           reweighting = x$Reweighting_error)
  }
  r <- suppressMessages(suppressWarnings(dfl_decompose(fx, data = d, group = female,
    weights = ww, reference_0 = ref, statistics = c("variance", "quantiles"),
    probs = c(0.1, 0.5, 0.9), trimming = FALSE)))
  row <- function(df, i) list(observed = df[i, "Observed difference"],
                              composition = df[i, "Composition effect"],
                              structure = df[i, "Structure effect"])
  o <- r$decomposition_other_statistics
  out[[paste0("dfl_variance_", tag)]] <- row(o, which(o$statistic == "Variance"))
  q <- r$decomposition_quantiles
  for (i in seq_len(nrow(q)))
    out[[sprintf("dfl_q%02d_%s", round(100 * q$probs[i]), tag)]] <- row(q, i)
}
write_json(out, file.path(here, "decomp_weighted_R.json"), digits = NA,
           auto_unbox = TRUE, pretty = TRUE)
