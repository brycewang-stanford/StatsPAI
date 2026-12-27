# (1) Joint pre-trend test on coefficients and their covariance, and the slope
#     of a linear trend it detects with a given probability: base R, the
#     noncentral chi-squared distribution.
# (2) Normalized differences for one cohort of a staggered panel, other base
#     and comparison periods, not-yet-treated comparisons: cobalt::col_w_smd
#     and, with weights, stats::cov.wt (weighted variances, as the paper has).
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_did_pretests_R.R
suppressPackageStartupMessages({library(cobalt); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures/"
bc <- fromJSON(paste0(fx, "honest_did_options_R.json"))$inputs$bc
pre <- which(bc$times < 0)
b <- bc$betahat[pre]
V <- bc$sigma[pre, pre]
K <- length(pre)
wald <- drop(t(b) %*% solve(V, b))
lead <- bc$times[pre] + 1
slope <- function(power, alpha) {
  size <- drop(t(lead) %*% solve(V, lead))
  gap <- function(s)
    pchisq(qchisq(1 - alpha, K), K, ncp = s^2 * size, lower.tail = FALSE) - power
  uniroot(gap, c(0, 100 / sqrt(size)), tol = 1e-15, maxiter = 1e4)$root
}
out <- list(
  wald = c(wald, pchisq(wald, K, lower.tail = FALSE)),
  slope = list(half = slope(0.5, 0.05), eighty = slope(0.8, 0.1)))

dat <- read.csv(paste0(fx, "opt27_did_panel.csv"))
unit <- dat[!duplicated(dat$id), c("id", "g", "w")]
at <- function(v, p) dat[[v]][match(paste(unit$id, p), paste(dat$id, dat$year))]
rows <- list()
for (group in c("nevertreated", "notyettreated")) {
  base <- 2002; comparison <- 2006
  control <- unit$g == 0 | (group == "notyettreated" & unit$g > comparison)
  use <- unit$g == 2005 | control
  for (v in c("x1", "wt", "xc")) for (panel in c("levels", "changes")) {
    x <- at(v, base)
    if (panel == "changes") x <- at(v, comparison) - x
    ok <- use & !is.na(x)
    tr <- unit$g[ok] == 2005
    smd <- col_w_smd(matrix(x[ok]), treat = as.integer(tr), std = TRUE,
                     s.d.denom = "pooled")
    part <- function(k) cov.wt(matrix(x[ok][tr == k]),
                               unit$w[ok][tr == k] / sum(unit$w[ok][tr == k]))
    a <- part(TRUE); z <- part(FALSE)
    rows[[length(rows) + 1]] <- data.frame(
      group, variable = v, panel, n_treated = sum(tr), n_comparison = sum(!tr),
      norm_diff = unname(smd),
      w_mean_treated = a$center, w_mean_comparison = z$center,
      w_norm_diff = (a$center - z$center) / sqrt((a$cov[1] + z$cov[1]) / 2))
  }
}
out$balance <- do.call(rbind, rows)
write(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
      paste0(fx, "opt27_did_pretests_R.json"))
