# Two-way clustered IV in R fixest (default ssc and vcov_fix), for
# tests/reference_parity/test_iv_twoway_conventions_parity.py. Same data as
# _generate_iv_twoway_Stata.do. Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_iv_twoway_R.R
suppressPackageStartupMessages({library(fixest); library(jsonlite)})
setFixest_nthreads(1)
FIX <- "tests/reference_parity/_fixtures/"
d <- read.csv(paste0(FIX, "vce_menu_data.csv"))
np <- read.csv(paste0(FIX, "vce_menu_nonpsd_twoway.csv"))
rows <- function(m) {
  ct <- summary(m)$coeftable; ci <- confint(m)
  nm <- sub("^fit_", "", rownames(ct))
  list(term = nm, b = unname(ct[, 1]), se = unname(ct[, 2]), p = unname(ct[, 4]),
       lo = ci[, 1], hi = ci[, 2], df_t = degrees_freedom(m, type = "t"))
}
res <- list(
  plain = rows(feols(y ~ x1 + x2 + x3 | d ~ z1 + z2, d, cluster = ~g + yr)),
  absorb_yr = rows(feols(y ~ x1 + x2 + x3 | yr | d ~ z1 + z2, d, cluster = ~g + yr)),
  absorb_h = rows(feols(y ~ x1 + x2 + x3 | h | d ~ z1 + z2, d, cluster = ~g + yr)),
  nonpsd = rows(feols(y ~ x | d ~ z, np, cluster = ~a + b)),
  nonpsd_raw = rows(feols(y ~ x | d ~ z, np, vcov = vcov_cluster(~a + b, vcov_fix = FALSE))),
  versions = list(R = as.character(getRversion()), fixest = as.character(packageVersion("fixest"))))
write_json(res, paste0(FIX, "iv_twoway_R.json"), digits = NA, auto_unbox = TRUE, na = "null")
