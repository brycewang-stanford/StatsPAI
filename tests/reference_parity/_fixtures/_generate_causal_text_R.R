# Reference values for tests/reference_parity/test_causal_text_parity.py
#
# * sp.text_treatment_effect: least squares of the outcome on the treatment,
#   the covariate and the embedding columns (stats::lm), HC1 standard error
#   (sandwich::vcovHC), normal p-value and interval. A second fit adds four
#   redundant embedding columns (two all-zero, two that repeat z1 and z2):
#   lm drops them, and HC1 counts the rank.
# * sp.llm_annotator_correct: regression calibration with an internal
#   validation sample. mecor (CRAN; Nab, van Smeden, Keogh, Groenwold)
#   method = "standard" is the reference for the corrected coefficient of the
#   binary label and of the continuous score, with and without a covariate.
#   mecor's standard errors use the classical variance of the two
#   regressions; StatsPAI's use HC1 for both. The HC1 versions are computed
#   here with sandwich on the same regressions, and mecor's zero-variance
#   and delta standard errors are stored next to them: the test rescales
#   StatsPAI's first-order standard error by classical / HC1 to reproduce
#   mecor's zero-variance one.
#   mecor has no categorical exposure. The three-class rows are regression
#   calibration by hand: lm of the true-class dummies on the observed
#   dummies (and the covariate) in the validation rows, imputed for every
#   row, then the outcome regression on the imputed dummies with HC1.
#
# Run from the repository root (mecor in a private library):
#   R_LIBS=~/.statspai-rlib-pc-mlcausal1 \
#     Rscript tests/reference_parity/_fixtures/_generate_causal_text_R.R

fx <- "tests/reference_parity/_fixtures"
suppressPackageStartupMessages({
  library(mecor)
  library(sandwich)
  library(jsonlite)
})
num <- function(v) format(as.numeric(v), digits = 17)
hc <- function(fit, type = "HC1") vcovHC(fit, type = type)
out <- list()

# ---- text_treatment_effect ----------------------------------------------
tt <- read.csv(file.path(fx, "causal_text_tte.csv"))
ols_row <- function(fit, alpha) {
  b <- coef(fit)[["t"]]; se <- sqrt(hc(fit)["t", "t"]); z <- qnorm(1 - alpha / 2)
  list(estimate = num(b), se = num(se), pvalue = num(2 * pnorm(-abs(b / se))),
       ci = num(c(b - z * se, b + z * se)), rank = fit$rank, n = nobs(fit))
}
out$tte <- list(
  with_x = ols_row(lm(y ~ t + x + z1 + z2 + z3 + z4 + z5 + z6, tt), 0.05),
  no_x_a10 = ols_row(lm(y ~ t + z1 + z2 + z3 + z4 + z5 + z6, tt), 0.10)
)
tt$z7 <- 0; tt$z8 <- 0; tt$z9 <- tt$z1; tt$z10 <- tt$z2
red <- lm(y ~ t + x + z1 + z2 + z3 + z4 + z5 + z6 + z7 + z8 + z9 + z10, tt)
stopifnot(red$rank == 9)
out$tte$redundant <- ols_row(red, 0.05)

# ---- llm_annotator_correct ------------------------------------------------
an <- read.csv(file.path(fx, "causal_text_annot.csv"))
rc_row <- function(y, sub, ref, cov, cal_type) {
  rhs <- if (cov) " + x1" else ""
  d <- data.frame(y = an[[y]], sub = an[[sub]], ref = an[[ref]], x1 = an$x1)
  v <- d[!is.na(d$ref), ]
  me <- mecor(as.formula(paste0("y ~ MeasError(substitute = sub, reference = ref)", rhs)),
              data = d, method = "standard")
  naive <- lm(as.formula(paste0("y ~ sub", rhs)), d)
  cal <- lm(as.formula(paste0("ref ~ sub", rhs)), v)
  lam <- coef(cal)[["sub"]]
  beta <- coef(naive)[["sub"]] / lam
  # outcome regression on the calibrated value, every row imputed
  d$hat <- predict(cal, newdata = d)
  rc <- lm(as.formula(paste0("y ~ hat", rhs)), d)
  fo <- sqrt(hc(rc)["hat", "hat"])
  var_lam <- hc(cal, cal_type)["sub", "sub"]
  list(
    mecor_estimate = num(me$corfit$coef[["ref"]]),
    mecor_se_zerovar = num(sqrt(me$corfit$zerovar_vcov["ref", "ref"])),
    mecor_se_delta = num(sqrt(me$corfit$vcov["ref", "ref"])),
    naive_estimate = num(coef(naive)[["sub"]]),
    naive_se_hc1 = num(sqrt(hc(naive)["sub", "sub"])),
    naive_se_classical = num(sqrt(vcov(naive)["sub", "sub"])),
    calibration_slope = num(lam),
    calibration_slope_se = num(sqrt(var_lam)),
    calibration_slope_vcov = cal_type,
    rc_estimate = num(coef(rc)[["hat"]]),
    first_order_se = num(fo),
    delta_se = num(sqrt(fo^2 + beta^2 * var_lam / lam^2)),
    n = nrow(d), n_validation = nrow(v)
  )
}
out$annot <- list(
  # two-group difference of proportions: binomial variance = HC0
  binary = rc_row("y_b", "tl_b", "th_b", FALSE, "HC0"),
  binary_cov = rc_row("y_b", "tl_b", "th_b", TRUE, "HC1"),
  continuous = rc_row("y_c", "sl", "sh", FALSE, "HC1"),
  continuous_cov = rc_row("y_c", "sl", "sh", TRUE, "HC1")
)
multi_row <- function(cov) {
  rhs <- if (cov) " + x1" else ""
  d <- data.frame(y = an$y_m, x1 = an$x1,
                  o1 = as.numeric(an$ml == 1), o2 = as.numeric(an$ml == 2),
                  h1 = as.numeric(an$mh == 1), h2 = as.numeric(an$mh == 2))
  v <- d[!is.na(d$h1), ]
  naive <- lm(as.formula(paste0("y ~ o1 + o2", rhs)), d)
  d$hat1 <- predict(lm(as.formula(paste0("h1 ~ o1 + o2", rhs)), v), newdata = d)
  d$hat2 <- predict(lm(as.formula(paste0("h2 ~ o1 + o2", rhs)), v), newdata = d)
  rc <- lm(as.formula(paste0("y ~ hat1 + hat2", rhs)), d)
  list(naive_estimate = num(coef(naive)[c("o1", "o2")]),
       naive_se_hc1 = num(sqrt(diag(hc(naive))[c("o1", "o2")])),
       corrected_estimate = num(coef(rc)[c("hat1", "hat2")]),
       corrected_se_hc1 = num(sqrt(diag(hc(rc))[c("hat1", "hat2")])))
}
out$annot$multiclass <- multi_row(FALSE)
out$annot$multiclass_cov <- multi_row(TRUE)

out$versions <- list(R = R.version.string,
                     mecor = as.character(packageVersion("mecor")),
                     sandwich = as.character(packageVersion("sandwich")))
writeLines(toJSON(out, auto_unbox = TRUE, pretty = TRUE, digits = NA),
           file.path(fx, "causal_text_R.json"))
cat("wrote causal_text_R.json\n")
