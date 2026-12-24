#!/usr/bin/env Rscript
# Second-side references in R for sp.xtevent (eventstudyr), sp.pretrends_test
# (fixest::wald, car::linearHypothesis), sp.dml_did (DoubleML::DoubleMLIRM with
# the ATTE score on the differenced outcome) and sp.did_multiplegt_stat
# (DIDmultiplegtSTAT, github.com/Credible-Answers/did_multiplegt_stat).
#
#   Rscript tests/reference_parity/_fixtures/_generate_side_s1_did2.R
suppressMessages({
  library(jsonlite); library(fixest); library(car); library(eventstudyr)
  library(DoubleML); library(mlr3); library(mlr3learners); library(data.table)
})
here <- "tests/reference_parity/_fixtures"
lib <- file.path(here, "_ado_side_s1", "Rlib")
dir.create(lib, showWarnings = FALSE, recursive = TRUE)
.libPaths(c(lib, .libPaths()))
if (!requireNamespace("DIDmultiplegtSTAT", quietly = TRUE))
  # public tarball at a fixed commit, fetched without credentials
  remotes::install_url(paste0("https://codeload.github.com/Credible-Answers/",
    "did_multiplegt_stat/tar.gz/307ae1237f069533c894a7e5497a2025e60072da"),
    subdir = "R", lib = lib, upgrade = "never")
v <- function(p) as.character(packageVersion(p))
out <- list(`_meta` = list(R = R.version.string, eventstudyr = v("eventstudyr"),
  fixest = v("fixest"), car = v("car"), DoubleML = v("DoubleML"),
  DIDmultiplegtSTAT = v("DIDmultiplegtSTAT")))

# --- eventstudyr: window (-3, 3) and (-2, 2), clustered by unit ------------
d <- read.csv(file.path(here, "xtevent_continuous.csv"))
es <- function(kernel, ...) {
  m <- EventStudy("OLS", as.data.frame(d), "y", "z", "id", "t", controls = "x",
    normalize = -1, cluster = TRUE, kernel = kernel, ...)$output
  if (kernel == "fixest") {
    ct <- coeftable(m); n <- nobs(m)
    list(names = rownames(ct), b = unname(ct[, 1]), se = unname(ct[, 2]), N = n)
  } else {
    list(names = names(m$coefficients), b = unname(m$coefficients),
      se = unname(m$std.error), N = m$nobs)
  }
}
for (k in c("fixest", "estimatr")) {
  out[[paste0("xtevent_w2_", k)]] <- es(k, pre = 0, overidpre = 2, post = 2, overidpost = 1)
  out[[paste0("xtevent_w34_", k)]] <- es(k, pre = 1, overidpre = 2, post = 3, overidpost = 2)
  out[[paste0("xtevent_static_", k)]] <- es(k, pre = 0, overidpre = 0, post = 0, overidpost = 0)
}

# --- leads of a two-way fixed-effects event study --------------------------
g <- read.csv(file.path(here, "event_study_grid.csv"))
lead_test <- function(d, lo, hi, ref, tested, covs = NULL, w = NULL) {
  d$rel <- ifelse(d$g > 0, pmin(pmax(d$time - d$g, lo), hi), NA)
  nm <- c()
  for (k in setdiff(lo:hi, ref)) {
    v <- paste0(ifelse(k < 0, "m", "p"), abs(k), "_")
    d[[v]] <- as.numeric(!is.na(d$rel) & d$rel == k); nm <- c(nm, v)
  }
  f <- as.formula(paste("y ~", paste(c(nm, covs), collapse = "+"), "| unit + time"))
  m <- feols(f, d, cluster = ~unit, weights = w, fixef.tol = 1e-11)
  a <- wald(m, paste0("^(", paste(tested, collapse = "|"), ")$"), print = FALSE)
  # car: chi-squared form on the same covariance matrix
  l <- linearHypothesis(m, paste(tested, "= 0"), vcov. = vcov(m), test = "Chisq")
  list(F = a$stat, p = a$p, df1 = a$df1, df2 = a$df2, chisq = l$Chisq[2],
    chisq_p = l$`Pr(>Chisq)`[2], N = nobs(m))
}
out$leads_stag <- lead_test(g, -4, 4, -1, c("m4_", "m3_", "m2_"))
out$leads_win32 <- lead_test(g, -4, 4, -1, c("m3_", "m2_"))
out$leads_single_x <- lead_test(g[g$g %in% c(0, 7), ], -3, 5, -1, c("m3_", "m2_"), "x")
out$leads_ref2_w <- lead_test(g, -4, 4, -2, c("m4_", "m3_", "m1_"), w = ~w)

# --- DoubleML: ATTE score on the first difference --------------------------
dd <- as.data.table(read.csv(file.path(here, "dml_did_doubleml.csv")))
x <- paste0("x", 1:4)
glmnet_free <- lrn("classif.log_reg", predict_type = "prob", epsilon = 1e-14, maxit = 100)
dm <- DoubleMLData$new(dd, y_col = "dy", d_cols = "d", x_cols = x)
irm <- DoubleMLIRM$new(dm, lrn("regr.lm"), glmnet_free, n_folds = 5, score = "ATTE",
  trimming_threshold = 0.01, draw_sample_splitting = FALSE)
folds <- lapply(0:4, function(k) which(dd$fold == k))
irm$set_sample_splitting(list(list(
  train_ids = lapply(folds, function(i) setdiff(seq_len(nrow(dd)), i)), test_ids = folds)))
irm$fit(store_predictions = TRUE)
out$dml <- list(b = unname(irm$coef), se = unname(irm$se), p = unname(irm$pval),
  ci = as.numeric(irm$confint()))
# DoubleMLIRM takes the treated share fold by fold; sp.dml_did (as Python's
# DoubleMLDID) on the full sample. Same cross-fitted predictions, both shares.
m <- pmin(pmax(irm$predictions$ml_m[, 1, 1], 0.01), 0.99)
u <- dd$dy - irm$predictions$ml_g0[, 1, 1]
fit_share <- function(p, normalize) {
  o <- (1 - dd$d) * m / (1 - m)
  psi_b <- if (normalize) (dd$d / p - o / mean(o)) * u else (dd$d / p - o / p) * u
  psi_a <- -dd$d / p
  th <- -mean(psi_b) / mean(psi_a)
  psi <- (psi_a * th + psi_b) / mean(psi_a)
  c(th, sqrt(mean(psi^2) / length(psi)))
}
out$dml_fold_share <- fit_share(ave(dd$d, dd$fold), FALSE)
out$dml_full_share <- fit_share(mean(dd$d), FALSE)
out$dml_full_share_norm <- fit_share(mean(dd$d), TRUE)

# --- DIDmultiplegtSTAT ------------------------------------------------------
library(DIDmultiplegtSTAT)
s <- read.csv(file.path(here, "dcdh_stat_dr.csv"))
grab <- function(...) {
  r <- NULL
  invisible(capture.output(r <- suppressWarnings(did_multiplegt_stat(
    s, "y", "g", "t", "d", estimator = c("aoss", "waoss"), disaggregate = TRUE,
    placebo = TRUE, ...))))
  z <- r$results
  keep <- grepl("^a|^A|^w|^W", rownames(z$table))
  list(rows = rownames(z$table)[keep], table = unname(z$table[keep, ]),
    placebo_rows = rownames(z$table_placebo), placebo = unname(z$table_placebo))
}
out$stat_base <- grab()
out$stat_order2 <- grab(order = 2)
out$stat_up <- grab(switchers = "up")
out$stat_down <- grab(switchers = "down")
out$stat_noextra <- grab(noextrapolation = TRUE)
out$stat_ra <- grab(estimation_method = "ra")
out$stat_ra2 <- grab(estimation_method = "ra", order = 2)
# a discrete treatment: exact matching on the baseline value
s <- transform(s, d = round(d))
out$stat_exact <- grab(exact_match = TRUE)
# The same estimation sample with and without units that no period uses
# (side_s1_stat.csv, _generate_side_s1_stat_data.py).
z <- read.csv(file.path(here, "side_s1_stat.csv"))
with_units <- function(kinds, ...) { s <<- z[z$kind %in% kinds, ]; grab(...) }
out$fault_up <- lapply(list("core", c("core", "down")), with_units, switchers = "up")
out$fault_far <- lapply(list("core", c("core", "far")), with_units, noextrapolation = TRUE)
out$fault_exact <- lapply(list("disc", c("disc", "moved")), with_units, exact_match = TRUE)
write_json(out, file.path(here, "side_s1_did2_R.json"), digits = I(17),
  auto_unbox = TRUE, pretty = TRUE, na = "null")
