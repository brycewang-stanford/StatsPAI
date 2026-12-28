# didFF 0.1.0 (didFF and distDD) on did 2.5.1 / DRDID 1.3.0: every 2x2
# estimator with and without covariates, on a panel, on repeated cross-sections
# and on an unbalanced panel, and the sample rules (missing values, units
# treated from the start, zero weights, nobody never treated).
#   python  tests/reference_parity/_fixtures/_generate_didff_dr_data.py
#   Rscript tests/reference_parity/_fixtures/_generate_didff_dr_R.R
#
# didFF prints the densities and the p-value only. The function below is the
# authors' own, unchanged but for its last line, which also returns the
# standard errors, the statistic, the number of units they divide by, and the
# standard error that did::aggte gave for the same bin.
suppressPackageStartupMessages({library(did); library(jsonlite)})
stopifnot(as.character(packageVersion("didFF")) == "0.1.0",
          as.character(packageVersion("did")) == "2.5.1",
          as.character(packageVersion("DRDID")) == "1.3.0")
fx <- "tests/reference_parity/_fixtures/"
d <- read.csv(paste0(fx, "didff_dr_panel.csv"))
f <- didFF::didFF
b <- body(f)
b[[length(b)]] <- quote({
  z <- rep(NA_real_, length(keep_IF))
  z[keep_IF] <- sqrt(diag(Sigmahat))
  list(level = as.character(bin2), estimate = point_estimates, se = z,
       did_se = sapply(results, function(r) r$aggt_param$overall.se),
       statistic = max(-implied_density / sqrt(diag(Sigmahat))),
       n_units = n_ids_eff)
})
body(f) <- b

xf <- list(none = NULL, x = ~x1 + x2)
two <- function(panel) list(
  dr = "dr", ipw = "ipw", reg = "reg",
  drimp = if (panel) DRDID::drdid_imp_panel else DRDID::drdid_imp_rc,
  ipw_abadie = if (panel) DRDID::ipw_did_panel else DRDID::ipw_did_rc)
unb <- d[d$keep == 1, ]
rows <- list(panel = FALSE, idname = "row")
none <- list(data = unb, allow_unbalanced_panel = TRUE)
cases <- list()
add <- function(key, ...) cases[[key]] <<- do.call(c, list(...))
for (e in names(two(TRUE))) for (v in names(xf)) {
  p <- list(est_method = two(TRUE)[[e]], xformla = xf[[v]])
  q <- list(est_method = two(FALSE)[[e]], xformla = xf[[v]])
  add(paste("panel", e, v, sep = "|"), p)
  add(paste("rows", e, v, sep = "|"), q, rows)
  add(paste("full", e, v, sep = "|"), p, list(data = unb))
  add(paste("none", e, v, sep = "|"), q, none)
}
for (e in c("dr", "drimp")) {
  p <- list(est_method = two(TRUE)[[e]], xformla = ~x1 + x2)
  q <- list(est_method = two(FALSE)[[e]], xformla = ~x1 + x2)
  k <- function(s) paste(s, e, "x", sep = "|")
  notyet <- list(control_group = "notyettreated")
  add(k("panel_w"), p, notyet, list(weightsname = "w"))
  add(k("rows_w"), q, rows, notyet, list(weightsname = "w_row"))
  add(k("none_w"), q, none, list(weightsname = "w"))
  for (a in c("simple", "dynamic", "calendar"))
    add(k(paste0("rows_", a)), q, rows, list(aggte_type = a))
  add(k("rows_anticipation"), q, rows, list(anticipation = 1))
  gone <- d
  gone$y <- gone$y_na
  pm <- list(est_method = two(TRUE)[[e]], xformla = ~x1_na + x2, data = gone)
  qm <- list(est_method = two(FALSE)[[e]], xformla = ~x1_na + x2, data = gone)
  add(k("missing_full"), pm)
  add(k("missing_none"), qm, list(allow_unbalanced_panel = TRUE))
  add(k("missing_rows"), qm, rows)
  add(k("early"), p, list(yname = "y_early", gname = "g_early"))
  add(k("nobody_never"), p, notyet, list(data = d[d$g > 0, ]))
  add(k("nobody_never_rows"), q, rows, notyet, list(data = d[d$g > 0, ]))
  add(k("nobody_never_full"), p, notyet, list(data = unb[unb$g > 0, ]))
  add(k("nobody_never_none"), q, none, notyet, list(data = unb[unb$g > 0, ]))
  add(k("nobody_never_full_anticipation"), p, notyet,
      list(data = unb[unb$g > 0, ], anticipation = 1))
  # part of the units do not enter the estimate: didFF divides by the others
  add(k("late"), p, list(aggte_type = "dynamic", min_e = 2))
  add(k("rows_late"), q, rows, list(aggte_type = "dynamic", min_e = 2))
  add(k("zero"), p, list(weightsname = "w_zero"))
  add(k("rows_zero"), q, rows, list(weightsname = "w_zero"))
}
run <- function(case, distDD) {
  a <- list(data = d, yname = "y", tname = "year", idname = "id", gname = "g",
            nbins = 6, control_group = "nevertreated", numSims = 100,
            distDD = distDD)
  a[names(case)] <- case
  suppressMessages(suppressWarnings(do.call(f, a)))
}
out <- parallel::mclapply(cases, function(k)
  list(didff = run(k, FALSE), distdd = run(k, TRUE)), mc.cores = 2)
write(toJSON(out, digits = NA, auto_unbox = TRUE),
      paste0(fx, "didff_dr_R.json"))
