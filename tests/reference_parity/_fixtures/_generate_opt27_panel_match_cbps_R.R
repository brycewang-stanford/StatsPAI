#!/usr/bin/env Rscript
# ---------------------------------------------------------------------------
# PanelMatch with CBPS refinement, CBPS run to convergence, for
# tests/reference_parity/test_opt27_panel_match_cbps_R_parity.py.
#
# PanelMatch and CBPS are black boxes: their source was not read. CBPS has no
# tolerance argument, so the `optim` it imports from stats is replaced, as in
# _generate_cbps_tight_R.R, by one that calls the stock function with tight
# tolerances. The objective is CBPS's own. The stock run is recorded too.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_panel_match_cbps_R.R
# Writes _fixtures/opt27_panel_match_cbps_R.json (digits = 17).
# ---------------------------------------------------------------------------
suppressPackageStartupMessages({ library(PanelMatch); library(CBPS); library(jsonlite) })
FIX <- "tests/reference_parity/_fixtures"
full <- read.csv(file.path(FIX, "panel_match_data.csv"))
pd <- suppressWarnings(PanelData(full, unit.id = "id", time.id = "t",
                                 treatment = "d", outcome = "y"))
run <- function(method) {
  invisible(capture.output(pm <- suppressWarnings(PanelMatch(
    pd, lag = 3, refinement.method = method, qoi = "att", lead = 0:1,
    size.match = 5, covs.formula = ~ I(lag(y, 1:2)) + x1))))
  pe <- PanelEstimate(pm, pd, se.method = "conditional")
  s <- pm$att
  list(estimate = as.numeric(pe$estimate), se = as.numeric(pe$standard.error),
       sets = lapply(seq_along(s), function(i) list(
         key = names(s)[i], controls = as.numeric(s[[i]]),
         weights = as.numeric(attr(s[[i]], "weights")))))
}
both <- function() list(match = run("CBPS.match"), weight = run("CBPS.weight"))
out <- list(versions = list(R = R.version.string,
                            PanelMatch = as.character(packageVersion("PanelMatch")),
                            CBPS = as.character(packageVersion("CBPS"))),
            stock = both())
imp <- parent.env(asNamespace("CBPS"))
stopifnot(exists("optim", envir = imp, inherits = FALSE))
unlockBinding("optim", imp)
assign("optim", function(par, fn, gr = NULL, ..., method = "BFGS",
                         control = list(), hessian = FALSE) {
  tight <- list(maxit = 20000, reltol = 1e-16)
  best <- stats::optim(par, fn, NULL, ..., method = "BFGS", control = tight,
                       hessian = hessian)
  for (i in 1:40) {
    nm <- stats::optim(best$par, fn, NULL, ..., method = "Nelder-Mead", control = tight)
    nw <- stats::optim(nm$par, fn, NULL, ..., method = "BFGS", control = tight,
                       hessian = hessian)
    if (!(nw$value < best$value)) break
    best <- nw
  }
  best
}, envir = imp)
out$tight <- both()
writeLines(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = FALSE),
           file.path(FIX, "opt27_panel_match_cbps_R.json"))
cat("wrote\n")
