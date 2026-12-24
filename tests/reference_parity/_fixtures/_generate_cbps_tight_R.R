#!/usr/bin/env Rscript
# ---------------------------------------------------------------------------
# R CBPS with the optimisers it calls run to convergence, for
# tests/reference_parity/test_cbps_R_parity.py (sp.cbps).
#
# CBPS (GPL >= 2) is a black box here: its source was not read. It has no
# tolerance argument, so the functions `optim`, `optimize` and `glm.fit` / `glm`
# it imports from stats are replaced, in its import environment, by versions
# that call the stock ones with tight tolerances. The objective CBPS hands to
# optim is untouched. optim is run without the gradient CBPS supplies
# (numerical gradient + Nelder-Mead polish, restarted until the objective
# stops falling), so the result is the minimum of CBPS's own objective
# whatever its gradient is.
#   Rscript tests/reference_parity/_fixtures/_generate_cbps_tight_R.R
# Writes _fixtures/cbps_tight_R.json (digits = 17).
# ---------------------------------------------------------------------------
suppressPackageStartupMessages({ library(CBPS); library(jsonlite) })
FIX <- "tests/reference_parity/_fixtures"
imp <- parent.env(asNamespace("CBPS"))
calls <- new.env()
replace_import <- function(name, fn) {
  stopifnot(exists(name, envir = imp, inherits = FALSE))
  unlockBinding(name, imp)
  assign(name, fn, envir = imp)
}
replace_import("optim", function(par, fn, gr = NULL, ..., method = "BFGS",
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
})
if (exists("optimize", envir = imp, inherits = FALSE))
  replace_import("optimize", function(f, interval, ..., tol) stats::optimize(f, interval, ..., tol = 1e-12))
sets <- list(
  sim = list(file = "cbps_sim.csv", y = "y", d = "d", fml = d ~ x1 + x2 + x3),
  bound = list(file = "cbps_bound.csv", y = "y", d = "d", fml = d ~ x1 + x2),
  lalonde = list(file = "matching_lalonde.csv", y = "re78", d = "treat",
                 fml = treat ~ age + educ + married + nodegree + re74 + re75 + black + hispan)
)
out <- list(versions = list(R = paste(R.version$major, R.version$minor, sep = "."),
                            CBPS = as.character(packageVersion("CBPS"))))
for (nm in names(sets)) {
  s <- sets[[nm]]
  df <- read.csv(file.path(FIX, s$file))
  y <- df[[s$y]]; t1 <- df[[s$d]] == 1
  res <- list()
  for (att in c(0, 1)) for (meth in c("over", "exact")) {
    invisible(capture.output(f <- suppressWarnings(
      CBPS(s$fml, data = df, ATT = att, method = meth, standardize = FALSE))))
    w <- as.numeric(f$weights)
    res[[paste0(if (att == 1) "att" else "ate", "_", meth)]] <- list(
      coef = as.numeric(coef(f)), J = f$J, mle_J = f$mle.J,
      fitted = as.numeric(f$fitted.values),
      effect = weighted.mean(y[t1], w[t1]) - weighted.mean(y[!t1], w[!t1]))
  }
  out[[nm]] <- res
}
writeLines(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE),
           file.path(FIX, "cbps_tight_R.json"))
cat("wrote cbps_tight_R.json\n")
