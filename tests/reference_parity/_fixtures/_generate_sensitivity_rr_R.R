# Reference values for sp.sensitivity_rr (the Rambachan-Roth sets it now
# returns by default) vs R HonestDiD 0.2.8 (Rambachan & Roth 2023; Andrews,
# Roth & Pakes 2023).
#
#   cd tests/reference_parity/_fixtures
#   python _generate_sensitivity_rr_inputs.py   # step 1: the inputs
#   Rscript _generate_sensitivity_rr_R.R        # step 2: this file
#
# For every case of sensitivity_rr_inputs.json:
#   relative magnitudes  createSensitivityResults_relativeMagnitudes,
#                        Mbarvec = (0, 0.25, 0.5, 1, 1.5, 2),
#                        method = "Conditional" (no simulation) and "C-LF"
#                        (HonestDiD's default; simulated critical value)
#   smoothness           createSensitivityResults, Mvec = sd * (0, 0.05,
#                        0.1, 0.25, 0.5) with sd = sqrt(l' Sigma_post l),
#                        method = "Conditional" (no simulation) and "FLCI"
#                        (HonestDiD's default; its folded-normal quantile is
#                        simulated with 1e6 draws, run as shipped)
# HonestDiD reports the smallest and largest accepted point of its grid
# (1,000 points), so the conditional sets of a correct port are identical.
suppressPackageStartupMessages({ library(HonestDiD); library(jsonlite) })

inp <- fromJSON("sensitivity_rr_inputs.json", simplifyVector = TRUE)
MBAR <- c(0, 0.25, 0.5, 1, 1.5, 2)
MSD <- c(0, 0.05, 0.1, 0.25, 0.5)

out <- list()
for (nm in setdiff(names(inp), "_provenance")) {
  cs <- inp[[nm]]
  b <- as.numeric(cs$betahat)
  S <- matrix(as.numeric(unlist(cs$sigma)), nrow = length(b), byrow = TRUE)
  l <- as.numeric(cs$l_vec)
  post <- (cs$npre + 1):length(b)
  sd_t <- sqrt(drop(t(l) %*% S[post, post, drop = FALSE] %*% l))
  for (meth in c("Conditional", "C-LF")) {
    r <- suppressWarnings(createSensitivityResults_relativeMagnitudes(
      betahat = b, sigma = S, numPrePeriods = cs$npre,
      numPostPeriods = cs$npost, Mbarvec = MBAR, method = meth, l_vec = l,
      alpha = 0.05))
    out[[paste(nm, "relative_magnitude", meth, sep = "|")]] <- list(
      case = nm, restriction = "relative_magnitude", method = meth,
      M = MBAR, lb = r$lb, ub = r$ub)
  }
  for (meth in c("Conditional", "FLCI")) {
    Mv <- sd_t * MSD
    # One call per M: HonestDiD's conditional DeltaSD test stops the whole
    # call when its LP is singular at one grid point; such an M is recorded
    # as null with the error message (the test skips it and says so).
    lb <- ub <- rep(NA_real_, length(Mv)); err <- rep("", length(Mv))
    for (j in seq_along(Mv)) {
      r <- tryCatch(suppressWarnings(createSensitivityResults(
        betahat = b, sigma = S, numPrePeriods = cs$npre,
        numPostPeriods = cs$npost, Mvec = Mv[j], method = meth, l_vec = l,
        alpha = 0.05, parallel = FALSE)), error = function(e) conditionMessage(e))
      # ASCII only: the JSS archive checks every fixture byte (cli's messages
      # start with a U+2139 information sign)
      if (is.character(r)) err[j] <- iconv(r, "UTF-8", "ASCII", sub = "")
      else { lb[j] <- r$lb; ub[j] <- r$ub }
    }
    out[[paste(nm, "smoothness", meth, sep = "|")]] <- list(
      case = nm, restriction = "smoothness", method = meth,
      M = Mv, lb = lb, ub = ub, error = err)
  }
}
out$`_provenance` <- list(HonestDiD = as.character(packageVersion("HonestDiD")),
                          R = R.version.string,
                          inputs = "sensitivity_rr_inputs.json")
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           "sensitivity_rr_R.json")
