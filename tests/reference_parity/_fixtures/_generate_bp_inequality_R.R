# IV and monotonicity inequalities of binary IV designs: bpbounds::bpbounds on
# the cells below, for tests/reference_parity/test_nonpar1_bounds_parity.py.
#   cd tests/reference_parity/_fixtures
#   R_LIBS=~/.statspai-rlib-pc-nonpar1 Rscript _generate_bp_inequality_R.R
# Writes bp_inequality_cells.csv and bp_inequality_R.json. bpbounds is GPL
# and is run as a black box.
suppressMessages({library(bpbounds); library(jsonlite)})
options(digits = 17, warn = 1)

# counts in the order (z, d, y) = 000 001 010 011 100 101 110 111
designs <- list(
  both_hold          = c(60, 20, 5, 15, 20, 10, 20, 50),
  # D rises with Z, but P(Y = 1, D = 1 | Z) falls: a defier for sure
  monotone_fails_d1  = c(40, 20, 10, 30, 10, 20, 45, 25),
  # the same, read off the untreated
  monotone_fails_d0  = c(20, 40, 25, 15, 30, 10, 30, 30),
  # sum over y of max over z of P(y, D = 1 | z) is 0.8 + 0.7
  iv_fails_d1        = c(5, 5, 80, 10, 10, 10, 10, 70),
  iv_fails_d0        = c(70, 10, 10, 10, 5, 80, 5, 10),
  # the sum is exactly one: the inequality holds with equality
  iv_boundary        = c(10, 10, 50, 30, 20, 20, 10, 50))
idx <- expand.grid(y = 0:1, d = 0:1, z = 0:1)
cells <- do.call(rbind, lapply(names(designs), function(k)
  data.frame(case = k, idx[, c("z", "d", "y")], n = designs[[k]])))
write.csv(cells, "bp_inequality_cells.csv", row.names = FALSE, quote = FALSE)

one <- function(s) {
  tab <- xtabs(n ~ d + y + z, data = s)
  names(dimnames(tab)) <- c("x", "y", "z")
  r <- bpbounds(tab)
  na <- function(v) if (is.null(v)) NA else v
  list(inequality = r$inequality, lower = na(r$bplb), upper = na(r$bpub),
       monoinequality = na(r$monoinequality),
       mono_lower = na(r$monobplb), mono_upper = na(r$monobpub))
}
out <- list()
for (k in names(designs)) out[[k]] <- one(cells[cells$case == k, ])
out$versions <- list(R = R.version.string,
                     bpbounds = as.character(packageVersion("bpbounds")))
write(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE, na = "null"),
      "bp_inequality_R.json")
