# R designmatch 0.5.5 (Zubizarreta, Kilcioglu, Vielma and Cohn; GPL-2, run
# as a black box, GLPK solver, exact) reference for sp.cardinality_match on
# cardinality_match_data.csv.
#   cd tests/reference_parity/_fixtures && Rscript _generate_cardinality_match_R.R
# cardmatch(mom = list(covs, tols, targets)) selects the largest equal-sized
# sets of treated units and controls whose covariate means are each within
# tols of the targets. With the targets set to the means of ALL treated
# units and tols = tolerance x SD (the SD of the whole sample with divisor
# n, as sp.cardinality_match defines it), the control side of that program
# is the program of sp.cardinality_match; the two optimal sizes coincide
# whenever the optimum is below the number of treated units and that many
# treated units can be found within the tolerance of their own mean, which
# the script checks (cardmatch returns as many treated as controls).
suppressMessages(library(designmatch))
d <- read.csv("cardinality_match_data.csv")
sdn <- function(x) sqrt(mean((x - mean(x))^2))
cells <- lapply(sort(unique(d$cell)), function(k) {
  s <- d[d$cell == k, ]
  X <- as.matrix(s[, c("x1", "x2")])
  tols <- s$tol[1] * apply(X, 2, sdn)
  targets <- colMeans(X[s$t == 1, , drop = FALSE])
  invisible(capture.output(out <- cardmatch(
    s$t, mom = list(covs = X, tols = tols, targets = targets),
    solver = list(name = "glpk", t_max = 300, approximate = 0,
                  round_cplex = 0, trace = 0))))
  stopifnot(length(out$t_id) == length(out$c_id), length(out$c_id) < sum(s$t == 1))
  gap <- abs(colMeans(X[out$c_id, , drop = FALSE]) - targets)
  stopifnot(all(gap <= tols * (1 + 1e-9)))
  list(cell = k, tol = s$tol[1], n_treated = sum(s$t == 1), n_control = sum(s$t == 0),
       n_matched = length(out$c_id), obj = out$obj_total,
       control_rows = out$c_id,  # 1-based rows within the cell
       tols = unname(tols), targets = unname(targets),
       max_gap_over_tol = max(gap / tols))
})
res <- list(meta = list(R = R.version.string,
                        designmatch = as.character(packageVersion("designmatch")),
                        Rglpk = as.character(packageVersion("Rglpk")), solver = "glpk"),
            cells = cells)
writeLines(jsonlite::toJSON(res, digits = I(17), auto_unbox = TRUE, pretty = FALSE),
           "cardinality_match_R.json")
