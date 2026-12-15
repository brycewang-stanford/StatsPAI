# Reference numbers for sp.informed_sensitivity.
#
# informedSen 1.0.7 (CRAN archive) states the constrained problem and hands it
# to the commercial solver Gurobi. Here a local package named "gurobi" with one
# function takes the model object in Gurobi's documented format and solves it
# with CVXR / Clarabel, so informedSen itself runs unchanged, without Gurobi.
#
# Usage: Rscript _generate_informed_sensitivity.R <lib with informedSen + shim>
# The shim package exports gurobi <- function(model, params = NULL)
# getOption("shim.solver")(model, params).
args <- commandArgs(TRUE)
.libPaths(c(args[1], .libPaths()))
suppressMessages({library(informedSen); library(CVXR); library(jsonlite)})
half <- function(Q) {
  e <- eigen((Q + t(Q)) / 2, symmetric = TRUE)
  stopifnot(min(e$values) > -1e-8 * max(e$values))
  k <- e$values > 1e-12 * max(e$values)
  t(e$vectors[, k, drop = FALSE]) * sqrt(e$values[k])
}
options(shim.solver = function(m, params) {
  x <- Variable(length(m$lb)); eq <- m$sense == "="
  con <- list(x >= m$lb, x <= m$ub, m$A[eq, , drop = FALSE] %*% x == m$rhs[eq],
              m$A[!eq, , drop = FALSE] %*% x <= m$rhs[!eq])
  for (q in m$quadcon)
    con <- c(con, list(sum_squares(half(as.matrix(q$Qc)) %*% x) +
                         t(as.numeric(q$q)) %*% x <= q$rhs))
  p <- Problem(Minimize(sum_squares(half(m$Q) %*% x) + t(m$obj) %*% x +
                          m$objcon), con)
  v <- suppressWarnings(psolve(p, solver = "CLARABEL", tol_gap_abs = 1e-10,
                               tol_gap_rel = 1e-10, tol_feas = 1e-10))
  if (!grepl("optimal", status(p))) return(list(status = "INFEASIBLE"))
  list(status = "OPTIMAL", objval = v, x = as.numeric(value(x)))
})
set.seed(20261214)
n <- 60; J <- 3
d <- data.frame(set = rep(1:n, each = J), z = rep(c(1, 0, 0), n))
u <- rnorm(n * J)
d$y <- round(0.9 * d$z + u + 0.4 * rnorm(n * J), 4)
d$bias1 <- round(0.6 * d$z + u + 0.4 * rnorm(n * J), 4)
d$bias2 <- round(u + rt(n * J, 4), 4)
write.csv(d, "informed_sensitivity_data.csv", row.names = FALSE)
run <- function(cols, gamma, alpha, inner = 0, trim = 3) {
  sc <- sapply(cols, function(v) senmscores(d[[v]], d$z, d$set, inner, trim))
  invisible(capture.output(r <- informedsen(gamma, sc, d$z, d$set, alpha)))
  list(cols = cols, gamma = gamma, alpha = alpha, inner = inner, trim = trim,
       feasible = grepl("is feasible", r$optimization.problem),
       rejects = grepl("rejects the hyp", r$conclusion),
       deviates = as.numeric(r$deviates), text = r$conclusion)
}
two <- c("y", "bias1"); all3 <- c("y", "bias1", "bias2")
out <- list(
  run(two, 1.05, c(.05, .05)), run(two, 2.2, c(.05, .05)),
  run(two, 2.5, c(.05, .05)), run(two, 3, c(.05, .05)), run(two, 3, c(.04, .01)),
  run(two, 6, c(.05, .05)), run(two, 3, c(.05, .05), .5, 2),
  run(all3, 3, c(.04, .005, .005)), run(all3, 1.2, c(.03, .01, .01)),
  # on both sides of gamma_bias and of gamma_critical
  run(two, 2.3942, c(.05, .05)), run(two, 2.3962, c(.05, .05)),
  run(two, 3.5414, c(.05, .05)), run(two, 3.5434, c(.05, .05)))
write_json(list(cases = out, versions = list(
  R = R.version.string, informedSen = as.character(packageVersion("informedSen")),
  CVXR = as.character(packageVersion("CVXR")),
  sensitivitymult = as.character(packageVersion("sensitivitymult")))),
  "informed_sensitivity_R.json", digits = NA, auto_unbox = TRUE, pretty = TRUE)
