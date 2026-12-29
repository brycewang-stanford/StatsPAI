# sp.hal_tmle(se_method = "bootstrap"): 20 resamples, everything refitted.
#
#   R_LIBS=<library with hal9001> Rscript _generate_hal_bootstrap.R
#
# On the rows of hal_bootstrap_rows.csv, hal9001::fit_hal fits the outcome (at
# lambda = 0.002, on the outcome scaled to [0, 1] in the resample) and the
# propensity (at lambda = 1 / (C n), C = 1), with a knot at every value of the
# resample; tmle::tmle takes the two fits. No package has the loop.
suppressMessages({library(tmle); library(hal9001); library(jsonlite)})
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
d <- read.csv(file.path(here, "hal_tmle_data.csv")); d$b <- as.numeric(d$y > median(d$y))
rows <- as.matrix(read.csv(file.path(here, "hal_bootstrap_rows.csv"), header = FALSE)) + 1
ctl <- list(cv_select = FALSE, thresh = 1e-15, maxit = 1e7, prediction_bounds = c(-Inf, Inf))
hal <- function(X, y, family, lambda) fit_hal(X, y, family = family, lambda = lambda,
  basis_list = enumerate_basis(X, max_degree = 1, smoothness_orders = rep(0, ncol(X)), num_knots = NULL),
  max_degree = 1, smoothness_orders = 0, reduce_basis = 1e-9, fit_control = ctl)
NAMES <- c("EY1", "EY0", "ATE", "RR", "OR")
one <- function(y, s) {
  W <- as.matrix(s[, c("x1", "x2", "x3")]); A <- s$d; Y <- s[[y]]
  low <- min(Y); span <- max(Y) - low + 1e-10
  q <- hal(cbind(d = A, W), (Y - low) / span, "gaussian", .002)
  at <- function(a) as.vector(predict(q, new_data = cbind(d = a, W))) * span + low
  g <- as.vector(predict(hal(W, A, "binomial", 1 / nrow(W)), new_data = W))
  e <- tmle(Y, A, W, Q = cbind(at(0), at(1)), g1W = g, gbound = c(.025, .975), alpha = 1 - 1e-5,
            family = if (y == "y") "gaussian" else "binomial")$estimates
  e <- e[intersect(NAMES, names(e))]
  sapply(e[sapply(e, function(v) is.list(v) && is.numeric(v$psi))], function(v) v$psi)
}
out <- list()
for (y in c("y", "b")) {
  r <- sapply(seq_len(nrow(rows)), function(i) one(y, d[rows[i, ], ]))
  out[[y]] <- lapply(as.data.frame(t(r)), function(v)
    list(draws = v, se = sd(v), ci = quantile(v, c(.025, .975), names = FALSE)))
}
v <- function(p) as.character(packageVersion(p))
out$versions <- list(R = R.version.string, tmle = v("tmle"), hal9001 = v("hal9001"), glmnet = v("glmnet"))
write_json(out, file.path(here, "hal_bootstrap_R.json"), digits = 17, auto_unbox = TRUE)
