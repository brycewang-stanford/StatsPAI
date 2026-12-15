# Data and R results for test_mediation_dml_parity.py:
# medshift 0.1.4, medoutcon 0.2.5, causalweight 1.1.6, origami 1.0.8, sl3.
suppressPackageStartupMessages({
  library(medshift); library(medoutcon); library(causalweight); library(sl3)
})
set.seed(20261214)
n <- 1500
x1 <- round(rnorm(n), 6); x2 <- rbinom(n, 1, .4)
d <- rbinom(n, 1, plogis(.2 + .5 * x1 - .5 * x2))
l <- rbinom(n, 1, plogis(-.4 + .7 * d + .4 * x1))
m1 <- round(.2 + .5 * d + .3 * x1 + rnorm(n), 6)
m2 <- round(.3 * d + .4 * m1 + .6 * l - .2 * x2 + rnorm(n), 6)
y <- round(.3 * d + .4 * m1 + .5 * m2 + .4 * l + .3 * x1 + rnorm(n), 6)
df <- data.frame(y, d, l, m1, m2, x1, x2)

# medshift draws its folds first: the same seed gives the same folds
fold_of <- function(v) {
  out <- integer(n)
  for (f in v) out[f$validation_set] <- f$v - 1L
  out
}
W <- df[, c("x1", "x2")]; Z <- df[, c("m1", "m2")]

set.seed(11)
df$fold <- fold_of(origami::make_folds(n, fold_fun = origami::folds_vfold,
  V = 5, cluster_ids = seq_len(n)))
write.csv(df, "mediation_dml.csv", row.names = FALSE)
lib <- function() sl3::Lrnr_glm$new()
rows <- list()
add <- function(case, delta, est, se) {
  rows[[length(rows) + 1]] <<- sprintf("%s,%s,%.17g,%.17g", case, delta, est, se)
}
for (dl in c(.5, 3)) {
  set.seed(11)
  r <- medshift(W = W, A = d, Z = Z, Y = y, delta = dl, g_learners = lib(),
    e_learners = lib(), m_learners = lib(), phi_learners = lib(),
    estimator = "onestep", estimator_args = list(cv_folds = 5))
  add("medshift", dl, r$theta, sqrt(r$var))
}
# natural effects with two mediators, cross-fitted lasso
set.seed(3)
r <- medDML(y = y, d = d, m = as.matrix(Z), x = as.matrix(W))$results
for (k in colnames(r)[1:5]) add("medDML", k, r[1, k], r[2, k])
# interventional effects with the binary confounder l
g <- function() sl3::Lrnr_glm_fast$new()
for (e in c("direct", "indirect")) {
  set.seed(4)
  r <- medoutcon(W = W, A = d, Z = l, M = data.frame(m2 = m2), Y = y,
    effect = e, u_learners = g(), v_learners = g(), estimator = "onestep",
    estimator_args = list(cv_folds = 5L))
  add("medoutcon", e, r$theta, sqrt(r$var))
}
writeLines(c("case,what,estimate,se", unlist(rows)), "mediation_dml_r.csv")
cat(R.version.string, "\n")
