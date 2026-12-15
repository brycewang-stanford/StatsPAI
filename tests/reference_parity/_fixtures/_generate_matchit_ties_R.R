# Reference values for sp.match(ties="matchit") checked in
# tests/reference_parity/test_matchit_ties_parity.py.
# Run from this folder:  Rscript _generate_matchit_ties_R.R
# matchit_ties.csv is synthetic (800 units, 24 covariate cells, so every
# propensity score is shared by many units), made by
#   rng = np.random.default_rng(20261215); a = rng.integers(0, 4, n);
#   b = rng.integers(0, 3, n); c = rng.binomial(1, 0.4, n);
#   d = uniform < 1 / (1 + exp(-(-1 + 0.4 a - 0.3 b + 0.5 c)));
#   y = 1 + 0.5 d + 0.3 a - 0.2 b + 0.4 c + normal, rounded to 6 places
# The scores are written at 17 significant digits ("distance"), so the
# Python side can match on exactly MatchIt's numbers: R's glm can give two
# units with identical covariates scores one ulp apart, and the matching
# rule is what these fixtures pin.
suppressMessages({library(MatchIt); library(jsonlite)})
d <- read.csv("matchit_ties.csv")
f <- d ~ a + b + c
calls <- list(
  replace = list(replace = TRUE),
  largest = list(m.order = "largest"),
  smallest = list(m.order = "smallest"),
  data = list(m.order = "data"),
  caliper = list(m.order = "largest", caliper = 0.05, std.caliper = FALSE),
  caliper_replace = list(replace = TRUE, caliper = 0.05, std.caliper = FALSE),
  ratio2 = list(m.order = "largest", ratio = 2),
  ratio2_replace = list(replace = TRUE, ratio = 2)
)
out <- list()
for (name in names(calls)) {
  m <- suppressWarnings(do.call(matchit, c(list(f, data = d, method = "nearest"),
                                           calls[[name]])))
  md <- match.data(m)
  w <- md$weights
  mm <- m$match.matrix
  out[[name]] <- list(
    att = weighted.mean(md$y[md$d == 1], w[md$d == 1]) -
      weighted.mean(md$y[md$d == 0], w[md$d == 0]),
    n_matched = sum(!is.na(mm[, 1])),
    treated_row = as.integer(rownames(mm)),
    control_rows = lapply(seq_len(nrow(mm)), function(i) {
      v <- as.integer(mm[i, ]); sort(v[!is.na(v)])
    })
  )
  if (name == "replace") out$distance <- sprintf("%.17g", m$distance)
}
out$versions <- list(R = R.version.string, MatchIt = as.character(packageVersion("MatchIt")))
write_json(out, "matchit_ties_R.json", digits = NA, auto_unbox = TRUE, pretty = TRUE)
