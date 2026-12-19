# Reference numbers for tests/reference_parity/test_design_robust_es_parity.py
# The regression sp.design_robust_event_study runs is a two-way fixed-effects
# event study: one dummy per relative time in [-leads, lags] except -1, one
# unreported dummy for relative times above `lags`, unit and period effects,
# cluster-robust covariance. fixest::feols fits the same regression here.
# Run from this directory: Rscript _generate_design_robust_es_R.R
suppressPackageStartupMessages({
  library(fixest)
  library(jsonlite)
})
setFixest_notes(FALSE)
d <- read.csv("design_robust_es_data.csv")
d$rel <- ifelse(d$g > 0, d$t - d$g, NA)

samples <- list(
  balanced = d,
  unbalanced = d[d$keep == 1, ],
  # every unit observed in a window of six consecutive periods
  rotating = d[d$t >= (d$id * 7) %% 5 + 1 & d$t < (d$id * 7) %% 5 + 7, ]
)
cases <- list(
  list(id = "balanced_w3_unit", sample = "balanced", leads = 3, lags = 3, cluster = "id"),
  list(id = "balanced_w2_state", sample = "balanced", leads = 2, lags = 2, cluster = "st"),
  list(id = "balanced_w5_unit", sample = "balanced", leads = 5, lags = 5, cluster = "id"),
  list(id = "unbalanced_w3_unit", sample = "unbalanced", leads = 3, lags = 3, cluster = "id"),
  list(id = "unbalanced_w2_state", sample = "unbalanced", leads = 2, lags = 2, cluster = "st"),
  list(id = "rotating_w2_state", sample = "rotating", leads = 2, lags = 2, cluster = "st")
)

out <- list(`_meta` = list(
  R = R.version.string, fixest = as.character(packageVersion("fixest")),
  data = "design_robust_es_data.csv",
  vcov = "cluster, ssc(adj = FALSE, cluster.adj = TRUE): G / (G - 1) only"
), cases = list())
for (cs in cases) {
  s <- samples[[cs$sample]]
  ks <- setdiff(seq(-cs$leads, cs$lags), -1)
  nm <- character(0)
  for (k in ks) {
    v <- paste0("es_", ifelse(k < 0, paste0("m", -k), k))
    s[[v]] <- as.numeric(!is.na(s$rel) & s$rel == k)
    nm <- c(nm, v)
  }
  s$post_bin <- as.numeric(!is.na(s$rel) & s$rel > cs$lags)
  rhs <- c(nm, if (any(s$post_bin == 1)) "post_bin")
  f <- as.formula(paste("y ~", paste(rhs, collapse = " + "), "| id + t"))
  cl <- as.formula(paste0("~", cs$cluster))
  # fixef.tol: the default 1e-6 stops the unbalanced demeaning early enough
  # to move the standard errors in the 8th digit.
  m <- feols(f, s,
    cluster = cl, ssc = ssc(adj = FALSE, cluster.adj = TRUE),
    fixef.tol = 1e-11, fixef.iter = 100000
  )
  V <- vcov(m)[nm, nm, drop = FALSE]
  post <- which(ks >= 0)
  w <- rep(0, length(ks))
  w[post] <- 1 / length(post)
  out$cases[[cs$id]] <- list(
    sample = cs$sample, leads = cs$leads, lags = cs$lags, cluster = cs$cluster,
    n = nobs(m), n_clusters = length(unique(s[[cs$cluster]])),
    n_regressors = length(rhs), rel_time = ks,
    coef = unname(coef(m)[nm]), se_cluster_adj_only = unname(sqrt(diag(V))),
    post_bin_coef = if ("post_bin" %in% rhs) unname(coef(m)["post_bin"]) else NULL,
    n_post_bin = sum(s$post_bin),
    avg_post = sum(w * coef(m)[nm]),
    avg_post_se_cluster_adj_only = sqrt(drop(t(w) %*% V %*% w)),
    se_fixest_default = unname(se(feols(f, s, cluster = cl, fixef.tol = 1e-11))[nm])
  )
}
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE), "design_robust_es_R.json")
