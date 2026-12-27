# Every combination of fixest's small-sample switches, for OLS and Poisson.
# Rscript tests/reference_parity/_fixtures/_generate_opt27_fixest.R (repo root)
# Data: opt27_fixest.csv, an unbalanced firm-year panel with missing values,
# singletons, eight industries that nest the firms and a collinear column.
suppressMessages({library(fixest); library(jsonlite)})
setFixest_nthreads(1); setFixest_notes(FALSE)
here <- "tests/reference_parity/_fixtures/"
d <- read.csv(paste0(here, "opt27_fixest.csv"))
vcs <- list(iid = "iid", hetero = "hetero", firm = ~firm, ind = ~ind,
            two = ~firm + year, two_ind = ~ind + year)
fes <- c(none = "", firm = "| firm", both = "| firm + year")
out <- list()
for (est in c("feols", "fepois")) for (fe in names(fes)) for (w in c("none", "w")) {
  if (est == "fepois" && fe == "firm") next
  f <- as.formula(paste(if (est == "feols") "y" else "c", "~ x1 + x2 + x3", fes[[fe]]))
  wt <- if (w == "w") d$w else NULL
  m <- if (est == "feols") {
    feols(f, data = d, weights = wt, fixef.rm = "perfect_fit", fixef.tol = 3e-12)
  } else {
    fepois(f, data = d, weights = wt, fixef.rm = "perfect_fit", fixef.tol = 3e-12,
           glm.tol = 1e-12, glm.iter = 200)
  }
  for (v in if (est == "feols") names(vcs) else c("iid", "hetero", "firm", "two")) for (ka in c(TRUE, FALSE))
    for (kf in c("nonnested", "full", "none")) for (ga in c(TRUE, FALSE)) for (gd in c("min", "conventional")) {
      if (gd == "conventional" && !v %in% c("two", "two_ind")) next
      s <- summary(m, vcov = vcs[[v]],
                   ssc = ssc(K.adj = ka, K.fixef = kf, G.adj = ga, G.df = gd))
      out[[length(out) + 1]] <- list(est = est, fe = fe, w = w, vcov = v, k_adj = ka,
        k_fixef = kf, G_adj = ga, G_df = gd, coef = unname(coef(s)), se = unname(se(s)),
        p = unname(pvalue(s)))
    }
}
write_json(list(version = as.character(packageVersion("fixest")), rows = out),
           paste0(here, "opt27_fixest_R.json"), auto_unbox = TRUE, digits = 16)
