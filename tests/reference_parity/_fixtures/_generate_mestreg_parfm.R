# ---------------------------------------------------------------------------
# R reference for delayed entry in sp.mestreg (Stata's mestreg refuses it).
#
# Requires: R with parfm (>= 2.7.8), survival and jsonlite.
# Run:      Rscript _generate_mestreg_parfm.R      (from this directory)
#
# parfm integrates the lognormal frailty by the Laplace approximation, so it
# is compared with intmethod = "laplace". parfm is GPL: run as a program.
# ---------------------------------------------------------------------------
suppressMessages({library(parfm); library(survival); library(jsonlite)})
d <- read.csv("survival_models_data.csv")
one <- function(f) {
    m <- suppressWarnings(parfm(f, cluster = "g", data = d, dist = "weibull", frailty = "lognormal"))
    list(term = rownames(m), estimate = unname(m[, "ESTIMATE"]), se = unname(m[, "SE"]),
         ll = as.numeric(attr(m, "loglik")))
}
out <- list(no_entry = one(Surv(t, e) ~ x1 + x2), entry = one(Surv(t0, t, e) ~ x1 + x2))
out$`_meta` <- list(R = R.version.string, parfm = as.character(packageVersion("parfm")))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE), "mestreg_parfm.json")
