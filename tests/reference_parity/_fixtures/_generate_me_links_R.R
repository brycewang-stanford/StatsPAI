# R reference for test_me_binary_ordinal_links_parity.py: glmmTMB's Laplace
# probit on toenail.csv. nlminb stops 5e-6 (relative) short of the maximum, so
# the fit is finished with Newton steps on TMB's own gradient, and the
# covariance is the (Richardson) derivative of that gradient.
# Writes me_links_R.json. Run from this directory: Rscript _generate_me_links_R.R
suppressPackageStartupMessages({library(glmmTMB); library(jsonlite)})
d <- read.csv("../../fixtures/book_dec05r2_multilevel/toenail.csv")
d$trt_month <- d$treatment * d$month
d$patient <- factor(d$patient)
m <- glmmTMB(outcome ~ treatment + month + trt_month + (1 | patient), data = d,
             family = binomial(link = "probit"))
gr <- m$obj$gr; p <- m$fit$par
hess <- function(p) {
  J <- sapply(seq_along(p), function(j) {
    D <- function(h) {
      e <- replace(0 * p, j, h)
      as.numeric(gr(p + e) - gr(p - e)) / (2 * h)
    }
    (4 * D(5e-4) - D(1e-3)) / 3
  })
  (J + t(J)) / 2
}
for (i in 1:4) p <- p - solve(hess(p), as.numeric(gr(p)))
stopifnot(max(abs(gr(p))) < 1e-7)
se <- sqrt(diag(solve(hess(p))))
v <- exp(2 * p[5])
out <- list(glmmTMB = as.character(packageVersion("glmmTMB")), R = R.version.string,
            ll = -as.numeric(m$obj$fn(p)), b = unname(p[1:4]), se = unname(se[1:4]),
            var = unname(v), se_var = unname(2 * v * se[5]),
            gradient = max(abs(gr(p))))
writeLines(toJSON(out, digits = 15, auto_unbox = TRUE, pretty = TRUE), "me_links_R.json")
