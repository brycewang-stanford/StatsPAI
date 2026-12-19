#!/usr/bin/env Rscript
# =====================================================================
#  Reference values for sp.overlap_weighted_did on a two-period panel.
#
#  Reads overlap_did_panel.csv (_generate_overlap_did_data.py), takes the
#  outcome change dy = y_post - y_pre per unit and computes the
#  overlap-weighted (ATO) contrast with PSweight (Zhou, Tong, Li, Li):
#
#      PSweight(ps.formula = treat ~ x1 + x2, yname = "dy",
#               weight = "overlap")
#
#  PSweight fits the propensity score by maximum-likelihood logit (glm) and
#  weights treated units by 1 - e and controls by e. Its standard error is
#  the M-estimation sandwich that accounts for the estimated score; it is
#  written out but is a different quantity from StatsPAI's bootstrap with
#  the weights held fixed, and is not compared.
#
#  Also written: the fitted scores and logit coefficients (glm iterated to
#  1e-14), so the test can hand R's own scores to StatsPAI and take the
#  logit optimiser out of the comparison. Two score models: x1 + x2, x1.
#
#  Environment: R 4.5.2 / PSweight 2.1.2
# =====================================================================
suppressPackageStartupMessages({library(PSweight); library(jsonlite)})
.a <- commandArgs(trailingOnly = FALSE)
.f <- sub("^--file=", "", .a[grep("^--file=", .a)])
OUT <- if (length(.f)) dirname(normalizePath(.f[1])) else "."
d <- read.csv(file.path(OUT, "overlap_did_panel.csv"))
pre <- d[d$post == 0, ]; post <- d[d$post == 1, ]
stopifnot(all(pre$id == post$id))
w <- data.frame(id = pre$id, treat = pre$treat, x1 = pre$x1, x2 = pre$x2,
                dy = post$y - pre$y)

one <- function(fml) {
  fit <- PSweight(ps.formula = fml, yname = "dy", data = w, weight = "overlap")
  s <- summary(fit)
  ps <- glm(fml, data = w, family = binomial,
            control = glm.control(epsilon = 1e-14, maxit = 100))
  list(formula = deparse(fml),
       muhat_control = unname(fit$muhat[1]), muhat_treated = unname(fit$muhat[2]),
       group_order = names(fit$muhat),
       estimate = unname(s$estimates[1, "Estimate"]),
       se_sandwich = unname(s$estimates[1, "Std.Error"]),
       ps_coef = unname(coef(ps)), ps = unname(fitted(ps)))
}
res <- list(
  `_meta` = list(R = R.version.string,
                 PSweight = as.character(packageVersion("PSweight"))),
  id = w$id,
  x1_x2 = one(treat ~ x1 + x2),
  x1 = one(treat ~ x1))
writeLines(toJSON(res, digits = 17, auto_unbox = TRUE, pretty = TRUE),
           file.path(OUT, "overlap_did_R.json"))
print(res$x1_x2[c("estimate", "se_sandwich", "muhat_control", "muhat_treated", "group_order")])
