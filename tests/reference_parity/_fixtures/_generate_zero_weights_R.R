# Reference numbers for tests/reference_parity/test_zero_weights_parity.py.
# Run from the repository root. Every file has rows of weight zero; each program
# gets the whole file and decides itself what to do with them.
suppressMessages({library(fixest); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures/zero_weights_"
d <- read.csv(paste0(fx, "rows.csv")); p <- read.csv(paste0(fx, "panel.csv"))
fit <- function(m, ...) list(coef = as.list(coef(m)), se = as.list(se(m, ...)), n = nobs(m),
                             df = degrees_freedom(m, "t"))
out <- list(version = list(R = as.character(getRversion()),
                           fixest = as.character(packageVersion("fixest"))))
out$feols_iid <- fit(feols(y ~ x + x1 | g, d, weights = ~w, vcov = "iid", notes = FALSE))
out$feols_cluster <- fit(feols(y ~ x + x1 | g, d, weights = ~w, cluster = ~s, notes = FALSE))
out$fepois <- fit(fepois(count ~ x + x1 | g, d, weights = ~w, vcov = "iid", notes = FALSE,
                         glm.tol = 1e-10, fixef.tol = 1e-9))
a <- anova(lm(y ~ x + factor(s), d, weights = w))
out$anova <- list(ss = a[["Sum Sq"]], df = a[["Df"]], F = a[["F value"]][1:2], p = a[["Pr(>F)"]][1:2])
p$cohort <- ifelse(p$first == 0, 1000, p$first)
p$rel <- ifelse(p$first == 0, -1000, pmax(-2, pmin(2, p$t - p$first)))
s <- feols(y ~ sunab(cohort, t) | id + t, p, weights = ~w, cluster = ~id, notes = FALSE)
out$sunab <- fit(s)
out$event <- fit(feols(y ~ i(rel, ref = c(-1, -1000)) | id + t, p, weights = ~w,
                       cluster = ~id, notes = FALSE))
out$twfe <- fit(feols(y ~ d | id + t, p, weights = ~w, cluster = ~id, notes = FALSE))
suppressMessages(library(survey))
des <- svydesign(~1, weights = ~w, data = d)
r <- rake(des, list(~d, ~s), list(data.frame(d = 0:1, Freq = c(45, 55)),
                                  data.frame(s = 0:2, Freq = c(30, 30, 40))),
          control = list(maxit = 200, epsilon = 1e-12))
out$rake <- weights(r) / sum(weights(r))
g <- calibrate(des, ~ x + x1 - 1, c(x = 5, x1 = 3), calfun = "linear")
out$calibrate <- unname(weights(g))
out$version$survey <- as.character(packageVersion("survey"))
write_json(out, paste0(fx, "R.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
