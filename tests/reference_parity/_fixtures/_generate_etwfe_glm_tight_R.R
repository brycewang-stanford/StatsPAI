# etwfe 0.6.2 GLM fits on the two panels of test_etwfe_glm_parity.py, run to
# convergence: glm.tol = 1e-12, a second fit started from the first one (so
# that fixest's bread uses the converged IRLS weights) and a Richardson
# Jacobian in marginaleffects. "shipped" is the same call with the defaults.
#   Rscript tests/reference_parity/_fixtures/_generate_etwfe_glm_tight_R.R
suppressPackageStartupMessages({library(etwfe); library(jsonlite)})
KEYS <- c(group = "g", calendar = "year", event = "event")
rows <- function(fit, num) sapply(c("simple", names(KEYS)), function(type) {
  e <- as.data.frame(emfx(fit, type = type, numderiv = num))
  key <- if (type == "simple") 0 else e[[KEYS[[type]]]]
  list(key = I(as.numeric(key)), estimate = I(e$estimate), se = I(e$std.error))
}, simplify = FALSE)
out <- list()
for (fam in c("poisson", "logit")) {
  d <- read.csv(sprintf("tests/reference_parity/_fixtures/etwfe_%s_panel.csv", fam))
  run <- function(...) etwfe(y ~ 1, tvar = year, gvar = g, data = d, vcov = ~id,
                             family = fam, ...)
  first <- run(glm.tol = 1e-12)
  out[[fam]] <- list(shipped = rows(run(), "fdforward"),
                     tight = rows(run(glm.tol = 1e-12, start = coef(first)), "richardson"))
}
out$versions <- lapply(setNames(nm = c("etwfe", "fixest", "marginaleffects")),
                       function(p) as.character(packageVersion(p)))
write_json(out, "tests/reference_parity/_fixtures/etwfe_glm_tight_R.json",
           digits = NA, auto_unbox = TRUE, pretty = TRUE)
