# etwfe::emfx with a Richardson Jacobian on the weighted divorce panel
# (tests/fixtures/divorce_no_fault_panel.csv, always_treated == 0). Same
# comparison as _generate_etwfe_richardson_R.R, in its own file because the
# numerical Jacobian of this 300-coefficient model takes a long time. The
# result is rewritten after every aggregation. Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_etwfe_richardson_divorce_R.R
suppressPackageStartupMessages({library(etwfe); library(jsonlite)})
fixest::setFixest_nthreads(1)
d <- read.csv("tests/fixtures/divorce_no_fault_panel.csv")
d <- d[d$always_treated == 0, ]
d <- data.frame(y = d$asmrs, tt = as.integer(d$year), id = d$stfips, w = d$weight,
                first_treat = ifelse(is.na(d$nfd), 0, as.numeric(d$nfd)))
out <- "tests/reference_parity/_fixtures/etwfe_richardson_divorce_R.json"
res <- list(versions = list(R = as.character(getRversion()),
  etwfe = as.character(packageVersion("etwfe")), fixest = as.character(packageVersion("fixest")),
  marginaleffects = as.character(packageVersion("marginaleffects"))))
for (cg in c("notyet", "never")) {
  fit <- etwfe(y ~ 0, tvar = tt, gvar = first_treat, data = d, vcov = ~id,
               cgroup = cg, weights = ~w)
  for (type in c("simple", "group", "calendar", "event")) {
    for (num in c("fdforward", "richardson")) {
      t0 <- proc.time()[[3]]
      e <- as.data.frame(emfx(fit, type = type, numderiv = num))
      key <- if (type == "simple") NA else e[[c(group = "first_treat", calendar = "tt",
                                                event = "event")[[type]]]]
      res[[cg]][[type]][[num]] <- list(key = key, estimate = e$estimate, se = e$std.error)
      cat(cg, type, num, proc.time()[[3]] - t0, "s\n")
    }
    write_json(res, out, digits = NA, auto_unbox = TRUE, na = "null")
  }
}
