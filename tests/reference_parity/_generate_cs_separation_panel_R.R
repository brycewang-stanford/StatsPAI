# Reference for test_cs_separation_parity.py: R did 2.5.1, black-box output.
# Rscript tests/reference_parity/_generate_cs_separation_panel_R.R
suppressPackageStartupMessages(library(did))
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "cs_separation_panel.csv"))
rows <- list()
add <- function(set, m, wt, what, g, t, est, se)
  rows[[length(rows) + 1]] <<- data.frame(set, method = m, weights = wt, what, g, t,
    att = sprintf("%.15g", est), se = sprintf("%.15g", se))
for (set in c("separated", "controls_apart"))
  for (m in c("dr", "ipw")) for (wt in c("none", "w")) {
    a <- suppressWarnings(suppressMessages(att_gt("y", "t", "id", "g",
      xformla = as.formula(paste("~ x +", set)), data = d, est_method = m,
      weightsname = if (wt == "none") NULL else wt, control_group = "nevertreated",
      bstrap = FALSE, cband = FALSE, base_period = "universal")))
    add(set, m, wt, "cell", a$group, a$t, a$att, a$se)
    s <- suppressWarnings(aggte(a, "simple", na.rm = TRUE, bstrap = FALSE, cband = FALSE))
    add(set, m, wt, "simple", NA, NA, s$overall.att, s$overall.se)
    e <- suppressWarnings(aggte(a, "dynamic", na.rm = TRUE, bstrap = FALSE, cband = FALSE))
    add(set, m, wt, "dynamic", NA, e$egt, e$att.egt, e$se.egt)
  }
write.csv(do.call(rbind, rows), file.path(here, "cs_separation_panel_R.csv"), row.names = FALSE)
