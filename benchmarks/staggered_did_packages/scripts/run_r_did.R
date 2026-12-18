# Reference: R did (Callaway & Sant'Anna), analytic SE, never-treated controls.
suppressPackageStartupMessages(library(did))
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
specs <- list(
  castle = list(f = "castle.csv", y = "l_homicide", i = "sid", t = "year", g = "gvar"),
  mpdta  = list(f = "mpdta.csv",  y = "lemp",       i = "countyreal", t = "year", g = "first_treat")
)
cat("did version", as.character(packageVersion("did")), "\n")
for (nm in names(specs)) {
  s <- specs[[nm]]
  d <- read.csv(file.path(dir, s$f))
  d[[s$g]] <- as.integer(d[[s$g]])
  fit_once <- function() {
    a <- att_gt(yname = s$y, tname = s$t, idname = s$i, gname = s$g, data = d,
                control_group = "nevertreated", est_method = "dr", bstrap = FALSE, cband = FALSE)
    aggte(a, type = "simple", bstrap = FALSE)
  }
  ag <- fit_once()
  ts <- sapply(1:3, function(k) system.time(fit_once())[["elapsed"]])
  cat(sprintf("RESULT %s att=%.10f se=%.10f median_s=%.4f\n", nm, ag$overall.att, ag$overall.se, median(ts)))
}
