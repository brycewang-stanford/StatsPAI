# etwfe::emfx with a Richardson Jacobian, on the panels whose committed
# references use marginaleffects' default forward difference:
#   * mpdta (tests/r_parity/data/17_etwfe.csv), clustered on the county;
#   * castle with estimation weights (tests/test_etwfe_weights_reference.py).
# For every aggregation: the default SE (fdforward) and numderiv = "richardson".
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_etwfe_richardson_R.R <castle.csv>
# castle.csv is sp.datasets.castle_doctrine(event_time=True) with gvar NaN -> 0.
suppressPackageStartupMessages({library(etwfe); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
TYPES <- c("simple", "group", "calendar", "event")

rows <- function(fit) {
  out <- list()
  for (type in TYPES) for (num in c("fdforward", "richardson")) {
    e <- as.data.frame(emfx(fit, type = type, numderiv = num))
    key <- if (type == "simple") NA else e[[c(group = "first_treat", calendar = "tt",
                                              event = "event")[[type]]]]
    out[[type]][[num]] <- list(key = key, estimate = e$estimate, se = e$std.error)
  }
  out
}

mp <- read.csv("tests/r_parity/data/17_etwfe.csv")
mp$first_treat <- as.numeric(mp$first_treat); mp$tt <- as.integer(mp$year)
castle <- read.csv(args[1])
castle <- data.frame(y = castle$l_homicide, tt = as.integer(castle$year),
                     first_treat = as.numeric(castle$gvar), id = castle$sid, w = castle$popwt)
res <- list()
for (cg in c("notyet", "never")) {
  res[[paste0("mpdta_", cg)]] <- rows(etwfe(lemp ~ 0, tvar = tt, gvar = first_treat,
    data = mp, vcov = ~countyreal, cgroup = cg))
  res[[paste0("castle_", cg)]] <- rows(etwfe(y ~ 0, tvar = tt, gvar = first_treat,
    data = castle, vcov = ~id, cgroup = cg, weights = ~w))
}
res$versions <- list(R = as.character(getRversion()), etwfe = as.character(packageVersion("etwfe")),
  fixest = as.character(packageVersion("fixest")),
  marginaleffects = as.character(packageVersion("marginaleffects")))
write_json(res, "tests/reference_parity/_fixtures/etwfe_richardson_R.json",
           digits = NA, auto_unbox = TRUE, na = "null")
