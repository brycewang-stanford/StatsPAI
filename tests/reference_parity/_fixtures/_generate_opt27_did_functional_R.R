# didFF 0.1.0 on an unbalanced panel for the options no earlier fixture ran:
# Abadie's inverse probability weighting, one period of anticipation, rows as
# a repeated cross-section, and units kept although some periods are missing.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_did_functional_R.R
suppressPackageStartupMessages({library(did); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures/"
dat <- read.csv(paste0(fx, "opt27_did_panel.csv"))
dat <- dat[!is.na(dat$y), ]
dat$row <- seq_len(nrow(dat))
# did's default keeps the units seen in every period; handed over as such
whole <- dat[ave(dat$year, dat$id, FUN = length) == 9, ]
cases <- list(
  abadie = list(data = whole, xformla = ~xc, est_method = DRDID::ipw_did_panel),
  anticipation = list(data = whole, anticipation = 1),
  unbalanced = list(allow_unbalanced_panel = TRUE, xformla = ~xc,
                    est_method = "reg"),
  unbalanced_w = list(allow_unbalanced_panel = TRUE, weightsname = "w",
                      control_group = "notyettreated"),
  rows = list(panel = FALSE, idname = "row", xformla = ~xc,
              est_method = "ipw"),
  rows_anticipation = list(panel = FALSE, idname = "row", anticipation = 1,
                           weightsname = "wt")
)
run <- function(f, case) {
  a <- list(data = dat, yname = "y", tname = "year", idname = "id",
            gname = "g", nbins = 7, control_group = "nevertreated")
  if (identical(f, didFF::didFF)) a$cores <- 1
  a[names(case)] <- case
  tryCatch({
    r <- suppressMessages(suppressWarnings(do.call(f, a)))
    lapply(r$table, as.character)
  }, error = function(e) list(error = conditionMessage(e)))
}
out <- list(didff = lapply(cases, function(k) run(didFF::didFF, k)),
            distdd = lapply(cases, function(k) run(didFF::distDD, k)))
write(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
      paste0(fx, "opt27_did_functional_R.json"))
