# nprobust::lprobust under every vce, with and without clusters.
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_lprobust_vce_R.R
suppressMessages({library(nprobust); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "lprobust_vce_data.csv"))
ev <- c(-0.8, 0.3, 1.4)
cols <- c("eval", "h", "b", "N", "tau.us", "tau.bc", "se.us", "se.rb")
specs <- list(
  default  = list(),
  supplied = list(h = 0.7, b = 1.1),
  p2d1     = list(p = 2, deriv = 1, kernel = "tri"),
  imse     = list(bwselect = "imse-dpi", kernel = "uni"),
  ce       = list(bwselect = "ce-dpi"))
out <- list()
for (s in names(specs)) for (v in c("nn", "hc0", "hc1", "hc2", "hc3", "cr1", "cr2", "cr3")) for (cl in c(FALSE, TRUE)) {
  if (!cl && substr(v, 1, 2) == "cr") next
  a <- c(list(y = d$y, x = d$x, eval = ev, vce = v), specs[[s]])
  if (cl) a$cluster <- d$g
  r <- tryCatch(do.call(lprobust, a)$Estimate, error = function(e) conditionMessage(e))
  key <- paste(s, v, if (cl) "cluster" else "none", sep = "|")
  out[[key]] <- if (is.character(r)) list(error = r) else lapply(setNames(cols, cols), function(k) unname(r[, k]))
}
out$version <- as.character(packageVersion("nprobust"))
write_json(out, file.path(here, "lprobust_vce_R.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
