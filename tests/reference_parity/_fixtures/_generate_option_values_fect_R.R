# Options of the pre-trend tests of fect::fect and its lambda grid.
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_option_values_fect_R.R
suppressMessages(library(fect))
fx <- "tests/reference_parity/_fixtures/"
d <- read.csv(paste0(fx, "synth_family_fect.csv"))
fit <- function(...) suppressMessages(suppressWarnings(
  fect(Y ~ D, data = d, index = c("id", "time"), method = "fe",
       force = "two-way", CV = FALSE, se = TRUE, vartype = "jackknife",
       parallel = FALSE, tol = 1e-12, max.iteration = 20000, ...)))
keep <- c("f.stat", "f.p", "f.threshold", "f.equiv.p", "df1", "df2", "N_bar",
          "tost.threshold", "tost.equiv.p")
cases <- list(
  default = list(),
  tost_threshold = list(tost.threshold = 0.5),
  f_threshold = list(f.threshold = 0.1),
  proportion_high = list(proportion = 0.9),
  pre_periods = list(pre.periods = c(-3, -1)))
out <- lapply(cases, function(a) do.call(fit, a)$test.out[keep])
grid <- function(k) {
  o <- NULL
  invisible(capture.output(o <- suppressMessages(suppressWarnings(
    fect(Y ~ D, data = d, index = c("id", "time"), method = "mc",
         force = "two-way", CV = TRUE, nlambda = k, se = FALSE,
         parallel = FALSE, tol = 1e-10, max.iteration = 20000, seed = 1)))))
  o$lambda.seq
}
out$nlambda <- lapply(c("5" = 5, "8" = 8), grid)
out$version <- as.character(packageVersion("fect"))
jsonlite::write_json(out, paste0(fx, "option_values_fect_R.json"),
                     digits = 16, auto_unbox = TRUE, null = "null", pretty = TRUE)
