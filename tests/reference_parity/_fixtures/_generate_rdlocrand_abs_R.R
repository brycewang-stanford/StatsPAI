# Two-sided p-values of R's rdrandinf / rdwinselect (rdlocrand 3.0.1), with the
# random assignments they drew, so that the p-values can be recomputed without
# simulation error. The assignments are what base::sample returned while the
# command ran, recorded with trace().
#
# rdlocrand_abs_draws.csv: window, then the 0/1 assignment of the rows of the
#   window in data order; the first row of a window is the observed one.
# rdlocrand_abs_R.json: the p-values.
# From 2.0 until 3.0 the Kolmogorov-Smirnov p-value was wrong (see
# test_rdlocrand_v1_parity.py), hence a library that holds 3.0
# (github.com/rdpackages/rdlocrand). Run from tests/reference_parity/_fixtures:
#   RDLOCRAND_LIB=... Rscript _generate_rdlocrand_abs_R.R
.libPaths(c(Sys.getenv("RDLOCRAND_LIB"), .libPaths()))
suppressMessages({library(rdlocrand); library(jsonlite)})
stopifnot(packageVersion("rdlocrand") >= "3.0")
d <- read.csv("rdlocrand_doubled_data.csv")
got <- list()
record <- function(expr) {
  got <<- list()
  suppressMessages(trace("sample", where = baseenv(), print = FALSE,
    exit = quote(.GlobalEnv$got[[length(.GlobalEnv$got) + 1]] <- returnValue())))
  on.exit(suppressMessages(untrace("sample", where = baseenv())))
  force(expr)
}
reps <- 500
values <- list(); lines <- "window,assignment"; seen <- list()
keep <- function(w) {
  a <- vapply(got, function(v) paste(as.integer(v), collapse = ""), "")
  stopifnot(length(a) == reps)
  tag <- as.character(w)
  if (is.null(seen[[tag]])) {
    seen[[tag]] <<- a
    obs <- paste(d$d[abs(d$x) <= w / 10 + 1e-9], collapse = "")
    lines <<- c(lines, paste0(w, ",a", c(obs, a)))
  } else stopifnot(identical(seen[[tag]], a))
}
for (s in c("diffmeans", "ranksum", "ksmirnov")) {
  o <- record(rdrandinf(d$y, d$x, wl = -1.2, wr = 1.2, reps = reps, seed = 777,
                        statistic = s, quietly = TRUE))
  keep(12)
  values[[paste0("rdrandinf_", s)]] <- o$p.value
}
o <- record(rdrandinf(d$y, d$x, wl = -1.2, wr = 1.2, reps = reps, seed = 777,
                      nulltau = 0.4, quietly = TRUE))
keep(12)
values[["rdrandinf_nulltau"]] <- o$p.value
for (w in c(6, 9, 12)) for (s in c("diffmeans", "ranksum", "ksmirnov", "hotelling")) {
  invisible(capture.output(
    o <- record(rdwinselect(d$x, d[, c("w", "y")], wmin = w / 10, wstep = 0.3,
                            nwindows = 1, reps = reps, seed = 777, statistic = s))))
  keep(w)
  values[[paste("rdwinselect", s, w, sep = "_")]] <- unname(o$results[1, 1])
}
values[["_meta"]] <- list(rdlocrand = as.character(packageVersion("rdlocrand")),
                          R = R.version.string)
writeLines(lines, "rdlocrand_abs_draws.csv")
writeLines(toJSON(values, auto_unbox = TRUE, digits = NA, pretty = TRUE), "rdlocrand_abs_R.json")
