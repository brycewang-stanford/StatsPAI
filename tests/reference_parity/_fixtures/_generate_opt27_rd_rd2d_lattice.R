# sp.rd2d / sp.rd2d_bw against R rd2d on scores that lie on a lattice (many
# ties, exact distances), so that the sample size in the CER and kink rates,
# the bwcheck windows and the edge of a window are all settled.
# opt27_rd_rd2d_lattice.csv: 1300 rows, scores on multiples of 1/64, 23
# clusters numbered with gaps, made by numpy (default_rng(8123)). The calls are
# the entries of opt27_rd_rd2d_lattice_cells.json, which the test reads too.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_rd_rd2d_lattice.R
suppressMessages({
  library(rd2d)
  library(jsonlite)
})
fx <- "tests/reference_parity/_fixtures"
cells <- read_json(file.path(fx, "opt27_rd_rd2d_lattice_cells.json"))
d <- read.csv(file.path(fx, "opt27_rd_rd2d_lattice.csv"))
u <- c(-0.75, -0.25, 0, 0.5, 1)
b <- cbind(0.25 * u, u)
D <- sapply(1:5, function(j)
  sqrt((d$x1 - b[j, 1])^2 + (d$x2 - b[j, 2])^2) * (2 * d$t - 1))
num <- function(x) lapply(as.data.frame(x), as.numeric)
quiet <- function(e) {
  r <- NULL
  invisible(capture.output(r <- suppressWarnings(e)))
  r
}
arguments <- function(cell, distance) {
  a <- list()
  for (k in names(cell)) {
    v <- unlist(cell[[k]])
    if (k == "cluster") a$cluster <- d$g
    else if (k == "fuzzy") a$fuzzy <- d$tk
    else if (k == "tangvec") a$tangvec <- matrix(v, 5, 2, byrow = TRUE)
    else if (k == "kink_unknown") a$kink.unknown <- v
    else if (k == "kink_position") a$kink.position <- v + 1
    else a[[k]] <- v
  }
  if (distance) c(list(d$y, D, b = b), a) else c(list(d$y, cbind(d$x1, d$x2), d$t, b), a)
}
cov_of <- function(cell) if (is.null(cell$fuzzy)) "main" else c("main", "itt", "fs")
fit <- function(cell, distance, ...) {
  a <- c(arguments(cell, distance), list(params.cov = cov_of(cell), ...))
  if (distance) a$cbands <- FALSE
  quiet(do.call(if (distance) rd2d.distance else rd2d, a))
}
out <- list(
  location = lapply(cells$location, function(cell) num(fit(cell, FALSE)$main)),
  distance = lapply(cells$distance, function(cell) num(fit(cell, TRUE)$main)),
  bw_location = lapply(cells$bw_location, function(cell)
    num(quiet(do.call(rdbw2d, arguments(cell, FALSE)))$bws)),
  bw_distance = lapply(cells$bw_distance, function(cell)
    num(quiet(do.call(rdbw2d.distance, arguments(cell, TRUE)))$bws))
)
# fitmethod = "separate" with fuzzy=: the standard errors of the ratio and of
# its two parts, with and without the bwcheck window
fuzzy <- function(...) {
  r <- fit(list(fuzzy = "tk", h = 0.3, vce = "hc0"), FALSE, ...)
  list(ratio = num(r$main), itt = num(r$itt), fs = num(r$fs))
}
out$fuzzy_window <- list(
  separate = fuzzy(fitmethod = "separate"),
  joint = fuzzy(fitmethod = "joint"),
  separate_nofloor = fuzzy(fitmethod = "separate", bwcheck = NULL)
)
out$meta <- list(R = R.version.string, rd2d = as.character(packageVersion("rd2d")))
write_json(out, file.path(fx, "opt27_rd_rd2d_lattice_R.json"), digits = I(17),
           auto_unbox = TRUE, na = "string")
