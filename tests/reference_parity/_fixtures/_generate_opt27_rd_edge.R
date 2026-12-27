# rdrandinf() of R rdlocrand 2.0 when units lie exactly on the ends of the
# window and the kernel gives them no weight.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_rd_edge.R
# opt27_rd_rd2d_lattice.csv: x1 on multiples of 1/64, window -0.5 to 0.75.
# Every call is made twice, with the units at the two ends and without them.
suppressMessages({
  library(rdlocrand)
  library(jsonlite)
})
fx <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fx, "opt27_rd_rd2d_lattice.csv"))
ends <- d$x1 == -0.5 | d$x1 == 0.75
run <- function(s, p, kernel) {
  invisible(capture.output(r <- suppressWarnings(
    rdrandinf(s$y, s$x1, wl = -0.5, wr = 0.75, p = p, kernel = kernel, reps = 5, seed = 1))))
  list(stat = unname(r$obs.stat), pvalue = unname(r$asy.pvalue))
}
cells <- list()
for (kernel in c("triangular", "epan")) for (p in 1:2) {
  cells[[length(cells) + 1]] <- list(kernel = kernel, p = p,
    with_ends = run(d, p, kernel), without_ends = run(d[!ends, ], p, kernel))
}
out <- list(n_ends = sum(ends), cells = cells,
            meta = list(R = R.version.string,
                        rdlocrand = as.character(packageVersion("rdlocrand")),
                        sandwich = as.character(packageVersion("sandwich"))))
write_json(out, file.path(fx, "opt27_rd_edge_R.json"), digits = I(17), auto_unbox = TRUE)
