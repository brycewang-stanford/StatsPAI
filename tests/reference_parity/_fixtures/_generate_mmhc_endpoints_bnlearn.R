# Reference for tests/reference_parity/test_mmhc_endpoint_bnlearn_parity.py.
#
# bnlearn (GPL, black box) on the 24 data sets of _generate_mmhc_data.py:
#   * its own hybrid searches, mmhc() and rsmax2(restrict = "si.hiton.pc",
#     maximize = "hc"): the BIC and the equivalence class (cpdag) of the
#     graph each ends at;
#   * score() and cpdag() of the graph sp.mmhc ends at on the same data
#     (arcs read from mmhc_endpoints.json), so that where the two searches
#     end at different graphs the comparison of their scores is made by
#     bnlearn's score function on both.
#
#   python tests/reference_parity/_fixtures/_generate_mmhc_data.py <dir>
#   python tests/reference_parity/_fixtures/_generate_mmhc_endpoints.py
#   Rscript tests/reference_parity/_fixtures/_generate_mmhc_endpoints_bnlearn.R <dir>
suppressMessages({library(bnlearn); library(jsonlite)})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0) here <- "."
a <- commandArgs(TRUE)[1]
ends <- fromJSON(file.path(here, "mmhc_endpoints.json"), simplifyVector = FALSE)
classes <- function(m) {
  x <- arcs(cpdag(m))
  und <- x[paste(x[, 2], x[, 1]) %in% paste(x[, 1], x[, 2]), , drop = FALSE]
  dir <- x[!(paste(x[, 2], x[, 1]) %in% paste(x[, 1], x[, 2])), , drop = FALSE]
  und <- und[und[, 1] < und[, 2], , drop = FALSE]
  rows <- function(z) lapply(seq_len(nrow(z)), function(i) unname(z[i, ]))
  list(directed = rows(dir), undirected = rows(und))
}
cases <- list()
for (f in sort(list.files(a, pattern = "^d[0-9]+\\.csv$"))) {
  name <- sub("\\.csv$", "", f)
  d <- read.csv(file.path(a, f), stringsAsFactors = TRUE)
  own <- list(mmpc = mmhc(d),
              hiton = rsmax2(d, restrict = "si.hiton.pc", maximize = "hc"))
  entry <- list()
  for (restrict in c("mmpc", "hiton")) {
    g <- empty.graph(names(d))
    arc <- do.call(rbind, lapply(ends[[name]][[restrict]], unlist))
    if (!is.null(arc)) arcs(g) <- arc
    entry[[restrict]] <- list(
      bnlearn_score = score(own[[restrict]], d),
      bnlearn_class = classes(own[[restrict]]),
      sp_arcs = ends[[name]][[restrict]],
      sp_graph_score = score(g, d),
      sp_graph_class = classes(g))
  }
  cases[[name]] <- entry
}
write_json(list(bnlearn = as.character(packageVersion("bnlearn")),
                R = R.version.string, cases = cases),
           file.path(here, "mmhc_endpoints_bnlearn_R.json"),
           digits = NA, auto_unbox = TRUE)
