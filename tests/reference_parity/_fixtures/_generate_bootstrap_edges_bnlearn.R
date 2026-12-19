# Reference for tests/reference_parity/test_bootstrap_edges_bnlearn_parity.py.
#
# bnlearn is GPL: black box only.
#
# 1. The counting rule. bnlearn::custom.strength(networks, nodes,
#    cpdag = FALSE) on the fixed lists of partially directed graphs in
#    bootstrap_edges_graphs.json: `strength` (share of graphs in which the
#    two nodes are adjacent) and `direction` (share of those in which the arc
#    runs from -> to, an undirected edge counting one half each way).
# 2. The whole procedure on identical resamples. bnlearn::boot.strength
#    draws its resamples from R's generator, which numpy cannot reproduce,
#    so the resamples are read from bootstrap_edges_resamples.json (the
#    rows sp.bootstrap_edges draws for that seed). Each is fitted with
#    bnlearn::hc (score "bic-g" / "bic") and with bnlearn::mmhc, and the
#    fitted networks are passed to custom.strength(cpdag = TRUE), which is
#    what boot.strength does with its own resamples. Recorded besides: the
#    BIC of every fitted network, so the test can tell on which resamples
#    the two greedy searches end at the same score.
#
#   Rscript tests/reference_parity/_fixtures/_generate_bootstrap_edges_bnlearn.R
suppressMessages({library(bnlearn); library(jsonlite)})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0) here <- "."

table_of <- function(s) lapply(seq_len(nrow(s)), function(i)
  list(from = s$from[i], to = s$to[i], strength = s$strength[i],
       direction = s$direction[i]))

lists <- fromJSON(file.path(here, "bootstrap_edges_graphs.json"),
                  simplifyVector = FALSE)
counting <- list()
for (name in names(lists)) {
  nodes <- unlist(lists[[name]]$nodes)
  nets <- lapply(lists[[name]]$graphs, function(g) {
    e <- empty.graph(nodes)
    a <- do.call(rbind, lapply(g$arcs, unlist))
    u <- do.call(rbind, lapply(g$undirected, unlist))
    if (!is.null(u)) a <- rbind(a, u, u[, 2:1, drop = FALSE])
    if (!is.null(a)) arcs(e, check.cycles = FALSE, check.illegal = FALSE) <- a
    e
  })
  counting[[name]] <- table_of(custom.strength(nets, nodes = nodes, cpdag = FALSE))
}

res <- fromJSON(file.path(here, "bootstrap_edges_resamples.json"),
                simplifyVector = FALSE)
procedure <- list()
for (name in c("gaussian", "discrete")) {
  d <- read.csv(file.path(here, paste0("bootstrap_edges_", name, ".csv")),
                stringsAsFactors = TRUE)
  for (algo in c("hc", "mmhc")) {
    nets <- list(); scores <- c()
    for (idx in res[[name]]$index) {
      s <- d[unlist(idx) + 1, , drop = FALSE]
      rownames(s) <- NULL
      m <- suppressWarnings(if (algo == "hc") hc(s) else mmhc(s))
      nets[[length(nets) + 1]] <- m
      scores <- c(scores, score(m, s))
    }
    procedure[[paste(name, algo, sep = "_")]] <- list(
      seed = res[[name]]$seed, n_boot = res[[name]]$n_boot,
      scores = scores,
      strength = table_of(custom.strength(nets, nodes = names(d), cpdag = TRUE)))
  }
}
write_json(list(R = R.version.string,
                bnlearn = as.character(packageVersion("bnlearn")),
                counting = counting, procedure = procedure),
           file.path(here, "bootstrap_edges_bnlearn_R.json"),
           digits = NA, auto_unbox = TRUE)
