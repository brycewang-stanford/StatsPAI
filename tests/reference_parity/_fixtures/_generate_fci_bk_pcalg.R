# ---------------------------------------------------------------------------
# Reference PAGs for tests/reference_parity/test_fci_bk_pcalg_parity.py
#
# (a) Categorical tests. pcalg::fci() on the 8 data sets of
#     fci_discrete_data.csv with an indepTest that returns
#     bnlearn::ci.test(test = "x2-adf") (Pearson chi-square) or
#     "mi-adf" (G test) p-values: the statistic sp.pc_algorithm and sp.fci
#     use for ci_test = 'chi-square' / 'g-test'. Conditioning sets are
#     capped at two variables (m.max = 2, sp.fci's max_cond_size=2): with
#     larger sets the strata get so thin that bnlearn's adf tests fall back
#     to "independent" (fewer than 5 observations per parameter), a rule
#     sp's categorical test does not have.
# (b) Background knowledge. pcalg::fci() with the Gaussian test on the 12
#     data sets of fci_latent_data.csv, once with fixedGaps (sp.fci's
#     forbidden=) and once with fixedEdges (the adjacency part of
#     sp.fci's required=). Pairs: forbidden v0 - v1, required v2 - v3.
#
# A PAG is stored row by row as pcalg's amat: entry [i, j] is the mark at
# the j end of the edge between i and j (0 none, 1 circle, 2 arrowhead,
# 3 tail).
#
# Requires: pcalg (2.7-12), bnlearn (5.2.1), jsonlite.
# Run:      Rscript tests/reference_parity/_fixtures/_generate_fci_bk_pcalg.R
#           (from the repository root)
# ---------------------------------------------------------------------------
suppressMessages({
  library(pcalg); library(bnlearn); library(jsonlite)
})
here <- "tests/reference_parity/_fixtures"
alphas <- c(0.01, 0.05, 0.2)

bn_test <- function(kind) {
  function(x, y, S, suffStat) {
    d <- suffStat$d
    nm <- colnames(d)
    if (length(S)) {
      ci.test(nm[x], nm[y], nm[S], data = d, test = kind)$p.value
    } else {
      ci.test(nm[x], nm[y], data = d, test = kind)$p.value
    }
  }
}

disc <- read.csv(file.path(here, "fci_discrete_data.csv"))
discrete <- list()
for (id in sort(unique(disc$case))) {
  d <- disc[disc$case == id, -1]
  d[] <- lapply(d, factor)
  alpha <- alphas[id %% 3 + 1]
  for (kind in c("x2-adf", "mi-adf")) {
    f <- fci(list(d = d), indepTest = bn_test(kind), alpha = alpha,
             labels = colnames(d), m.max = 2)
    discrete[[length(discrete) + 1]] <- list(
      case = id, test = kind, p = ncol(d), n = nrow(d), alpha = alpha,
      fci = as.integer(t(f@amat)))
  }
}

lat <- read.csv(file.path(here, "fci_latent_data.csv"))
bk <- list()
for (id in sort(unique(lat$case))) {
  d <- lat[lat$case == id, -1]
  d <- d[, colSums(is.na(d)) == 0, drop = FALSE]
  p <- ncol(d)
  alpha <- alphas[id %% 3 + 1]
  ss <- list(C = cor(d), n = nrow(d))
  gaps <- matrix(FALSE, p, p); gaps[1, 2] <- gaps[2, 1] <- TRUE
  keep <- matrix(FALSE, p, p); keep[3, 4] <- keep[4, 3] <- TRUE
  fg <- fci(ss, indepTest = gaussCItest, alpha = alpha, labels = colnames(d),
            fixedGaps = gaps)
  fe <- fci(ss, indepTest = gaussCItest, alpha = alpha, labels = colnames(d),
            fixedEdges = keep)
  bk[[length(bk) + 1]] <- list(
    case = id, p = p, n = nrow(d), alpha = alpha,
    fixed_gaps = as.integer(t(fg@amat)),
    fixed_edges = as.integer(t(fe@amat)))
}

write_json(
  list(pcalg = as.character(packageVersion("pcalg")),
       bnlearn = as.character(packageVersion("bnlearn")),
       R = R.version.string, discrete = discrete, background = bk),
  file.path(here, "fci_bk_pcalg_R.json"), auto_unbox = TRUE)
