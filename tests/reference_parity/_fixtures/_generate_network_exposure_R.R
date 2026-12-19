# Reference for tests/reference_parity/test_network_exposure_r_parity.py.
#
# interference 0.1.0 (Aronow, Samii, Zonszein and others; MIT; GitHub
# szonszein/interference, commit c3fc7b3), run as a black box:
#   * make_exposure_map_AS(adj, z, hop = 1): the four exposure cells
#     (dir_ind1, isol_dir, ind1, no);
#   * estimates(): Horvitz-Thompson and Hajek totals of each cell and the
#     effects of each cell against "no".
#
# The package's make_exposure_prob() estimates exposure probabilities from
# sampled assignments with additive smoothing ((count + 1) / (R + 1)), so
# its probabilities are never exact. Here the Bernoulli(p) randomisation
# distribution is enumerated in full (2^14 assignments, each with its
# probability), the exposure indicator of every unit under every assignment
# comes from make_exposure_map_AS, and the marginal and joint exposure
# probabilities passed to estimates() are the exact weighted cross-products.
# The package's variance estimates are recorded for the record; StatsPAI
# reports a different (dependency-graph) variance estimator.
#
#   R_LIBS=<private lib> Rscript tests/reference_parity/_fixtures/_generate_network_exposure_R.R
suppressMessages({library(interference); library(jsonlite)})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0) here <- "."
nodes <- read.csv(file.path(here, "network_exposure_nodes.csv"))
ed <- read.csv(file.path(here, "network_exposure_edges.csv"))
N <- nrow(nodes)
A <- matrix(0, N, N)
for (i in seq_len(nrow(ed))) { A[ed$from[i], ed$to[i]] <- 1; A[ed$to[i], ed$from[i]] <- 1 }
allz <- as.matrix(expand.grid(rep(list(0:1), N)))
conds <- c("dir_ind1", "isol_dir", "ind1", "no")
I <- lapply(conds, function(k) matrix(0, N, nrow(allz)))
names(I) <- conds
for (r in seq_len(nrow(allz))) {
  m <- make_exposure_map_AS(A, allz[r, ], hop = 1)
  for (k in conds) I[[k]][, r] <- m[, k]
}
cases <- list()
for (p in c(0.5, 0.3)) {
  w <- p^rowSums(allz) * (1 - p)^(N - rowSums(allz))
  kk <- list(); kl <- list()
  for (k in conds) {
    kk[[paste(k, k, sep = ",")]] <- (I[[k]] * rep(w, each = N)) %*% t(I[[k]])
    for (l in setdiff(conds, k)) {
      m <- (I[[k]] * rep(w, each = N)) %*% t(I[[l]])
      diag(m) <- 0
      kl[[paste(k, l, sep = ",")]] <- m
    }
  }
  prob <- list(I_exposure = I, prob_exposure_k_k = kk, prob_exposure_k_l = kl)
  for (zc in c("z1", "z2", "z3")) {
    obs <- make_exposure_map_AS(A, nodes[[zc]], hop = 1)
    est <- estimates(obs, nodes$y, prob, n_var_permutations = 10,
                     control_condition = "no")
    cases[[length(cases) + 1]] <- list(
      z = zc, p = p, n = N,
      exposure = conds[apply(obs[, conds], 1, which.max)],
      prob = lapply(kk, diag),
      yT_ht = as.list(est$yT_ht), yT_h = as.list(est$yT_h),
      tau_ht = as.list(est$tau_ht), tau_h = as.list(est$tau_h),
      var_tau_ht = as.list(est$var_tau_ht), var_tau_h = as.list(est$var_tau_h))
  }
}
write_json(list(R = R.version.string,
                interference = as.character(packageVersion("interference")),
                interference_sha = packageDescription("interference")$RemoteSha,
                cases = cases),
           file.path(here, "network_exposure_R.json"),
           digits = NA, auto_unbox = TRUE)
