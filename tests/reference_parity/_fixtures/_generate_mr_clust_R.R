# R mrclust 0.1.0 (Foley, Mason, Kirk and Burgess; github.com/cnfoley/mrclust,
# GPL-3, run as a black box) on the three mr_clust_*.csv data sets
# (_generate_mr_clust_data.py).
#   cd tests/reference_parity/_fixtures && Rscript _generate_mr_clust_R.R
# (about 20 minutes; mrclust is installed in the R site library).
#
# mrclust fits a null component at zero, K substantive normal components and
# a junk component (a t-distribution with 4 df), from random k-means starts,
# for K = 0, 1, ... (at least 10, then until the BIC has risen five times in
# a row), and keeps the K with the smallest BIC.
#
# What is recorded, and why:
# * tol = 1e-12 (the default 1e-5 stops the EM about 1e-6 short of the
#   maximum in the log-likelihood); max_iter large enough never to bind.
# * every start's BIC, per K (`bic`): the BIC is printed at full precision.
# * the per-variant table of the selected K (`results$all` / `best`): mrclust
#   rounds the cluster means and the allocation probabilities to three
#   decimals.  The means are equivariant in scale (ratio estimates and their
#   SEs times c give cluster means times c, the junk scale times c, the same
#   allocations, and log-likelihoods lower by J log c), so each data set is
#   also run with c = 1e6: its three printed decimals are nine more digits
#   of the means. The allocation probabilities have no such device; they
#   are compared at the three decimals printed.
# * one run with junk_sd given (the paper's Eq. 8 value) on the paper data.
#
# The default junk scale.  mr_clust_em(junk_sd = NULL) does not use the
# paper's Eq. 8, |max - min| + 2 max(se): `probe_junk_sd` below recovers the
# scale from the BIC of the null + junk model (K = 0, a one-parameter fit)
# and shows it is max(theta) - min(theta) + theta_se[j], j = which.max(|theta|
# + theta_se), on all three data sets, and that moving a ratio estimate that
# is neither the largest nor the smallest, or the SE of a variant other than
# j, leaves it unchanged.
suppressMessages(library(mrclust))
SCALE <- 1e6

fit <- function(theta, theta_se, d, ...) {
  set.seed(20261222)
  suppressWarnings(mr_clust_em(theta, theta_se, d$bx, d$by, d$bxse, d$byse,
                               obs_names = paste0("s", seq_len(nrow(d))),
                               plot_results = NULL, tol = 1e-12, max_iter = 1e6,
                               ...))
}

tables <- function(r) {
  a <- as.data.frame(r$results$all)
  a <- a[order(as.integer(sub("s", "", a$observation)), a$cluster), ]
  b <- as.data.frame(r$results$best)
  b <- b[order(as.integer(sub("s", "", b$observation))), ]
  list(all = list(observation = a$observation, cluster = a$cluster,
                  cluster_class = as.character(a$cluster_class),
                  probability = a$probability, cluster_mean = a$cluster_mean),
       best = list(cluster_class = as.character(b$cluster_class),
                   probability = b$probability, cluster_mean = b$cluster_mean))
}

# BIC of the K = 0 model (null + junk) -> the junk scale it implies
k0_bic <- function(theta, theta_se, d) {
  set.seed(1)
  r <- suppressWarnings(mr_clust_em(theta, theta_se, d$bx, d$by, d$bxse, d$byse,
                                    obs_names = paste0("s", seq_len(nrow(d))),
                                    plot_results = NULL, tol = 1e-12,
                                    max_iter = 1e5, min_clust_search = 0,
                                    stop_bic_iter = 1))
  unlist(r$bic)[1]
}
ll0 <- function(psi, theta, theta_se) {
  f <- function(p) -sum(log(p * dnorm(theta, 0, theta_se) +
                              (1 - p) * dt(theta / psi, 4) / psi))
  -optimize(f, c(1e-12, 1 - 1e-12), tol = 1e-15)$objective
}
implied_scale <- function(theta, theta_se, d) {
  tgt <- (k0_bic(theta, theta_se, d) - log(length(theta))) / (-2)
  rule <- max(theta) - min(theta) + theta_se[which.max(abs(theta) + theta_se)]
  # the K = 0 log-likelihood has two roots in the scale; take the one next
  # to the rule's value
  uniroot(function(p) ll0(p, theta, theta_se) - tgt, rule * c(0.8, 1.25),
          tol = 1e-14)$root
}
probe_junk_sd <- function(theta, theta_se, d) {
  rule <- function(th, se) max(th) - min(th) + se[which.max(abs(th) + se)]
  o <- order(theta)
  mid <- o[length(o) %/% 2]
  j <- which.max(abs(theta) + theta_se)
  other <- setdiff(seq_along(theta), c(j, o[1], o[length(o)]))[1]
  th_mid <- theta; th_mid[mid] <- th_mid[mid] + 1e-3
  se_other <- theta_se; se_other[other] <- se_other[other] * 1.5
  se_j <- theta_se; se_j[j] <- se_j[j] * 1.5
  th_max <- theta; th_max[o[length(o)]] <- th_max[o[length(o)]] + 0.1
  cases <- list(base = list(theta, theta_se), move_middle = list(th_mid, theta_se),
                se_other = list(theta, se_other), se_jstar = list(theta, se_j),
                move_max = list(th_max, theta_se))
  lapply(cases, function(cs) list(implied = implied_scale(cs[[1]], cs[[2]], d),
                                  rule = rule(cs[[1]], cs[[2]])))
}

out <- list()
for (nm in c("mr_clust_data", "mr_clust_paper", "mr_clust_many")) {
  d <- read.csv(paste0(nm, ".csv"))
  theta <- d$by / d$bx
  theta_se <- d$byse / abs(d$bx)
  r1 <- fit(theta, theta_se, d)
  rc <- fit(SCALE * theta, SCALE * theta_se, d)
  out[[nm]] <- list(
    bic = unlist(r1$bic),
    tables = tables(r1),
    scaled = list(scale = SCALE, bic = unlist(rc$bic), tables = tables(rc)),
    junk_sd_probe = probe_junk_sd(theta, theta_se, d))
  cat(nm, "done\n")
}
d <- read.csv("mr_clust_paper.csv")
theta <- d$by / d$bx
theta_se <- d$byse / abs(d$bx)
eq8 <- abs(max(theta) - min(theta)) + 2 * max(theta_se)
r8 <- fit(SCALE * theta, SCALE * theta_se, d, junk_sd = SCALE * eq8)
out$paper_eq8 <- list(junk_sd = eq8, scale = SCALE, bic = unlist(r8$bic),
                      tables = tables(r8))

res <- list(meta = list(R = R.version.string,
                        mrclust = as.character(packageVersion("mrclust")),
                        call = "mr_clust_em(theta, theta_se, bx, by, bxse, byse, tol = 1e-12, max_iter = 1e6), set.seed(20261222)"),
            fits = out)
writeLines(jsonlite::toJSON(res, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           "mr_clust_R.json")
