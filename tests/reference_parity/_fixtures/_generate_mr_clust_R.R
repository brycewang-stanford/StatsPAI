# R mrclust 0.1.0 (Foley, Mason, Kirk and Burgess; github.com/cnfoley/mrclust,
# GPL-3, run as a black box) on mr_clust_data.csv.
#   cd tests/reference_parity/_fixtures && Rscript _generate_mr_clust_R.R
# mrclust fits a mixture with a null component, a "junk" component
# (generalised t) and K substantive clusters; it reports the cluster of each
# variant and the cluster means, rounded to three decimals. Three seeds are
# run to record that only the labels depend on the seed on these data.
suppressMessages(library(mrclust))
d <- read.csv("mr_clust_data.csv")
theta <- d$by / d$bx
theta_se <- d$byse / abs(d$bx)
runs <- lapply(c(1, 1001, 2001), function(s) {
  set.seed(s)
  r <- suppressWarnings(mr_clust_em(theta, theta_se, d$bx, d$by, d$bxse, d$byse,
                                    obs_names = paste0("s", seq_len(nrow(d)))))
  b <- as.data.frame(r$results$best)
  b <- b[order(as.integer(sub("s", "", b$observation))), ]
  list(seed = s, cluster_class = as.character(b$cluster_class),
       cluster_mean = b$cluster_mean, probability = b$probability)
})
# cluster labels are arbitrary and do switch between seeds; the partition
# and the cluster means do not
same <- (identical(runs[[1]]$cluster_mean, runs[[2]]$cluster_mean) &&
         identical(runs[[1]]$cluster_mean, runs[[3]]$cluster_mean))
stopifnot(same)
res <- list(meta = list(R = R.version.string,
                        mrclust = as.character(packageVersion("mrclust")),
                        seeds_identical_up_to_labels = same),
            runs = runs)
writeLines(jsonlite::toJSON(res, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           "mr_clust_R.json")
