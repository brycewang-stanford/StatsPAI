# MAP topic model of maptpx::topics.
# Run from this directory: Rscript _generate_topics_R.R
suppressPackageStartupMessages({library(maptpx); library(jsonlite)})
set.seed(3)
n <- 60; p <- 25; K <- 3
rdir <- function(a) { g <- rgamma(length(a), a); g / sum(g) }
theta <- t(sapply(1:K, function(k) rdir(rep(0.3, p))))
omega <- t(sapply(1:n, function(i) rdir(rep(0.4, K))))
X <- t(sapply(1:n, function(i) rmultinom(1, 60 + i, omega[i, ] %*% theta)))
colnames(X) <- sprintf("w%02d", 1:p)
write.csv(X, "topics_R_data.csv", row.names = FALSE)
take <- function(K, shape = NULL) {
  o <- topics(X, K = K, shape = shape, tol = 1e-10, tmax = 1e5, bf = TRUE, verb = 0)
  list(theta = unname(o$theta), omega = unname(o$omega),
       dispersion = o$D["dispersion", 1], df = o$D["df", 1])
}
out <- list(versions = list(R = as.character(getRversion()),
                            maptpx = as.character(packageVersion("maptpx"))),
            k3 = take(3), k2 = take(2), k3_shape = take(3, 0.1))
write_json(out, "topics_R.json", digits = NA, auto_unbox = TRUE)
