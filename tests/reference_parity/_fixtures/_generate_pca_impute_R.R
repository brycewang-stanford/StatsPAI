# Matrix completion of softImpute on USArrests with every tenth cell removed.
# Run from this directory: Rscript _generate_pca_impute_R.R
suppressPackageStartupMessages({library(softImpute); library(jsonlite)})
set.seed(5)
X <- as.matrix(USArrests)
hole <- X
hole[sample(length(X), 20)] <- NA
Z <- scale(hole)  # means and standard deviations of the observed cells
write.csv(hole, "pca_impute_R_data.csv", row.names = FALSE, na = "")
take <- function(rank, lambda) {
  f <- softImpute(Z, rank.max = rank, lambda = lambda, type = "svd",
                  thresh = 0, maxit = 5000)
  full <- complete(Z, f)
  back <- sweep(sweep(full, 2, attr(Z, "scaled:scale"), "*"), 2,
                attr(Z, "scaled:center"), "+")
  list(completed = unname(back), d = f$d)
}
out <- list(versions = list(R = as.character(getRversion()),
                            softImpute = as.character(packageVersion("softImpute"))),
            rank1 = take(1, 0), rank2 = take(2, 0), soft = take(3, 1.5))
write_json(out, "pca_impute_R.json", digits = NA, auto_unbox = TRUE)
