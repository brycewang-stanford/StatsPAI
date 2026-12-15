# plm::pggls on an unbalanced panel. Run in this folder:
#   Rscript _generate_pggls_unbalanced_R.R   -> pggls_unbalanced_R.json
suppressMessages({library(plm); library(jsonlite)})
d <- read.csv("panel_ec_data.csv")
out <- list(versions = list(R = R.version.string, plm = as.character(packageVersion("plm"))))
for (s in c("balanced", "unbalanced", "holes")) {
  q <- switch(s, balanced = d, unbalanced = d[d$keep == 1, ], holes = d[d$holes == 1, ])
  for (m in c("pooling", "within", "fd")) {
    r <- pggls(y ~ x1 + x2, q, index = c("id", "t"), model = m)
    out[[s]][[m]] <- list(coef = unname(coef(r)), se = unname(sqrt(diag(vcov(r)))),
                          sigma_eigen_min = min(eigen(as.matrix(r$sigma))$values))
  }
}
write_json(out, "pggls_unbalanced_R.json", auto_unbox = TRUE, digits = NA, pretty = TRUE)
