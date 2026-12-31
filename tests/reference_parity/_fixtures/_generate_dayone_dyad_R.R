# R side of dyadic_regression(vce="multiway"): the multiway decomposition put
# together from sandwich: for every node the variance clustered on its dyads
# (the others alone) with the HC1-type cluster factor, summed, less N - 1
# times HC1. From the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_dayone_dyad_R.R
library(sandwich)
fix <- "tests/reference_parity/_fixtures/"
out <- NULL
for (s in c("und", "dir")) {
  d <- read.csv(paste0(fix, "dayone_dyad_", s, ".csv"))
  m <- lm(y ~ x1 + x2, d)
  nodes <- sort(unique(c(d$i, d$j)))
  V <- -(length(nodes) - 1) * vcovHC(m, type = "HC1")
  for (v in nodes) {
    held <- d$i == v | d$j == v
    V <- V + vcovCL(m, cluster = ifelse(held, 0, seq_len(nrow(d))), type = "HC1")
  }
  out <- rbind(out, data.frame(key = paste0(s, ".", names(coef(m))),
    b = sprintf("%.17g", coef(m)), se = sprintf("%.17g", sqrt(diag(V)))))
}
write.csv(out, paste0(fix, "dayone_dyad_R.csv"), row.names = FALSE, quote = FALSE)
print(out); print(packageVersion("sandwich"))
