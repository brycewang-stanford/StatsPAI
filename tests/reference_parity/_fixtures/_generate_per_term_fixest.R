# Two-way clustering with each term scaled by its own G/(G - 1), on data
# where the variance has a negative eigenvalue. fixest repairs the variance
# of the slopes in the units of the data.
# Run in this directory: Rscript _generate_per_term_fixest.R
library(fixest)
setFixest_nthreads(1)
d <- read.csv("absorb_ols_data.csv")
s <- ssc(K.fixef = "nonnested", G.df = "conventional")
out <- NULL
for (w in 0:1) {
  a <- list(y ~ x1 + x2 | firm + year, d, fixef.rm = "singleton",
            fixef.tol = 1e-11)
  if (w == 1) a$weights <- ~w
  m <- do.call(feols, a)
  se <- sqrt(diag(vcov(m, cluster = ~ firm + year, ssc = s)))
  out <- rbind(out, data.frame(weighted = w, term = names(se),
                               se = sprintf("%.17g", se)))
}
write.csv(out, "per_term_fixest_R.csv", row.names = FALSE, quote = FALSE)
