# z and two-sided p-value of kappa, standard error under kappa = 0.
# Run in this directory: Rscript _generate_kappa_null.R
# irr is used as a black box.
library(jsonlite)
d <- read.csv("parts_m1_misc.csv")
# irr takes 1 - pnorm(z), which is 0 for a large z, so the first 20 rows are
# run as well: their p-value is not in the far tail.
one <- function(w, rows = seq_len(nrow(d))) {
  k <- irr::kappa2(d[rows, c("rater_a", "rater_b")], weight = w)
  list(kappa = k$value, z = k$statistic, p = k$p.value)
}
out <- list(
  unweighted = one("unweighted"), linear = one("equal"),
  quadratic = one("squared"),
  unweighted20 = one("unweighted", 1:20), linear20 = one("equal", 1:20),
  quadratic20 = one("squared", 1:20),
  versions = list(R = as.character(getRversion()),
                  irr = as.character(packageVersion("irr")))
)
write_json(out, "kappa_null_R.json", digits = NA, auto_unbox = TRUE, pretty = TRUE)
