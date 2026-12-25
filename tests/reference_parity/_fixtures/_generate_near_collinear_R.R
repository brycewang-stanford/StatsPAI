# lm() on the designs of near_collinear.csv (R's default tol = 1e-7).
# Run: Rscript _generate_near_collinear_R.R   (from this folder)
library(jsonlite)
d <- read.csv("near_collinear.csv")
one <- function(k) {
  s <- summary(m <- lm(y ~ x + z + w, d[d$case == k, ]))$coefficients
  b <- coef(m)
  names(b)[1] <- rownames(s)[1] <- "Intercept"
  list(omitted = I(names(b)[is.na(b)]), coef = as.list(s[, 1]), se = as.list(s[, 2]))
}
cases <- unique(d$case)
res <- setNames(lapply(cases, one), cases)
res$meta <- list(version = R.version.string)
write_json(res, "near_collinear_R.json", digits = NA, auto_unbox = TRUE, pretty = TRUE)
