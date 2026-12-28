# Two-way clustering when the variance of the only coefficient is negative.
# fixest 0.14.0, sandwich 3.1-1. Run in this directory.
suppressMessages({library(fixest); library(sandwich)})
d <- read.csv("twoway_negative_variance.csv")
rows <- list()
add <- function(cmd, case, b, se, v = NA)
  rows[[length(rows) + 1]] <<- data.frame(cmd = cmd, case = case, b = b, se = se, v = v)
for (k in c("a", "b", "c")) {
  s <- d[d$case == k, ]
  take <- function(cmd, m) {
    ct <- coeftable(m); add(cmd, k, ct[1, 1], ct[1, 2])
  }
  take("feols", feols(y ~ x | g, s, vcov = ~ g + t))
  take("feols_iv", feols(y ~ 1 | g | x ~ z, s, vcov = ~ g + t))
  take("fepois", fepois(c ~ x | g, s, vcov = ~ g + t, glm.tol = 1e-12, fixef.tol = 1e-10))
  o <- lm(y ~ x - 1, s)
  v <- vcovCL(o, cluster = ~ g + t)[1, 1]
  add("sandwich", k, coef(o)[[1]], if (v > 0) sqrt(v) else NA, v)
}
out <- do.call(rbind, rows)
for (j in c("b", "se", "v")) out[[j]] <- trimws(formatC(out[[j]], digits = 17, format = "g"))
write.csv(out, "twoway_negative_variance_R.csv", row.names = FALSE, quote = FALSE)
cat("fixest", format(packageVersion("fixest")), "sandwich", format(packageVersion("sandwich")), "\n")
