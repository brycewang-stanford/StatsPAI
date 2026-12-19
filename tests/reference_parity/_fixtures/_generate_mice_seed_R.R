# R mice 3.19.0 (van Buuren and Groothuis-Oudshoorn; GPL, run as a black
# box) side of the seed-replication study of sp.mice on misc_sens_mi.csv
# (200 rows; y missing in 18, x2 in 38).
#   cd tests/reference_parity/_fixtures && Rscript _generate_mice_seed_R.R
# For each of 150 well-separated seeds (1000 + 100000 k) and each method
# (norm, pmm): m = 5 imputations after 10 iterations, then lm(y ~ x1 + x2 +
# x3) pooled by Rubin's rules. Writes the pooled coefficients and their
# pooled standard errors per seed.
suppressMessages(library(mice))
d <- read.csv("misc_sens_mi.csv")
seeds <- 1000 + 100000 * (0:149)
run <- function(method) {
  out <- lapply(seeds, function(s) {
    imp <- mice(d, m = 5, maxit = 10, method = c(method, "", method, ""),
                seed = s, printFlag = FALSE)
    p <- summary(pool(with(imp, lm(y ~ x1 + x2 + x3))))
    list(est = p$estimate, se = p$std.error)
  })
  list(est = t(sapply(out, function(o) o$est)), se = t(sapply(out, function(o) o$se)))
}
res <- list(meta = list(R = R.version.string, mice = as.character(packageVersion("mice")),
                        m = 5, maxit = 10, terms = c("(Intercept)", "x1", "x2", "x3")),
            seeds = seeds, norm = run("norm"), pmm = run("pmm"))
writeLines(jsonlite::toJSON(res, digits = I(17), auto_unbox = TRUE), "mice_seed_R.json")
