# DOS2 (Rosenbaum): cohere, crosscut; sensitivitymult: planScheffe.
#   Rscript _generate_coherent_crosscut.R   (in this folder)
suppressMessages({library(DOS2); library(jsonlite)})
set.seed(4); n <- 70
pair <- rep(1:n, each = 2); z <- rep(c(1, 0), n); b <- rnorm(n)[pair]
d <- data.frame(pair, z, y1 = round(b + .5 * z + rnorm(2 * n), 1),
                y2 = round(b + .4 * z + rnorm(2 * n), 1),
                y3 = round(rnorm(2 * n) + .2 * z, 2))
write.csv(d, "coherent_pairs_data.csv", row.names = FALSE)
Y <- as.matrix(d[, 3:5])
f <- function(...) as.numeric(unlist(cohere(Y, z, pair, ...)[1:2]))
x <- round(rexp(90, .1)); y <- round(.05 * x + rnorm(90), 1)
write.csv(data.frame(x, y), "crosscut_data.csv", row.names = FALSE)
g <- function(...) { r <- crosscut(x, y, ...)
  list(quantiles = as.numeric(r$quantiles), table = unname(unclass(r$table)),
       output = as.numeric(unlist(r$output))) }
ps <- function(...) as.numeric(sensitivitymult::planScheffe(...)$critical)
out <- list(
  cohere = list(plain = f(apriori = TRUE), g14 = f(gamma = 1.4, apriori = TRUE),
    weights = f(gamma = 1.4, w = c(1, -1, 2), apriori = TRUE),
    scheffe = f(gamma = 1.4, w = c(1, 2, 0), Scheffe = TRUE),
    u868 = f(gamma = 1.4, m = 8, m1 = 6, m2 = 8, exact = FALSE, apriori = TRUE),
    u868_exact = f(gamma = 1.4, m = 8, m1 = 6, m2 = 8, exact = TRUE, apriori = TRUE)),
  planScheffe = list(k2 = ps(2), k3 = ps(3, .1), k5 = ps(5, .01)),
  crosscut = list(plain = g(), third = g(ct = 1 / 3, gamma = 1.5),
                  ls = g(ct = .2, gamma = 1.5, LS = TRUE)),
  versions = list(R = R.version.string, DOS2 = format(packageVersion("DOS2")),
    sensitivity2x2xk = format(packageVersion("sensitivity2x2xk")),
    sensitivitymult = format(packageVersion("sensitivitymult"))))
writeLines(toJSON(out, digits = 15, auto_unbox = TRUE, pretty = TRUE),
           "coherent_crosscut_R.json")
