# Local approximate Gaussian process predictions of laGP::aGP.
# Run from this directory: Rscript _generate_local_gp_R.R
suppressPackageStartupMessages({library(laGP); library(jsonlite)})
set.seed(1)
n <- 400
d <- data.frame(a = runif(n), b = runif(n))
d$y <- sin(6 * d$a) + d$b^2 + rnorm(n) * 0.1
write.csv(d, "local_gp_R_data.csv", row.names = FALSE)
d <- read.csv("local_gp_R_data.csv")
X <- as.matrix(d[, c("a", "b")])
new <- data.frame(a = c(.1, .5, .93, .3), b = c(.2, .55, .9, .8))
take <- function(method, g, end = 50) {
  o <- aGP(X, d$y, as.matrix(new), method = method, g = g, end = end, verb = 0)
  list(method = method, end = end, mean = o$mean, var = o$var, d = o$mle$d,
       g = if (is.null(o$mle$g)) rep(1e-4, 4) else o$mle$g,
       design = lapply(1:4, function(i) sort(o$Xi[i, ])))
}
dp <- darg(NULL, X)
gp <- garg(list(mle = TRUE), d$y)
out <- list(
  versions = list(R = as.character(getRversion()),
                  laGP = as.character(packageVersion("laGP"))),
  new = new,
  lengthscale = dp[c("start", "min", "max", "ab")],
  nugget = gp[c("start", "min", "max", "ab")],
  alc = take("alc", 1e-4),
  nn = take("nn", 1e-4),
  alc_nugget = take("alc", list(mle = TRUE)),
  nn_nugget = take("nn", list(mle = TRUE), 80))
write_json(out, "local_gp_R.json", digits = NA, auto_unbox = TRUE, pretty = FALSE)
