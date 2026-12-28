# Klein-Spady on klein_spady_heavy_tails.csv: regressors with heavy tails, where
# some rows lie more than 37 bandwidths from every other row and the gaussian
# kernel underflows.
#
#   Rscript _generate_klein_spady_heavy_tails.R   (in this directory)
#
# "search": npindexbw(method = "kleinspady", nmulti = 5) of np.
# "optim":  the leave-one-out likelihood written out in R, each row relative to
#           its largest weight so that nothing underflows, minimised by optim()
#           from four-digit starting values near the optimum of sp.single_index.
suppressMessages(library(np))
options(np.messages = FALSE)
d <- read.csv("klein_spady_heavy_tails.csv")
start <- list(
  lognormal = c(1.092, 1.479, 1.303),
  lognormal2 = c(1.96, 1.99, 0.517),
  cauchy = c(0.5589, -0.4487, 0.4964),
  cauchy2 = c(0.9682, -0.398, 0.1618),
  income = c(0.2687, -34.73, 2.662))
objective <- function(p, x, y) {
  v <- x$a + p[1] * x$b + p[2] * x$c
  l <- -0.5 * (outer(v, v, "-") / p[3])^2
  diag(l) <- -Inf
  k <- exp(l - apply(l, 1, max))
  g <- as.vector(k %*% y) / rowSums(k)
  -mean(log(pmax(ifelse(y > 0, g, 1 - g), 1e-12)))
}
out <- NULL
for (s in names(start)) {
  e <- d[d$sample == s, ]
  x <- e[, c("a", "b", "c")]
  set.seed(1)
  b <- npindexbw(xdat = x, ydat = e$p, method = "kleinspady", nmulti = 5)
  p <- start[[s]]
  for (r in 1:3) {
    o <- optim(rep(100, 3), function(q) objective(q * p / 100, x, e$p),
               control = list(reltol = 1e-15, maxit = 2000, parscale = rep(0.01, 3)))
    p <- o$par * p / 100
  }
  # the likelihood at the point where np ends, on the same formula
  at <- objective(c(b$beta[2:3], b$bw), x, e$p)
  out <- rbind(out, data.frame(sample = s, run = c("search", "optim"),
    b = c(b$beta[2], p[1]), c = c(b$beta[3], p[2]), h = c(b$bw, p[3]),
    value = c(b$fval, o$value), likelihood = c(at, o$value)))
}
out[3:7] <- lapply(out[3:7], function(z) trimws(formatC(z, digits = 15, format = "g")))
write.csv(out, "klein_spady_heavy_tails_R.csv", row.names = FALSE, quote = FALSE)
cat("np", format(packageVersion("np")), "\n")
