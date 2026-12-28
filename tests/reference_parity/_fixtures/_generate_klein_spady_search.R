# R np npindexbw(method = "kleinspady") on klein_spady_search.csv:
# twelve simulated samples on which the likelihood has many local maxima.
#
#   Rscript _generate_klein_spady_search.R   (in this directory)
#
# "search": the search of np itself, nmulti = 10 random restarts.
# "from":   one search of np from four-digit starting values near the optimum
#           sp.single_index reports, so that np prints its own value there
#           (samples 9 and 29: its first steps leave these narrow maxima).
# "optim":  the leave-one-out objective written out in R and minimised by
#           optim() from the same starting values.
suppressMessages(library(np))
options(np.messages = FALSE)
d <- read.csv("klein_spady_search.csv")
start <- matrix(c(
  0, 1.215, -0.8968, 0.2281,
  6, 0.4433, -0.3253, 0.05223,
  9, 0.3634, -10.21, 0.2691,
  10, 1.6, -0.6686, 0.1059,
  13, 0.4639, -0.01687, 0.2796,
  14, 0.5687, -0.3507, 0.04284,
  20, 1.079, -0.2567, 0.5223,
  21, 0.8646, -0.3819, 0.1391,
  25, 0.5952, 0.32, 0.1188,
  27, 1.664, -1.236, 0.394,
  28, 1.178, -0.6062, 0.07253,
  29, -0.03511, 0.114, 0.04066), ncol = 4, byrow = TRUE)
objective <- function(p, x, y) {
  v <- x$a + p[1] * x$b + p[2] * x$c
  k <- exp(-0.5 * (outer(v, v, "-") / p[3])^2)
  diag(k) <- 0
  g <- as.vector(k %*% y) / rowSums(k)
  -mean(log(pmax(ifelse(y > 0, g, 1 - g), 1e-12)))
}
out <- NULL
for (i in seq_len(nrow(start))) {
  e <- d[d$sample == start[i, 1], ]
  x <- e[, c("a", "b", "c")]
  set.seed(1)
  s <- npindexbw(xdat = x, ydat = e$p, method = "kleinspady", nmulti = 10,
                 optim.reltol = 1e-14, optim.abstol = 1e-14, optim.maxit = 5000)
  f <- npindexbw(xdat = x, ydat = e$p, method = "kleinspady", nmulti = 1,
                 bws = c(1, start[i, 2:4]), bandwidth.compute = TRUE,
                 optim.reltol = 1e-14, optim.abstol = 1e-14, optim.maxit = 5000)
  p <- start[i, 2:4]
  for (r in 1:3) {  # in units of the starting values, so that steps are small
    o <- optim(rep(100, 3), function(q) objective(q * p / 100, x, e$p),
               control = list(reltol = 1e-15, maxit = 2000, parscale = rep(0.01, 3)))
    p <- o$par * p / 100
  }
  v <- function(z) as.vector(c(z$beta[2:3], z$bw, z$fval))
  out <- rbind(out, data.frame(sample = start[i, 1], n = nrow(e),
    run = c("search", "from", "optim"),
    rbind(setNames(v(s), c("b", "c", "h", "value")),
          setNames(v(f), c("b", "c", "h", "value")),
          setNames(c(p, o$value), c("b", "c", "h", "value")))))
}
out[4:7] <- lapply(out[4:7], function(z) trimws(formatC(z, digits = 15, format = "g")))
write.csv(out, "klein_spady_search_R.csv", row.names = FALSE, quote = FALSE)
cat("np", format(packageVersion("np")), "\n")
