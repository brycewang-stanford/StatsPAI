# Ridge-augmented SC, prediction intervals and the interactive fixed effects estimator in R.
# Usage: Rscript run_extra_R.R <data> <R library>
a <- commandArgs(TRUE); if (length(a) > 1) .libPaths(c(a[2], .libPaths()))
suppressPackageStartupMessages({library(augsynth); library(gsynth); library(scpi)})
v <- function(p) as.character(packageVersion(p))
d <- read.csv(file.path(a[1], "smoking.csv"))
one <- function(label, form, ...) {
  m <- suppressWarnings(augsynth(form, state, year, d, t_int = 1989, progfunc = "Ridge", scm = TRUE, ...))
  g <- predict(m, att = TRUE); g <- g[as.integer(names(g)) >= 1989]
  cat(sprintf("ASCM augsynth %s | %s | lambda %.6f | ATT %.6f | sum of |negative weights| %.4f\n", v("augsynth"), label, m$lambda, mean(g),
              sum(abs(pmin(m$weights, 0)))))
  invisible(m)
}
m <- one("lambda by CV", cigsale ~ treated); one("lambda = 100", cigsale ~ treated, lambda = 100); one("lambda = 1000", cigsale ~ treated, lambda = 1000)
one("lambda = 1000, unit intercept", cigsale ~ treated, lambda = 1000, fixedeff = TRUE)
one("lambda = 1000, four covariates", cigsale ~ treated | lnincome + retprice + age15to24 + beer, lambda = 1000)

g <- read.csv(file.path(a[1], "germany.csv"))
q <- scdata(g, id.var = "country", time.var = "year", outcome.var = "gdp", period.pre = 1960:1990, period.post = 1991:2003,
            unit.tr = "West Germany", unit.co = setdiff(unique(g$country), "West Germany"), verbose = FALSE)
for (i in 1:3) {
  set.seed(i); r <- suppressWarnings(scpi(q, w.constr = list(name = "simplex"), e.method = "gaussian", sims = 1000, cores = 1, verbose = FALSE))
  y <- as.numeric(q$Y.post); b <- r$inference.results$CI.all.gaussian; n <- nrow(b); e <- as.numeric(r$inference.results$e.var)
  cat(sprintf("PI scpi %s | seed %d | effect 1991 [%.4f, %.4f] | effect 2003 [%.4f, %.4f] | mean width %.4f | rho %.6f, donors with weight above 1e-6 %d, Norway %.1e | out-of-sample variance 1991 %.5g, 1995 %.5g, 2001 %.5g, 2003 %.5g\n", v("scpi"), i,
              y[1] - b[1, 2], y[1] - b[1, 1], y[n] - b[n, 2], y[n] - b[n, 1], mean(b[, 2] - b[, 1]), r$inference.results$rho, sum(r$est.results$w > 1e-6),
              r$est.results$w[grep("Norway", names(r$est.results$w))], e[1], e[5], e[11], e[13]))
}
for (r in c(1, 2, 3)) {
  f <- gsynth(cigsale ~ treated, data = d, index = c("state", "year"), force = "two-way", CV = FALSE, r = r, se = FALSE, tol = 1e-10)
  cat(sprintf("FACTOR gsynth %s (fect %s) | r = %d, two-way | ATT %.6f\n", v("gsynth"), v("fect"), r, f$att.avg))
}
f <- gsynth(cigsale ~ treated, data = d, index = c("state", "year"), force = "two-way", CV = TRUE, r = c(0, 5), se = FALSE, tol = 1e-10)
cat(sprintf("FACTOR gsynth %s | r by cross-validation = %d, two-way | ATT %.6f\n", v("gsynth"), as.integer(f$r.cv), f$att.avg))
