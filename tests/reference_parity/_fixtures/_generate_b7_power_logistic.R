# Reference values of tests/reference_parity/test_power_logistic_parity.py
# R 4.5.2, WebPower 0.9.5 (wp.logistic). family= and alternative= are always
# given: their defaults fail in R >= 4.2 (condition of length > 1).
#     Rscript _generate_b7_power_logistic.R > b7_power_logistic.csv
.libPaths(c(path.expand("~/.cache/statspai-refs/Rlib"), .libPaths()))
suppressMessages(library(WebPower))
cat("family,par1,par2,alternative,alpha,p0,p1,n,power,solved\n")
q <- function(family, par, p0, p1, n = NULL, power = NULL, alpha = .05,
              alternative = "two.sided") {
  r <- wp.logistic(n = n, p0 = p0, p1 = p1, alpha = alpha, power = power,
                   alternative = alternative, family = family, parameter = par)
  cat(family, par[1], if (length(par) > 1) par[2] else "", alternative, alpha, p0, p1,
      sprintf("%.15g", r$n), sprintf("%.15g", r$power),
      if (is.null(n)) "n" else "power", sep = ",")
  cat("\n")
}
fam <- list(list("Bernoulli", .5), list("Bernoulli", .3), list("exponential", 2),
            list("lognormal", c(.2, .5)), list("normal", c(0, 1)),
            list("normal", c(1, 2)), list("Poisson", 1.5), list("uniform", c(-1, 2)))
for (f in fam) {
  for (a in c("two.sided", "less")) q(f[[1]], f[[2]], .3, .2, n = 150, alternative = a)
  q(f[[1]], f[[2]], .15, .3, n = 120, alternative = "greater", alpha = .01)
  try(q(f[[1]], f[[2]], .15, .25, power = .8))
}
q("normal", c(0, 1), .15, .1, n = 200)
q("Bernoulli", .5, .2, .2, n = 80)
