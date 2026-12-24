# Reference numbers for sp.rd_optimized from optrdd (Imbens and Wager's own
# implementation), used as a black box.
#   remotes::install_github("swager/optrdd"); install.packages(c("quadprog", "jsonlite"))
suppressWarnings(suppressMessages(library(optrdd)))
d <- read.csv("rd_optimized_data.csv")
fit <- function(design, M, sigma.sq) {
  s <- d[d$design == design, ]
  r <- suppressWarnings(optrdd(X = s$x, Y = s$y, W = as.numeric(s$x >= 0),
    max.second.derivative = M, estimation.point = 0, sigma.sq = sigma.sq,
    optimizer = "quadprog", verbose = FALSE))
  list(M = M, sigma_sq = sigma.sq, tau_hat = r$tau.hat,
       tau_plusminus = r$tau.plusminus, max_bias = r$max.bias,
       sampling_se = r$sampling.se, gamma = as.numeric(r$gamma))
}
# optrdd's own discretisation on bins aligned with the discrete support
# (spacing 1/8): the programme it solves can then be written down exactly.
aligned <- lapply(c(1, 2, 4, 8), function(k) {
  s <- d[d$design == "discrete", ]
  r <- suppressWarnings(optrdd(X = s$x, Y = s$y, W = as.numeric(s$x >= 0),
    max.second.derivative = 2, estimation.point = 0, sigma.sq = 0.25,
    bin.width = 0.125 / k, use.spline = FALSE,
    optimizer = "quadprog", verbose = FALSE))
  list(per_gap = k, tau_hat = r$tau.hat, max_bias = r$max.bias,
       gamma = as.numeric(r$gamma))
})
out <- list(
  aligned = aligned,
  version = as.character(packageVersion("optrdd")),
  continuous = fit("continuous", 4, 0.25),
  continuous_tight = fit("continuous", 1, 0.25),
  discrete = fit("discrete", 2, 0.25)
)
writeLines(jsonlite::toJSON(out, digits = 15, auto_unbox = TRUE, pretty = TRUE),
           "rd_optimized_optrdd.json")
