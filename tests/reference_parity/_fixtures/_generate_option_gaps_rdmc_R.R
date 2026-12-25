# rdmc with cutoffs shared by all units (2026-12-25): lm + sandwich HC1 at each
# cutoff, pooled by metafor::rma with and without inverse-variance weights.
# Data: rd_iv_hte.csv. Run: Rscript _generate_option_gaps_rdmc_R.R
suppressMessages({library(sandwich); library(metafor); library(jsonlite)})
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f))
d <- read.csv(file.path(here, "rd_iv_hte.csv"))
cuts <- c(-0.2, 0, 0.3); h <- 0.45
kern <- list(triangular = function(u) pmax(1 - abs(u), 0),
             epanechnikov = function(u) 0.75 * pmax(1 - u^2, 0),
             uniform = function(u) 0.5 * (abs(u) <= 1))
out <- list(cutoffs = cuts, h = h)
for (k in names(kern)) {
  one <- sapply(cuts, function(c0) {
    z <- d$x - c0; w <- kern[[k]](z / h); s <- w > 0
    m <- lm(y ~ z * D, data = data.frame(y = d$y, z = z, D = 1 * (z >= 0))[s, ],
            weights = w[s])
    c(coef(m)["D"], sqrt(vcovHC(m, "HC1")["D", "D"]))
  })
  ivw <- rma(yi = one[1, ], sei = one[2, ], method = "FE")
  eq <- rma(yi = one[1, ], sei = one[2, ], method = "FE", weighted = FALSE)
  out[[k]] <- list(est = one[1, ], se = one[2, ],
    ivw = c(ivw$b, ivw$se, ivw$ci.lb, ivw$ci.ub),
    equal = c(eq$b, eq$se, eq$ci.lb, eq$ci.ub))
}
write_json(out, file.path(here, "option_gaps_rdmc_R.json"), digits = NA,
           auto_unbox = TRUE, pretty = TRUE)
