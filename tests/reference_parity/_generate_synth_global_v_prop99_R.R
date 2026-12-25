# MSCMT reference for test_synth_global_v_parity.py on the bundled Proposition 99
# data: California and three placebo states whose loss has hard-to-find minima.
# Best of three seeds. Run from this folder:
#   Rscript _generate_synth_global_v_prop99_R.R
suppressPackageStartupMessages({library(MSCMT); library(jsonlite)})
d <- read.csv("../../src/statspai/datasets/data/california_prop99.csv")
states <- sort(unique(d$state)); years <- 1970:1988
wide <- function(v) { m <- matrix(NA, length(years), length(states), dimnames = list(years, states))
  s <- d[d$year %in% years, ]; m[cbind(match(s$year, years), match(s$state, states))] <- s[[v]]; m }
Y <- wide("cigsale")
X <- cbind(sapply(c("lnincome", "age15to24", "retprice", "beer"),
                  function(v) colMeans(wide(v)[as.character(1980:1988), ], na.rm = TRUE)),
           t(Y[c("1988", "1980", "1975"), ]))
K <- ncol(X)
dat <- list(y = Y)
for (k in 1:K) dat[[paste0("x", k)]] <- matrix(X[, k], 1, dimnames = list("1970", states))
out <- lapply(c("California", "Connecticut", "Mississippi", "South Carolina"), function(u) {
  pool <- setdiff(states, u); best <- NULL
  for (seed in 1:3) {
    r <- mscmt(dat, treatment.identifier = u, controls.identifier = pool, times.dep = cbind(y = c(1970, 1988)),
               times.pred = matrix(1970, 2, K, dimnames = list(NULL, paste0("x", 1:K))),
               agg.fns = rep("id", K), seed = seed, verbose = FALSE, outer.opar = list(nG = 10000, waitgen = 1000))
    if (is.null(best) || r$loss.v < best$loss.v) best <- r
  }
  w <- setNames(rep(0, length(states)), states); w[names(best$w)] <- best$w
  list(state = u, loss = mean((Y[, u] - Y %*% w)^2), w = as.list(w[w > 0]))
})
write_json(out, "_fixtures/synth_global_v_prop99_R.json", digits = 15, auto_unbox = TRUE, pretty = TRUE)
