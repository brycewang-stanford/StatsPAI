# did_multiplegt_dyn (R DIDmultiplegtDYN) on a panel with holes in which the
# treatment, the outcome, a covariate and a weight are missing here and there
# (2026-12-28). A discrete treatment that starts at 0 or 1 and changes size
# after the switch.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_dcdh_missing_R.R
# A second panel has three starting levels and regions: groups first seen after
# their change, and changes that no pair of consecutive rows dates.
# Writes the panels and the results; _generate_opt27_dcdh_missing_Stata.do reads
# the panels.
suppressPackageStartupMessages({ library(polars); library(DIDmultiplegtDYN); library(jsonlite) })
fx <- "tests/reference_parity/_fixtures"
set.seed(28)
d <- do.call(rbind, lapply(1:150, function(i) {
  base <- sample(0:1, 1); f <- sample(c(0, 3, 4, 5, 6), 1)
  size <- sample(1:2, 1)
  grown <- sample(c(0, 0, 0, 1, 2), 8, TRUE)
  dose <- if (f == 0) rep(base, 8) else base + ifelse(1:8 < f, 0, size + ifelse(1:8 > f, grown, 0))
  data.frame(id = i, t = 1:8, d = dose, base = base)
}))
N <- nrow(d)
d$x <- round(rnorm(N), 3)
d$w <- round(runif(N, 0.5, 2), 3)
d$st <- d$id %% 20
d$y <- round(rnorm(150)[d$id] + 0.2 * d$t + 0.5 * (d$d - d$base) + 0.3 * d$x + rnorm(N), 3)
d$d[runif(N) < 0.12] <- NA
d$y[runif(N) < 0.03] <- NA
d$x[runif(N) < 0.03] <- NA
d$w[runif(N) < 0.03] <- NA
d <- d[runif(N) > 0.04, c("id", "t", "st", "d", "x", "w", "y")]
write.csv(d, file.path(fx, "opt27_dcdh_missing_panel.csv"), row.names = FALSE, na = "")
d <- as.data.frame(lapply(d, as.numeric))
run <- function(...) {
  r <- did_multiplegt_dyn(df = d, outcome = "y", group = "id", time = "t", treatment = "d",
                          effects = 3, placebo = 1, graph_off = TRUE, ...)$results
  row <- function(x) list(b = I(unname(x[, 1])), se = I(unname(x[, 2])), switchers = I(unname(x[, 6])))
  list(effects = row(as.matrix(r$Effects)), placebo = c(r$Placebos[1:2]), ate = c(r$ATE[1:2]))
}
out <- list(plain = run(), normalized = run(normalized = TRUE), weights = run(weight = "w"),
            controls = run(controls = "x"), controls_weights = run(controls = "x", weight = "w"),
            cluster = run(cluster = "st"),
            controls_cluster = run(controls = "x", cluster = "st"))

set.seed(4711)
d <- do.call(rbind, lapply(1:160, function(i) {
  base <- sample(0:2, 1, prob = c(.5, .35, .15)); f <- sample(c(0, 3, 4, 6), 1)
  size <- sample(c(1, .5, 2), 1)
  reg <- i %% 3
  if (base == 2) f <- 0
  if (reg == 2 && base == 1) f <- 5
  dose <- rep(base, 8)
  if (f > 0) {
    grown <- sample(c(0, 0, 1), 8, TRUE)
    dose <- base + ifelse(1:8 < f, 0, size + ifelse(1:8 > f, grown, 0))
  }
  data.frame(id = i * 7, t = 1:8, d = dose, base = base, reg = reg)
}))
N <- nrow(d)
d$x <- round(rnorm(N), 2)
d$x2 <- round(rnorm(N) + .3 * d$t, 2)
d$w <- round(runif(N, .2, 3), 2)
d$y <- round(rnorm(200)[d$id / 7] + .2 * d$t * (1 + d$reg) + .6 * (d$d - d$base) + .3 * d$x + rnorm(N), 2)
d$d[runif(N) < .1] <- NA
d$y[runif(N) < .04] <- NA
d$x[runif(N) < .04] <- NA
d <- d[runif(N) > .05, c("id", "t", "reg", "d", "x", "x2", "w", "y")]
write.csv(d, file.path(fx, "opt27_dcdh_undated_panel.csv"), row.names = FALSE, na = "")
d <- as.data.frame(lapply(d, as.numeric))
out$never <- run(only_never_switchers = TRUE)
out$never_controls <- run(only_never_switchers = TRUE, controls = c("x", "x2"))
out$cells <- run(trends_nonparam = "reg")
out$cells_controls <- run(trends_nonparam = "reg", controls = "x", weight = "w")
out$versions <- list(DIDmultiplegtDYN = as.character(packageVersion("DIDmultiplegtDYN")),
                     R = R.version.string)
write_json(out, file.path(fx, "opt27_dcdh_missing_R.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
