# DEA, cost / revenue / profit optima, bootstrap, Malmquist and StoNED:
# R Benchmarking, run as a black box.
#   Rscript _generate_dea_R.R
# Data: simulated here (seed 20261214). 24 units, 2 inputs, 2 outputs, prices
# (dea_units.csv); 12 units in 3 periods (dea_panel.csv); 30 units for StoNED
# (stoned.csv).
suppressMessages({library(Benchmarking); library(jsonlite)})
set.seed(20261214)
K <- 24
x1 <- round(runif(K, 5, 30), 3); x2 <- round(runif(K, 2, 20), 3)
size <- x1^0.5 * x2^0.4 * exp(-abs(rnorm(K, 0, 0.25)))
a <- runif(K, 0.2, 0.8)
d <- data.frame(unit = sprintf("u%02d", 1:K), x1, x2,
  y1 = round(5 * a * size, 3), y2 = round(3 * (1 - a) * size, 3),
  w1 = round(runif(K, 1, 3), 3), w2 = round(runif(K, 2, 5), 3),
  p1 = round(runif(K, 1, 2), 3), p2 = round(runif(K, 2, 4), 3))
write.csv(d, "dea_units.csv", row.names = FALSE)
X <- as.matrix(d[, c("x1", "x2")]); Y <- as.matrix(d[, c("y1", "y2")])
W <- as.matrix(d[, c("w1", "w2")]); P <- as.matrix(d[, c("p1", "p2")])
dimnames(X) <- dimnames(Y) <- dimnames(W) <- dimnames(P) <- NULL
out <- list(versions = list(R = as.character(getRversion()),
  Benchmarking = as.character(packageVersion("Benchmarking")),
  lpSolveAPI = as.character(packageVersion("lpSolveAPI"))))
v <- function(x) as.numeric(x)
m <- function(x) unname(as.matrix(x))
quiet <- function(expr) { capture.output(r <- suppressWarnings(expr)); r }
for (r in c("fdh", "vrs", "drs", "crs", "irs", "irs2", "add", "fdh+"))
  for (o in c("in", "out", "graph")) {
    e <- try(quiet(dea(X, Y, RTS = r, ORIENTATION = o, SLACK = o != "graph")),
             silent = TRUE)
    if (inherits(e, "try-error")) next
    out[[paste("dea", r, o, sep = "_")]] <- list(eff = v(e$eff), sum = v(e$sum))
  }
for (r in c("vrs", "drs", "crs", "irs")) for (o in c("in", "out")) {
  e <- dea(X, Y, RTS = r, ORIENTATION = o, SLACK = TRUE, DUAL = TRUE)
  out[[paste("dual", r, o, sep = "_")]] <-
    list(ux = m(e$ux), vy = m(e$vy), lambda = m(e$lambda), sx = m(e$sx), sy = m(e$sy))
  s <- quiet(sdea(X, Y, RTS = r, ORIENTATION = o))
  out[[paste("sdea", r, o, sep = "_")]] <- v(s$eff)
}
out$sdea_fdh_in <- v(quiet(sdea(X, Y, RTS = "fdh", ORIENTATION = "in"))$eff)
out$sdea_crs_graph <- v(quiet(sdea(X, Y, RTS = "crs", ORIENTATION = "graph"))$eff)
out$fdhplus_param <- v(dea(X, Y, RTS = "fdh+", param = c(0.7, 1.2))$eff)
for (r in c("vrs", "crs", "fdh")) {
  out[[paste0("dir_", r, "_in")]] <- v(dea(X, Y, RTS = r, DIRECT = c(2, 1))$eff)
  out[[paste0("dir_", r, "_out")]] <-
    v(dea(X, Y, RTS = r, ORIENTATION = "out", DIRECT = c(1, 2))$eff)
  out[[paste0("dir_", r, "_inout")]] <-
    v(dea(X, Y, RTS = r, ORIENTATION = "in-out", DIRECT = c(2, 1, 1, 2))$eff)
}
g <- mea(X, Y, RTS = "vrs", ORIENTATION = "in")
out$mea_in <- list(eff = v(g$eff), direct = m(g$direct))
g <- mea(X, Y, RTS = "vrs", ORIENTATION = "out")
out$mea_out <- list(eff = v(g$eff), direct = m(g$direct))
for (r in c("vrs", "crs", "drs", "irs", "fdh")) {
  g <- dea.add(X, Y, RTS = r)
  out[[paste0("additive_", r)]] <- v(g$sum)
}
half <- 1:12
out$xref <- v(quiet(dea(X, Y, RTS = "crs", XREF = X[half, ], YREF = Y[half, ]))$eff)
# ---- prices
for (r in c("vrs", "drs", "crs", "irs", "fdh")) {
  co <- cost.opt(X, Y, W, RTS = r); re <- revenue.opt(X, Y, P, RTS = r)
  out[[paste0("cost_", r)]] <- list(xopt = m(co$xopt), cost = v(co$cost))
  out[[paste0("revenue_", r)]] <- list(yopt = m(re$yopt), revenue = v(re$rev))
}
for (r in c("vrs", "fdh")) {
  pr <- profit.opt(X, Y, W, P, RTS = r)
  out[[paste0("profit_", r)]] <-
    list(xopt = m(pr$xopt), yopt = m(pr$yopt), profit = v(pr$profit))
}
out$cost_common <- v(cost.opt(X, Y, matrix(c(1.5, 3), 1), RTS = "vrs")$cost)
# ---- bootstrap: the replicates are stored for five units (post-processing)
# and the moments for all units (3000 replications)
for (o in c("in", "out")) for (r in c("vrs", "crs")) {
  set.seed(1)
  b <- dea.boot(X, Y, NREP = 3000, RTS = r, ORIENTATION = o)
  out[[paste("boot", r, o, sep = "_")]] <- list(eff = v(b$eff), bc = v(b$eff.bc),
    bias = v(b$bias), var = v(b$var), ci = m(b$conf.int))
}
set.seed(2)
b <- dea.boot(X, Y, NREP = 100, RTS = "vrs", ORIENTATION = "in")
out$boot_raw_in <- list(eff = v(b$eff)[1:5], boot = m(b$boot)[1:5, ],
  bc = v(b$eff.bc)[1:5], ci = m(b$conf.int)[1:5, ], bias = v(b$bias)[1:5],
  var = v(b$var)[1:5])
set.seed(2)
b <- dea.boot(X, Y, NREP = 100, RTS = "vrs", ORIENTATION = "out")
out$boot_raw_out <- list(eff = v(b$eff)[1:5], boot = m(b$boot)[1:5, ],
  bc = v(b$eff.bc)[1:5], ci = m(b$conf.int)[1:5, ], bias = v(b$bias)[1:5],
  var = v(b$var)[1:5])
# ---- Malmquist
n <- 12
pd <- do.call(rbind, lapply(0:2, function(t) {
  z1 <- runif(n, 5, 30); z2 <- runif(n, 2, 20)
  data.frame(unit = 1:n, year = 2000 + t, x1 = round(z1, 3), x2 = round(z2, 3),
    y = round(z1^0.5 * z2^0.4 * exp(0.05 * t - abs(rnorm(n, 0, 0.2))), 4))
}))
pd <- pd[!(pd$unit == 12 & pd$year == 2001), ]
write.csv(pd, "dea_panel.csv", row.names = FALSE)
for (r in c("crs", "vrs")) for (o in c("in", "out")) {
  q <- quiet(malmquist(as.matrix(pd[, c("x1", "x2")]), as.matrix(pd$y), pd$unit,
                       pd$year, RTS = r, ORIENTATION = o))
  out[[paste("malm", r, o, sep = "_")]] <- list(id = v(q$id),
    time = as.numeric(as.character(q$time)), m = v(q$m), tc = v(q$tc), ec = v(q$ec))
}
# ---- StoNED
K <- 30
z1 <- runif(K, 10, 20); z2 <- runif(K, 5, 15)
s <- data.frame(x1 = round(z1, 4), x2 = round(z2, 4))
s$y <- round(z1^0.4 * z2^0.4 * exp(rnorm(K, 0, 0.05) - abs(rnorm(K, 0, 0.15))), 5)
s$c <- round(z1^0.6 * z2^0.5 * exp(rnorm(K, 0, 0.05) + abs(rnorm(K, 0, 0.15))), 5)
write.csv(s, "stoned.csv", row.names = FALSE)
Z <- as.matrix(s[, 1:2]); dimnames(Z) <- NULL
# (RTS = "drs" and "irs" stop with an error in Benchmarking 0.33)
for (r in c("vrs", "crs")) for (cost in 0:1) for (mult in 0:1)
  for (me in c("MM", "PSL")) {
    q <- quiet(stoned(Z, matrix(if (cost) s$c else s$y), RTS = r, COST = cost,
                      MULT = mult, METHOD = me))
    key <- paste("stoned", r, cost, mult, me, sep = "_")
    out[[key]] <- list(norm = v(q$residualNorm), fit = v(q$fit), res = v(q$residuals),
      eff = v(q$eff), front = v(q$front), sigma_u = v(q$sigma_u),
      coef = if (me == "MM") m(q$coef) else NULL)
  }
write_json(out, "dea_R.json", digits = 12, auto_unbox = TRUE, null = "null",
           na = "string", pretty = FALSE)
