# R references for the classic estimator. Usage: Rscript run_r_synth.R <data dir> <lib>
a <- commandArgs(TRUE); .libPaths(c(a[2], .libPaths())); D <- a[1]
suppressPackageStartupMessages({library(Synth); library(MSCMT); library(jsonlite); library(tidysynth); library(dplyr)})
cat("R", as.character(getRversion()), "Synth", as.character(packageVersion("Synth")), "MSCMT", as.character(packageVersion("MSCMT")),
    "tidysynth", as.character(packageVersion("tidysynth")), "\n")
odd <- seq(1961, 1969, 2); sec <- paste0("sec.", c("agriculture", "energy", "industry", "construction", "services.venta", "services.nonventa"))
ADH <- list(list("lnincome", 1980:1988, "mean"), list("age15to24", 1980:1988, "mean"), list("retprice", 1980:1988, "mean"),
            list("beer", 1984:1988, "mean"), list("cigsale", 1975, "mean"), list("cigsale", 1980, "mean"), list("cigsale", 1988, "mean"))
BAS <- c(lapply(c("school.illit", "school.prim", "school.med", "school.high", "school.post.high", "invest"), function(v) list(v, 1964:1969, "mean")),
         list(list("gdpcap", 1960:1969, "mean")), lapply(sec, function(v) list(v, odd, "mean")), list(list("popdens", 1969, "mean")))
GER <- list(list("gdp", 1981:1990, "mean"), list("trade", 1981:1990, "mean"), list("infrate", 1981:1990, "mean"),
            list("industry", 1981:1989, "mean"), list("schooling", c(1980, 1985), "mean"))
B <- list(smoking = list("smoking.csv", "state", "cigsale", "California", 1970, 1988, 2000, ADH),
          basque = list("basque.csv", "region", "gdpcap", "Basque Country (Pais Vasco)", 1955, 1969, 1997, BAS),
          germany = list("germany.csv", "country", "gdp", "West Germany", 1960, 1990, 2003, GER))
emit <- function(...) cat("JSON ", toJSON(list(...), digits = 15, auto_unbox = TRUE), "\n", sep = "")
for (n in names(B)) {
  b <- B[[n]]; d <- read.csv(file.path(D, b[[1]])); u <- b[[2]]; y <- b[[3]]; pre <- b[[5]]:b[[6]]; all <- b[[5]]:b[[7]]
  units <- sort(unique(d[[u]])); d$id <- match(d[[u]], units); tr <- match(b[[4]], units); co <- setdiff(seq_along(units), tr)
  Y <- sapply(units, function(k) { z <- d[d[[u]] == k, ]; z[[y]][match(all, z$year)] })
  path <- function(w) { g <- Y[, tr] - drop(Y[, co] %*% w); setNames(as.list(g), all) }
  out <- function(call, spec, w, v = NULL, ...) emit(package = "R", call = call, spec = spec, att = mean(unlist(path(w))[all > b[[6]]]),
      w = as.list(setNames(w, units[co])[w > 1e-9]), v = v, gaps = path(w), ...)
  dp <- function(sp) dataprep(foo = d, predictors = NULL, dependent = y, unit.variable = "id", time.variable = "year", treatment.identifier = tr,
      controls.identifier = co, special.predictors = sp, time.predictors.prior = pre, time.optimize.ssr = pre, time.plot = all, unit.names.variable = u)
  # all pre-period outcomes, equal weight on the raw scale
  o <- dp(lapply(pre, function(p) list(y, p, "mean"))); vv <- apply(cbind(o$X0, o$X1), 1, var)
  s <- NULL
  for (k in list(c(10, 1e-8), c(5, 5e-4))) if (is.null(s)) s <- tryCatch({ invisible(capture.output(z <- synth(o, custom.v = vv,
      Sigf.ipop = k[1], Margin.ipop = k[2]))); z }, error = function(e) { cat("Synth", n, "all outcomes, Sigf.ipop", k[1], "stopped:", conditionMessage(e), "\n"); NULL })
  if (!is.null(s)) out("Synth 1.1-10, custom.v, all outcomes", paste0(n, "_out"), drop(s$solution.w))
  # the predictor recipe
  o <- dp(b[[8]])
  t <- system.time(invisible(capture.output(s <- synth(o))))
  out("Synth 1.1-10, default", paste0(n, "_pred"), drop(s$solution.w), drop(as.numeric(s$solution.v)), minutes_or_seconds = if (t[[3]] > 60) "minutes" else "seconds")
  X <- cbind(o$X0, o$X1); X <- X[, order(c(co, tr))]; K <- nrow(X)
  dat <- list(y = t(sapply(pre, function(p) Y[all == p, ]))); dimnames(dat$y) <- list(pre, units)
  for (k in 1:K) dat[[paste0("x", k)]] <- matrix(X[k, ], 1, dimnames = list(as.character(pre[1]), units))
  best <- NULL
  for (seed in 1:5) {
    r <- mscmt(dat, treatment.identifier = units[tr], controls.identifier = units[co], times.dep = cbind(y = range(pre)),
               times.pred = matrix(pre[1], 2, K, dimnames = list(NULL, paste0("x", 1:K))), agg.fns = rep("id", K), seed = seed, verbose = FALSE)
    w <- setNames(rep(0, length(co)), units[co]); w[names(r$w)] <- r$w; l <- mean((dat$y[, tr] - dat$y[, co] %*% w)^2)
    cat("MSCMT", n, "seed", seed, "pre-period RMSPE", format(sqrt(l), digits = 10), "\n")
    if (is.null(best) || l < best$l) best <- list(l = l, w = w, v = as.numeric(r$v[, 1]))
  }
  out("MSCMT 1.4.4, best of 5 seeds", paste0(n, "_pred"), unname(best$w), best$v)
}
# tidysynth, the recipe of its README on the same smoking file
d <- read.csv(file.path(D, "smoking.csv"))
o <- d |> synthetic_control(outcome = cigsale, unit = state, time = year, i_unit = "California", i_time = 1988, generate_placebos = FALSE) |>
  generate_predictor(time_window = 1980:1988, lnincome = mean(lnincome, na.rm = TRUE), retprice = mean(retprice, na.rm = TRUE), age15to24 = mean(age15to24, na.rm = TRUE)) |>
  generate_predictor(time_window = 1984:1988, beer = mean(beer, na.rm = TRUE)) |> generate_predictor(time_window = 1975, c75 = cigsale) |>
  generate_predictor(time_window = 1980, c80 = cigsale) |> generate_predictor(time_window = 1988, c88 = cigsale) |>
  generate_weights(optimization_window = 1970:1988, margin_ipop = .02, sigf_ipop = 7, bound_ipop = 6) |> generate_control()
z <- o |> grab_synthetic_control(); w <- o |> grab_unit_weights(); v <- o |> grab_predictor_weights()
v <- v$weight[match(c("lnincome", "age15to24", "retprice", "beer", "c75", "c80", "c88"), v$variable)]
g <- z$real_y - z$synth_y
emit(package = "R", call = "tidysynth 0.2.1, README recipe", spec = "smoking_pred", att = mean(g[z$time_unit > 1988]), w = as.list(setNames(w$weight, w$unit)), v = v,
     gaps = as.list(setNames(g, z$time_unit)))
