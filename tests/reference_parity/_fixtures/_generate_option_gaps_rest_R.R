# Multiway clustering, replicate weights, multi-cutoff RD kernels, copulas,
# zero-inflation links, discrete-time hazards, Chow tests: option values that
# no comparison had used (2026-12-25).
#   Rscript tests/reference_parity/_fixtures/_generate_option_gaps_rest_R.R
suppressPackageStartupMessages({
  library(sandwich); library(survey); library(rdmulti); library(copula)
  library(pscl); library(strucchange); library(jsonlite)
})
fx <- "tests/reference_parity/_fixtures"
out <- list()
put <- function(key, expr) {
  v <- tryCatch(expr, error = function(e) paste("ERROR", conditionMessage(e)))
  if (is.character(v)) message(key, " ", substr(v[1], 1, 200))
  out[[key]] <<- v
}
set.seed(21)
n <- 600
d <- data.frame(x1 = rnorm(n), x2 = rnorm(n), g = sample(1:12, n, TRUE), h = sample(1:9, n, TRUE),
                w = runif(n, 1, 3))
eg <- rnorm(12); eh <- rnorm(9)
d$y <- 1 + 0.5 * d$x1 - 0.3 * d$x2 + 0.5 * eg[d$g] + 0.4 * eh[d$h] + rnorm(n)
pz <- pnorm(-0.4 + 0.6 * d$x2)
d$cnt <- ifelse(runif(n) < pz, 0, rnbinom(n, size = 1.5, mu = exp(0.8 + 0.4 * d$x1)))
for (r in 1:16) d[[sprintf("rw%02d", r)]] <- ifelse(d$g %% 8 == (r - 1) %% 8, 0.6, 1.1) *
  ifelse(d$h %% 2 == r %% 2, 1.15, 0.9)
write.csv(d, file.path(fx, "option_gaps_rest.csv"), row.names = FALSE)

m <- lm(y ~ x1 + x2, d)
for (ca in c(TRUE, FALSE)) for (fix in c(TRUE, FALSE))
  put(paste("mw", ca, fix, sep = "_"), unname(vcovCL(m, cluster = d[c("g", "h")],
      type = if (ca) "HC1" else "HC0", cadjust = ca, fix = fix)))

rw <- as.matrix(d[sprintf("rw%02d", 1:16)])
for (ty in c("BRR", "Fay", "JK1", "JK2", "JKn", "bootstrap", "ACS", "successive-difference", "other"))
  for (cw in c(TRUE, FALSE)) put(paste("rep", ty, cw, sep = "_"), {
    a <- list(data = d[c("y", "x1", "x2")], weights = d$w, type = ty, combined.weights = cw,
              repweights = if (cw) rw * d$w else rw)
    if (ty == "Fay") a$rho <- 0.3
    # R guesses the scale from the largest multiplier; these are not real jackknife weights
    if (ty == "JK1") a$scale <- 15 / 16
    # R's own default is mse = TRUE for "ACS" alone
    if (ty == "successive-difference") a$mse <- FALSE
    if (ty == "JKn") a$rscales <- seq(0.5, 1.25, length.out = 16)
    if (ty == "other") { a$scale <- 0.2; a$rscales <- rep(1, 16) }
    s <- suppressWarnings(do.call(svrepdesign, a))
    mm <- svymean(~y, s); tt <- svytotal(~y, s)
    c(coef(mm), SE(mm), coef(tt), SE(tt))
  })

set.seed(22)
nr <- 1500
r <- data.frame(x = runif(nr, -1, 3), c = sample(c(0, 1, 2), nr, TRUE))
r$y <- 1 + 0.4 * r$x + 0.2 * r$x^2 + (0.5 + 0.3 * r$c) * (r$x >= r$c) + rnorm(nr, sd = 0.5)
write.csv(r, file.path(fx, "option_gaps_rest_rd.csv"), row.names = FALSE)
for (k in c("triangular", "uniform", "epanechnikov")) for (b in c("auto", "fixed")) {
  put(paste("rdmc", k, b, sep = "_"), {
    a <- list(Y = r$y, X = r$x, C = r$c, kernelvec = rep(k, 3), verbose = FALSE)
    if (b == "fixed") a$hmat <- matrix(0.6, 3, 2)
    capture.output(z <- do.call(rdmc, a))
    list(coef = unname(z$Coefs[1, ]), V = unname(z$V[1, ]), W = unname(z$W[1, ]))
  })
}

set.seed(23)
u <- rCopula(400, normalCopula(c(0.4, 0.5, 0.3), dim = 3, dispstr = "un"))
v <- data.frame(a = qnorm(u[, 1], 1, 2), b = qnorm(u[, 2], -1, 0.5), c = qexp(u[, 3], 0.7))
write.csv(v, file.path(fx, "option_gaps_rest_cop.csv"), row.names = FALSE)
pit <- cbind(pnorm(v$a, mean(v$a), sqrt(mean((v$a - mean(v$a))^2))),
             pnorm(v$b, mean(v$b), sqrt(mean((v$b - mean(v$b))^2))), pexp(v$c, 1 / mean(v$c)))
pso <- pobs(as.matrix(v))
fits <- function(u, me) {
  f <- function(cop, w) {
    q <- if (dim(cop) == 2)
      fitCopula(cop, w, method = me, optim.method = "Brent", lower = 1.0001 - (class(cop) %in% c("claytonCopula", "frankCopula")),
                upper = 20, optim.control = list(reltol = 1e-14))
    else fitCopula(cop, w, method = me, optim.method = "BFGS", optim.control = list(reltol = 1e-15, maxit = 5000, ndeps = rep(1e-5, 3)[seq_along(cop@parameters)]))
    c(coef(q), q@loglik)
  }
  list(ex = unname(f(normalCopula(dim = 3, dispstr = "ex"), u)),
       un = unname(f(normalCopula(dim = 3, dispstr = "un"), u)),
       clayton = unname(f(claytonCopula(dim = 2), u[, 1:2])),
       sclayton = unname(f(claytonCopula(dim = 2), 1 - u[, 1:2])),
       gumbel = unname(f(gumbelCopula(dim = 2), u[, 1:2])),
       sgumbel = unname(f(gumbelCopula(dim = 2), 1 - u[, 1:2])),
       frank = unname(f(frankCopula(dim = 2), u[, 1:2])),
       joe = unname(f(joeCopula(dim = 2), u[, 1:2])))
}
put("cop_mpl", fits(pso, "mpl"))
put("cop_ifm", fits(pit, "ml")) # the second step of inference functions for margins

ctl <- zeroinfl.control(reltol = 1e-15, maxit = 10000)
for (l in c("logit", "probit", "cloglog")) for (di in c("poisson", "negbin"))
  put(paste("zi", di, l, sep = "_"), {
    z <- zeroinfl(cnt ~ x1 | x2, d, dist = di, link = l, control = ctl)
    list(b = unname(c(coef(z, "count"), coef(z, "zero"))), theta = z$theta, ll = z$loglik)
  })

set.seed(24)
nd <- 300
sp <- data.frame(id = 1:nd, x = rnorm(nd))
hz <- function(t, x) 1 - exp(-exp(-2 + 0.15 * t + 0.5 * x))
long <- do.call(rbind, lapply(1:nd, function(i) {
  k <- 1
  while (k < 6 && runif(1) > hz(k, sp$x[i])) k <- k + 1
  dead <- as.integer(runif(1) < 0.8)
  data.frame(id = i, t = 1:k, x = sp$x[i], exit = c(rep(0, k - 1), dead))
}))
write.csv(long, file.path(fx, "option_gaps_rest_haz.csv"), row.names = FALSE)
gc <- glm.control(epsilon = 1e-15, maxit = 100)
for (b in c("none", "log", "dummies")) for (con in c(TRUE, FALSE)) put(paste("haz", b, con, sep = "_"), {
  f <- exit ~ x
  if (b == "log") f <- exit ~ x + log(t)
  if (b == "dummies") f <- exit ~ x + factor(t)
  if (!con) f <- update(f, . ~ . - 1)
  g <- glm(f, binomial("cloglog"), long, control = gc)
  list(x = unname(coef(g)["x"]), ll = as.numeric(logLik(g)))
})

ts1 <- d[1:120, c("y", "x1", "x2")]
ts1$y[61:120] <- ts1$y[61:120] + 0.6 + 0.4 * ts1$x1[61:120]
write.csv(ts1, file.path(fx, "option_gaps_rest_ts.csv"), row.names = FALSE)
for (pt in c(40, 60)) put(paste0("chow_", pt), {
  s <- sctest(y ~ x1 + x2, data = ts1, type = "Chow", point = pt)
  c(unname(s$statistic), unname(s$p.value))
})
for (fr in c(0.1, 0.15, 0.25)) put(paste0("supF_", fr), {
  s <- sctest(Fstats(y ~ x1 + x2, data = ts1, from = fr), type = "supF")
  c(unname(s$statistic), unname(s$p.value))
})
write_json(out, file.path(fx, "option_gaps_rest_R.json"), digits = NA, auto_unbox = TRUE, null = "null")
