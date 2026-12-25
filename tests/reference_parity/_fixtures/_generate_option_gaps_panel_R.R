# Spatial models with weights that are not row standardised, fect's force=,
# systems of panel equations, interflex, Mendelian randomisation: option
# values that no comparison had used (2026-12-25).
#   Rscript tests/reference_parity/_fixtures/_generate_option_gaps_panel_R.R
suppressPackageStartupMessages({
  library(spdep); library(spatialreg); library(splm); library(plm)
  library(fect); library(interflex); library(MendelianRandomization)
  library(TwoSampleMR); library(mr.raps); library(jsonlite)
})
fx <- "tests/reference_parity/_fixtures"
out <- list()
put <- function(key, expr) {
  v <- tryCatch(expr, error = function(e) paste("ERROR", conditionMessage(e)))
  if (is.character(v)) message(key, " ", substr(v[1], 1, 200))
  out[[key]] <<- v
}
tab <- function(b, V) list(term = names(b), b = unname(b),
                           se = unname(sqrt(diag(as.matrix(V)))[seq_along(b)]))

## ---------------------------------------------------------------- spatial
set.seed(11)
side <- 6; n <- side^2; nt <- 8
nb <- cell2nb(side, side, type = "rook")
B <- listw2U(nb2listw(nb, style = "B"))
A <- nb2mat(nb, style = "B")
dimnames(A) <- list(NULL, paste0("w", 1:n))
# rho * A needs |rho| < 1 / max eigenvalue (about 0.28)
cs <- data.frame(x1 = rnorm(n), x2 = runif(n))
cs$y <- as.vector(solve(diag(n) - 0.12 * A, 1 + 0.8 * cs$x1 - 0.5 * cs$x2 +
                          0.1 * A %*% cs$x1 + rnorm(n, sd = 0.7)))
write.csv(cs, file.path(fx, "option_gaps_panel_cs.csv"), row.names = FALSE)
write.csv(as.data.frame(A), file.path(fx, "option_gaps_panel_W.csv"), row.names = FALSE)
lwB <- nb2listw(nb, style = "B")
# spatialreg also lags the constant when W is not row standardised; the
# formula form leaves it out (not available for the lag model)
for (d in c("sdm_const", "slx", "sar", "sem", "sac", "sdem")) {
  put(paste0("cs_", d), {
    f <- y ~ x1 + x2
    m <- switch(d,
      sdm_const = lagsarlm(f, cs, lwB, Durbin = TRUE, tol.solve = 1e-14, control = list(tol.opt = 1e-12)),
      slx = lmSLX(f, cs, lwB, Durbin = ~ x1 + x2 - 1),
      sar = lagsarlm(f, cs, lwB, tol.solve = 1e-14, control = list(tol.opt = 1e-12)),
      sem = errorsarlm(f, cs, lwB, tol.solve = 1e-14, control = list(tol.opt = 1e-12)),
      sac = sacsarlm(f, cs, lwB, tol.solve = 1e-14),
      sdem = errorsarlm(f, cs, lwB, Durbin = ~ x1 + x2 - 1, tol.solve = 1e-14, control = list(tol.opt = 1e-12)))
    ll <- as.numeric(logLik(m)); b <- coef(m)
    list(term = names(b), b = unname(b), ll = ll)
  })
}
# spdep's "S" is the variance-stabilising style, W.transform("V")
for (st in c("W", "B", "S")) for (m in c("I", "C")) put(paste0("corgm_", m, "_", st), {
  r <- sp.correlogram(nb, cs$y, order = 3, method = m, style = st)$res
  unname(apply(r, 2, as.numeric))
})
put("corgm_corr_S", as.numeric(sp.correlogram(nb, cs$y, order = 3, method = "corr", style = "S")$res))

p <- expand.grid(id = 1:n, t = 1:nt)
mu <- rnorm(n)
p$x1 <- rnorm(n * nt) + mu[p$id]; p$x2 <- rnorm(n * nt)
p$z1 <- rnorm(n * nt); p$z2 <- rnorm(n * nt)
S <- solve(diag(n) - 0.1 * A)
p$y <- as.vector(unlist(lapply(1:nt, function(k) {
  s <- p$t == k; S %*% (mu + 0.7 * p$x1[s] - 0.4 * p$x2[s] + 0.1 * k + rnorm(n, sd = 0.6))
})))
u <- rnorm(n * nt)
p$w1 <- 0.6 * p$z1 + 0.4 * p$z2 + 0.5 * u + rnorm(n * nt)
p$y1 <- mu[p$id] + 0.5 * p$w1 + 0.4 * p$x1 + u + rnorm(n * nt)
p$y2 <- 0.6 * mu[p$id] - 0.3 * p$w1 + 0.7 * p$x2 + 0.5 * u + rnorm(n * nt)
# absorbing adoption at different dates, a third never treated
g <- ifelse(1:n %% 3 == 0, Inf, 5 + (1:n %% 3))
p$d <- as.numeric(p$t >= g[p$id])
p$yd <- p$y + 0.8 * p$d
write.csv(p, file.path(fx, "option_gaps_panel_long.csv"), row.names = FALSE)
pp <- pdata.frame(p, index = c("id", "t"))
for (e in c("individual", "time", "twoways")) for (m in c("sar", "sem")) {
  put(paste0("sp_", m, "_", e), {
    r <- spml(y ~ x1 + x2, data = p, index = c("id", "t"), listw = lwB, model = "within",
              effect = e, lag = m == "sar", spatial.error = if (m == "sem") "b" else "none",
              quiet = TRUE)
    tab(coef(r), vcov(r))
  })
}
for (e in c("kkp", "b")) put(paste0("sp_re_", e), {
  r <- spml(y ~ x1 + x2, data = p, index = c("id", "t"), listw = lwB, model = "random",
            lag = FALSE, spatial.error = e, quiet = TRUE)
  tab(coef(r), vcov(r))
})

## ---------------------------------------------------------------- fect
for (f in c("none", "unit", "time", "two-way")) {
  for (m in c("fe", "ife", "mc")) put(paste0("fect_", m, "_", f), {
    a <- list(yd ~ d + x1, data = p, index = c("id", "t"), force = f, method = m,
              se = FALSE, CV = FALSE, tol = 1e-10, max.iteration = 100000)
    if (m == "ife") a$r <- 1
    if (m == "mc") a$lambda <- 0.02
    r <- do.call(fect, a)
    list(att = r$att.avg, beta = as.numeric(r$beta), dyn = as.numeric(r$att), time = as.numeric(r$time))
  })
}

## ---------------------------------------------------------------- systems of panel equations
for (rm in c("swar", "walhus", "amemiya")) for (im in c("baltagi", "bvk", "am", "bms")) {
  # the EC3SLS list method evaluates its arguments itself: no variables in the call
  if (im == "baltagi") put(paste0("sys_", rm, "_", im), {
    r <- eval(bquote(plm(list(a = y1 ~ w1 + x1 | x1 + z1 + z2, b = y2 ~ w1 + x2 | x2 + z1 + z2),
                         data = p, index = c("id", "t"), model = "random",
                         random.method = .(rm), inst.method = "baltagi")))
    b <- coef(r); names(b) <- c("a:Intercept", "a:w1", "a:x1", "b:Intercept", "b:w1", "b:x2")
    tab(b, vcov(r))
  })
  put(paste0("one_", rm, "_", im), {
    r <- plm(y1 ~ w1 + x1 | x1 + z1 + z2, data = pp, model = "random", random.method = rm,
             inst.method = im)
    tab(coef(r), vcov(r))
  })
}
for (m in c("bp", "honda", "kw", "ghm")) for (e in c("individual", "time", "twoways")) {
  put(paste0("lm_", m, "_", e), {
    if (m == "ghm" && e != "twoways") NULL else {
      r <- plmtest(plm(y1 ~ x1 + x2, pp, model = "pooling"), effect = e, type = m)
      c(unname(r$statistic), unname(r$p.value))
    }
  })
}

## ---------------------------------------------------------------- interflex
set.seed(5)
ni <- 500
q <- data.frame(x = rnorm(ni), z = rnorm(ni), cl = rep(1:25, 20))
q$d2 <- rbinom(ni, 1, plogis(0.5 * q$z)); q$dc <- 0.4 * q$z + rnorm(ni)
q$y2 <- 1 + q$d2 * (0.5 + 0.4 * q$x) + 0.3 * q$z + rnorm(ni) * (1 + 0.3 * abs(q$x))
q$yc <- 1 + q$dc * (0.5 + 0.4 * q$x) + 0.3 * q$z + rnorm(ni) * (1 + 0.3 * abs(q$x))
write.csv(q, file.path(fx, "option_gaps_panel_ifx.csv"), row.names = FALSE)
grDevices::pdf(NULL)
for (tt in c("discrete", "continuous")) for (v in c("robust", "homoscedastic", "cluster")) {
  Y <- if (tt == "discrete") "y2" else "yc"; D <- if (tt == "discrete") "d2" else "dc"
  put(paste0("ifx_", tt, "_", v), {
    a <- list(estimator = "binning", data = q, Y = Y, D = D, X = "x", Z = "z", treat.type = tt,
              vcov.type = v, nbins = 3, vartype = "delta", figure = FALSE)
    if (v == "cluster") a$cl <- "cl"
    r <- do.call(interflex, a)
    unname(as.matrix(r$est.bin[[1]]))[, 1:3]
  })
}

## ---------------------------------------------------------------- Mendelian randomisation
set.seed(3)
k <- 25
mr <- data.frame(bx = runif(k, 0.1, 0.4), sx = runif(k, 0.01, 0.03), sy = runif(k, 0.02, 0.05))
mr$sx[7] <- 0.4
mr$by <- 0.4 * mr$bx + rnorm(k, sd = mr$sy) + c(rep(0, 20), rnorm(5, 0.1, 0.05))
write.csv(mr, file.path(fx, "option_gaps_panel_mr.csv"), row.names = FALSE)
inp <- mr_input(bx = mr$bx, bxse = mr$sx, by = mr$by, byse = mr$sy)
for (w in c("simple", "weighted", "penalized"))
  put(paste0("med_", w), MendelianRandomization::mr_median(inp, weighting = w, iterations = 200)$Estimate)
for (w in c("unweighted", "weighted")) for (se in c("simple", "delta")) for (ph in c(0.5, 1, 2))
  put(paste("mbe", w, se, ph, sep = "_"),
      mr_mbe(inp, weighting = w, stderror = se, phi = ph, iterations = 50)$Estimate)
for (l in c("huber", "tukey")) put(paste0("raps_", l), {
  r <- mr.raps.overdispersed.robust(mr$bx, mr$by, mr$sx, mr$sy, loss.function = l,
                                    k = if (l == "huber") 1.345 else 4.685, initialization = "l2")
  c(r$beta.hat, r$beta.se, r$tau2.hat)
})
put("raps_l2", {
  r <- mr.raps.overdispersed(mr$bx, mr$by, mr$sx, mr$sy)
  c(r$beta.hat, r$beta.se, r$tau2.hat)
})
put("steiger", {
  N <- 5000
  s <- 1:6 # with a larger exposure se, so that the p-value is not 0
  rx <- get_r_from_bsen(mr$bx[s], 4 * mr$sx[s], N); ry <- get_r_from_bsen(mr$by[s], mr$sy[s], N)
  z <- psych::r.test(n = N, n2 = N, r12 = sqrt(sum(rx^2)), r34 = sqrt(sum(ry^2)))$z
  c(z, pnorm(-abs(z)) * 2, pnorm(-z))
})
write_json(out, file.path(fx, "option_gaps_panel_R.json"), digits = NA, auto_unbox = TRUE, null = "null")
