# Reference values for sp.eb_rates / sp.eb_moran / sp.aple / sp.spautolm /
# sp.spatial_hettest, sp.spatial_correlogram(method = "C") and the exact /
# saddlepoint distributions of Moran's I.
#
#   R_LIBS=<library> Rscript _generate_spatial_rates_esda_R.R
#
# Data: spData::nc.sids (100 North Carolina counties; two have no
# neighbour in the Cressie-Chan 1989 list, which exercises the island paths)
# and spData::columbus (49 neighbourhoods).
# The packages are run as black boxes; the data and the neighbour lists are
# written into the fixture.
suppressPackageStartupMessages({
  library(spData); library(spdep); library(spatialreg); library(DCluster)
  library(jsonlite)
})
out <- list()
v <- function(p) as.character(packageVersion(p))
out$versions <- list(R = paste(R.version$major, R.version$minor, sep = "."),
                     spdep = v("spdep"), spatialreg = v("spatialreg"),
                     DCluster = v("DCluster"), spData = v("spData"))

## ---- data -----------------------------------------------------------------
data(nc.sids)          # nc.sids, ncCC89.nb, ncCR85.nb
nc <- nc.sids
nb <- ncCC89.nb
data(columbus)         # columbus, col.gal.nb
cnb <- col.gal.nb
nb0 <- function(x) lapply(x, function(z) if (length(z) == 1 && z[1] == 0) list() else I(as.integer(z) - 1L))
out$nc <- list(cases = nc$SID74, pop = nc$BIR74, cases79 = nc$SID79, pop79 = nc$BIR79,
               nw = nc$NWBIR74, nb = nb0(nb))
out$columbus <- list(CRIME = columbus$CRIME, INC = columbus$INC,
                     HOVAL = columbus$HOVAL, nb = nb0(cnb))

## ---- empirical Bayes rates ------------------------------------------------
n <- nc$SID74; x <- nc$BIR74
f <- function(e) {
  P <- attr(e, "parameters")   # global: (a, b); local: (a, m)
  list(est = e[[2]], a = P$a, m = if (is.null(P$m)) P$b else P$m)
}
out$EBest_poisson <- f(EBest(n, x))
out$EBest_binomial <- f(EBest(nc$NWBIR74, x, family = "binomial"))
out$EBest_poisson_col <- f(EBest(n[1:20], x[1:20]))
out$EBlocal <- f(EBlocal(n, x, nb, zero.policy = TRUE))
out$EBlocal_geoda <- f(EBlocal(n, x, nb, zero.policy = TRUE, geoda = TRUE))
pm <- probmap(n, x); pg <- probmap(n, x, alternative = "greater")
out$probmap <- list(raw = pm$raw, exp = pm$expCount, rr = pm$relRisk,
                    less = pm$pmap, greater = pg$pmap)
E <- x * sum(n) / sum(x)
g <- empbaysmooth(n, E, maxiter = 5000, tol = 1e-14)
out$gamma <- list(nu = g$nu, alpha = g$alpha, est = g$smthrr)
g20 <- empbaysmooth(n, E)
out$gamma_default <- list(nu = g20$nu, alpha = g20$alpha)
l <- lognormalEB(n, E, maxiter = 5000, tol = 1e-14)
out$lognormal <- list(phi = l$phi, sigma2 = l$sigma2, est = l$smthrr)

## ---- EB Moran -------------------------------------------------------------
lwB <- nb2listw(nb, style = "B", zero.policy = TRUE)
lwW <- nb2listw(nb, style = "W", zero.policy = TRUE)
set.seed(1)
for (s in c("B", "W")) {
  lw <- if (s == "B") lwB else lwW
  e1 <- EBImoran.mc(n, x, lw, nsim = 99999, zero.policy = TRUE, alternative = "greater")
  e0 <- EBImoran.mc(n, x, lw, nsim = 99, zero.policy = TRUE, subtract_mean_in_numerator = FALSE)
  out[[paste0("EBI_", s)]] <- list(I = unname(e1$statistic), z = e1$z, p = e1$p.value,
                                   nsim = 99999, I_nomean = unname(e0$statistic))
}

## ---- constant-risk local Moran (Waller and Gotway 2004; ASDAR ch. 9) ------
r <- sum(n) / sum(x); rni <- r * x
sdCR <- (n - rni) / sqrt(rni)
out$CR <- list(z = sdCR, Ii = sdCR * lag(lwB, sdCR, zero.policy = TRUE))
set.seed(1234)
nsim <- 19999
sims <- matrix(0, nrow = 100, ncol = nsim)
for (i in 1:nsim) {
  y <- rpois(100, lambda = rni); s <- (y - rni) / sqrt(rni)
  sims[, i] <- s * lag(lwB, s, zero.policy = TRUE)
}
obs <- out$CR$Ii
out$CR$p_greater <- sapply(1:100, function(i) (sum(sims[i, ] >= obs[i]) + 1) / (nsim + 1))

## ---- Geary correlogram ----------------------------------------------------
for (sty in c("W", "B", "C")) for (rd in c(TRUE, FALSE)) {
  cc <- sp.correlogram(cnb, columbus$CRIME, order = 5, method = "C", style = sty,
                       randomisation = rd, zero.policy = TRUE)
  out[[paste("corC", sty, rd, sep = "_")]] <- unname(cc$res)
}
cc <- sp.correlogram(nb, sqrt(1000 * (n + 1) / x), order = 5, method = "C", style = "W", zero.policy = TRUE)
out$corC_nc <- unname(cc$res)
cc <- sp.correlogram(nb, sqrt(1000 * (n + 1) / x), order = 5, method = "I", style = "W", zero.policy = TRUE)
out$corI_nc <- unname(cc$res)

## ---- Moran: normal / saddlepoint / exact ----------------------------------
m1 <- lm(CRIME ~ 1, columbus); m2 <- lm(CRIME ~ INC + HOVAL, columbus)
m3 <- lm(CRIME ~ INC + HOVAL, columbus, weights = HOVAL)
for (sty in c("W", "B")) {
  lw <- nb2listw(cnb, style = sty)
  for (k in 1:3) for (alt in c("greater", "two.sided", "less")) {
    m <- list(m1, m2, m3)[[k]]
    s <- lm.morantest.sad(m, lw, alternative = alt)
    e <- lm.morantest.exact(m, lw, alternative = alt)
    no <- lm.morantest(m, lw, alternative = alt)
    out[[paste("moran", sty, k, alt, sep = "_")]] <- list(
      I = unname(s$estimate), sad = unname(s$statistic), sad_p = unname(s$p.value),
      internal = unname(s$internal1), exact = unname(e$statistic), exact_p = unname(e$p.value),
      normal = unname(no$statistic[1]), normal_p = unname(no$p.value[1]))
  }
}
## ---- local versions -------------------------------------------------------
for (sty in c("W", "B")) for (alt in c("two.sided", "greater")) {
  s <- as.data.frame(localmoran.sad(m2, nb = cnb, style = sty, alternative = alt))
  e <- as.data.frame(localmoran.exact(m2, nb = cnb, style = sty, alternative = alt))
  out[[paste("local", sty, alt, sep = "_")]] <- list(
    sad_names = names(s), sad = unname(as.matrix(s)),
    exact_names = names(e), exact = unname(as.matrix(e[, sapply(e, is.numeric)])),
    exact_num = names(e)[sapply(e, is.numeric)])
}

## ---- APLE -----------------------------------------------------------------
for (sty in c("W", "B")) {
  lw <- nb2listw(cnb, style = sty)
  for (tr in c(TRUE, FALSE))
    out[[paste("aple", sty, tr, sep = "_")]] <- aple(residuals(m2), lw, useTrace = tr)
}
out$aple_crime <- aple(as.vector(scale(columbus$CRIME, scale = FALSE)), nb2listw(cnb, style = "W"))

## ---- spautolm ---------------------------------------------------------------
fm <- CRIME ~ INC + HOVAL
columbus$w <- columbus$HOVAL / 10
for (fam in c("SAR", "CAR", "SMA")) for (sty in c("B", "W")) for (w in c(FALSE, TRUE)) {
  if (fam == "CAR" && sty == "W" ) next
  lw <- nb2listw(cnb, style = sty)
  ctl <- list(tol.opt = 1e-14)
  o <- if (w) spautolm(fm, columbus, lw, weights = w, family = fam, control = ctl)
       else spautolm(fm, columbus, lw, family = fam, control = ctl)
  s <- summary(o); sa <- summary(o, adj.se = TRUE)
  out[[paste("spautolm", fam, sty, w, sep = "_")]] <- list(
    coef = unname(o$fit$coefficients), lambda = unname(o$lambda), se = unname(s$Coef[, 2]),
    se_adj = unname(sa$Coef[, 2]), lambda_se = o$lambda.se, s2 = o$fit$s2, SSE = o$fit$SSE,
    LL = as.numeric(o$LL), LL0 = as.numeric(o$LL0), fitted = unname(o$fit$fitted.values),
    residuals = unname(o$fit$residuals), trend = unname(o$fit$signal_trend),
    stoch = unname(o$fit$signal_stochastic), interval = o$interval,
    LR = as.numeric(LR1.Spautolm(o)$statistic))
}

## Weighted conditional model. A valid CAR precision is T (I - lambda C) with
## t_i c_ij = t_j c_ji: row standardised C with the number of neighbours as
## weights. spautolm uses (I - lambda W) T, so it fits that model when it is
## given the transpose W = t(C) (column standardised).
columbus$nn <- card(cnb)
car <- function(lw) {
  o <- spautolm(fm, columbus, lw, weights = nn, family = "CAR", control = list(tol.opt = 1e-14))
  list(coef = unname(o$fit$coefficients), lambda = unname(o$lambda),
       se = unname(summary(o)$Coef[, 2]), lambda_se = o$lambda.se, s2 = o$fit$s2,
       LL = as.numeric(o$LL), LL0 = as.numeric(o$LL0))
}
lwt <- mat2listw(t(listw2mat(nb2listw(cnb, style = "W"))), style = "M")
out$car_transposed <- car(lwt)
out$car_as_given <- car(nb2listw(cnb, style = "W"))

## ---- Breusch-Pagan for spatial models ---------------------------------------
lw <- nb2listw(cnb, style = "W")
fits <- list(lag = lagsarlm(fm, columbus, lw, tol.solve = 1e-14, control = list(tol.opt = 1e-14)),
             error = errorsarlm(fm, columbus, lw, control = list(tol.opt = 1e-14)),
             sdm = lagsarlm(fm, columbus, lw, Durbin = TRUE, control = list(tol.opt = 1e-14)),
             sdem = errorsarlm(fm, columbus, lw, Durbin = TRUE, control = list(tol.opt = 1e-14)),
             sac = sacsarlm(fm, columbus, lw))
g <- function(h) list(stat = unname(h$statistic), df = unname(h$parameter), p = unname(h$p.value))
for (k in names(fits)) {
  out[[paste0("bp_", k)]] <- list(
    stud = g(bptest.Sarlm(fits[[k]])), raw = g(bptest.Sarlm(fits[[k]], studentize = FALSE)),
    inc = g(bptest.Sarlm(fits[[k]], varformula = ~ INC, data = columbus)))
}
write_json(out, "spatial_rates_esda_R.json", digits = I(17), auto_unbox = TRUE, na = "string")
