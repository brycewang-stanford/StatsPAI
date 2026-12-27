# Reference numbers for test_opt27_iv_R_parity.py.
#
# Data: opt27_iv_data.csv (369 rows, 23 firms with gaps in the years, missing
# values in y, z2 and x2, ties in z1; fixed file, drawn once), and the files
# local_iv_mte.csv, synth_rest_ss_*.csv and dec20b_proximal_fortified.csv of
# older tests.
#
# Packages: ivDiag (ltz), AER + clubSandwich, sandwich, estimatr, fixest,
# nleqslv + geex + numDeriv. "Composed" means: written here from the definition with
# base R fits, because no package has the quantity.
#
# Run: R_LIBS=~/.statspai-rlib-r2-proximal Rscript _generate_opt27_iv.R
suppressMessages({
  library(ivDiag); library(AER); library(clubSandwich); library(sandwich)
  library(fixest); library(nleqslv); library(geex); library(numDeriv)
  library(jsonlite)
})
args <- commandArgs(FALSE)
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", args, value = TRUE))))
rd <- function(f) read.csv(file.path(here, f))
out <- list()
raw <- rd("opt27_iv_data.csv")
full <- na.omit(raw)

# ---- Conley-Hansen-Rossi local-to-zero, ivDiag::ltz -----------------------
one <- function(...) {
  r <- ltz(data = full, Y = "y", D = "d", Z = "z1", controls = c("x1", "x2"),
           prior = c(0, .1), prec = 15, ...)
  list(iv = as.numeric(r$iv), ltz = as.numeric(r$ltz))
}
out$ltz <- list(none = one(), cl = one(cl = "firm"), fe = one(FE = "firm"),
                fe_cl = one(FE = "firm", cl = "firm"))

# ---- clustered covariances of 2SLS ----------------------------------------
u <- na.omit(raw[c("y", "d", "z1", "z2", "x1", "x2", "w", "firm")])
f <- AER::ivreg(y ~ d + x1 + x2 | z1 + z2 + x1 + x2, data = u)
fw <- AER::ivreg(y ~ d + x1 + x2 | z1 + z2 + x1 + x2, data = u, weights = w)
crse <- function(m, t) unname(sqrt(diag(vcovCR(m, cluster = u$firm, type = t))))
out$cr <- list(coef = unname(coef(f)), wcoef = unname(coef(fw)), wCR1S = crse(fw, "CR1S"))
for (t in c("CR1S", "CR2", "CR3")) out$cr[[t]] <- crse(f, t)
g <- AER::ivreg(y ~ d + x1 + x2 | z1 + z2 + x1 + x2, data = full)
out$hc <- lapply(c(HC0 = "HC0", HC1 = "HC1"), function(t) sqrt(vcovHC(g, type = t)["d", "d"]))
out$hc$const <- sqrt(vcov(g)["d", "d"]); out$hc$b <- unname(coef(g)["d"])

# ---- heteroskedasticity-robust variances of 2SLS, estimatr::iv_robust ------
for (wt in c("none", "w")) for (t in c("classical", "HC0", "HC1", "HC2", "HC3")) {
  e <- if (wt == "w") estimatr::iv_robust(y ~ d + x1 + x2 | z1 + z2 + x1 + x2, data = full,
                                          weights = w, se_type = t)
       else estimatr::iv_robust(y ~ d + x1 + x2 | z1 + z2 + x1 + x2, data = full, se_type = t)
  out$robust[[paste(wt, t, sep = "|")]] <- lapply(
    list(b = e$coefficients, se = e$std.error, p = e$p.value,
         lo = e$conf.low, hi = e$conf.high), unname)
}

# ---- two-step normal MTE at given covariates (composed) -------------------
# probit by glm; lm of y on (1, x, w), p, p x, p w and dnorm(qnorm p); the
# standard errors from the stacked influence functions of the two stages.
d <- rd("local_iv_mte.csv")
pr <- glm(d ~ x + w + z, binomial("probit"), d,
          control = glm.control(epsilon = 1e-15, maxit = 100))
Xp <- model.matrix(pr); X <- cbind(d$x, d$w)
reg <- function(e) { q <- pnorm(e); cbind(1, X, q, q * X, dnorm(e)) }
R <- reg(drop(Xp %*% coef(pr))); b <- qr.solve(R, d$y)
psi <- function(th) {
  e <- drop(Xp %*% th[1:4]); q <- pnorm(e); R <- reg(e)
  cbind(Xp * dnorm(e) * (d$d - q) / (q * (1 - q)), R * (d$y - drop(R %*% th[5:11])))
}
th <- c(coef(pr), b); A <- jacobian(function(t) colMeans(psi(t)), th)
q <- fitted(pr)
A[1:4, 1:4] <- -crossprod(Xp * sqrt(dnorm(predict(pr))^2 / (q * (1 - q)))) / nrow(d)
P <- psi(th) %*% t(solve(A)); V <- crossprod(P) / nrow(d)^2
V <- V * nrow(d) / (nrow(d) - 7)
# the same scores summed by cluster, with the factor of Stata and sandwich
S <- rowsum(P, d$g); ng <- nrow(S)
Vc <- crossprod(S) / nrow(d)^2 * ng / (ng - 1) * (nrow(d) - 1) / (nrow(d) - 7)
us <- c(.1, .35, .8); at <- c(.7, 1)
# K(p) = c dnorm(qnorm p), so its slope is -c qnorm(p)
L <- cbind(matrix(0, 3, 7), 1, at[1], at[2], -qnorm(us)); L0 <- c(rep(0, 7), 1, at, 0)
out$mte <- list(u = us, x = at, mte = drop(L %*% th), se = sqrt(diag(L %*% V %*% t(L))),
                ate = sum(L0 * th), ate_se = sqrt(drop(L0 %*% V %*% L0)),
                se_cl = sqrt(diag(L %*% Vc %*% t(L))),
                ate_se_cl = sqrt(drop(L0 %*% Vc %*% L0)))

# ---- shift-share panel without fixed effects, and with covariates ---------
shr <- rd("synth_rest_ss_shares.csv"); shk <- rd("synth_rest_ss_shocks.csv")
nossc <- ssc(adj = FALSE, cluster.adj = FALSE)
inds <- setdiff(names(shr), "unit")
panel <- function(file) {
  p <- rd(file)
  S <- as.matrix(shr[match(p$unit, shr$unit), inds])
  G <- as.matrix(shk[match(p$time, shk$time), inds])
  p$Z <- rowSums(S * G); p$c2 <- p$w1; p
}
sets <- list(pan = panel("synth_rest_ss_panel.csv"), unb = panel("synth_rest_ss_panel_unbal.csv"))
# three periods: the two-way covariance has a negative eigenvalue (fixest warns)
sets$late <- subset(sets$unb, time >= 3)
fes <- c("none" = "0", "two-way" = "unit + time", "unit" = "unit", "time" = "time")
cls <- list(unit = ~unit, time = ~time, twoway = ~unit + time)
out$panel <- list()
for (s in names(sets)) for (e in names(fes)) for (cv in c("1", "w1")) for (k in names(cls)) {
  m <- feols(as.formula(paste("y ~", cv, "|", fes[[e]], "| x ~ Z")), sets[[s]],
             vcov = cls[[k]], ssc = nossc, notes = FALSE,
             fixef.tol = if (s == "late") 1e-11 else 1e-6)
  out$panel[[paste(s, e, cv, k, sep = "|")]] <- c(coef(m)[["fit_x"]], fixest::se(m)[["fit_x"]])
}

# ---- principal-score weighting under monotonicity (composed, glm) ---------
for (s in c("s", "s1")) {
  u <- na.omit(raw[c("y", "t", s, "x1", "x2")]); u$S <- u[[s]]
  fit <- function(a) {
    k <- u[u$t == a, ]
    if (all(k$S == 0)) return(rep(0, nrow(u)))
    predict(glm(S ~ x1 + x2, binomial, k, control = glm.control(epsilon = 1e-15, maxit = 100)),
            u, type = "response")
  }
  p1 <- fit(1); p0 <- fit(0); stopifnot(all(p1 > p0))
  cp <- p1 - p0; wm <- function(k, w) weighted.mean(u$y[k], w[k])
  tk <- u$t == 1 & u$S == 1; ut <- u$t == 0 & u$S == 0
  out$pscore[[s]] <- list(
    complier = wm(tk, cp / p1) - wm(ut, cp / (1 - p0)),
    always = if (any(p0 > 0)) wm(tk, p0 / p1) - mean(u$y[u$t == 0 & u$S == 1]) else NULL,
    never = mean(u$y[u$t == 1 & u$S == 0]) - wm(ut, (1 - p1) / (1 - p0)),
    shares = c(mean(p0), mean(cp), mean(1 - p1)))
}

# ---- fortified proximal estimator, both bridges by arm (composed) ---------
# The solver and the sandwich are the functions of the older generator.
for (e in parse(file.path(here, "_generate_dec20b_proximal_R.R")))
  if (is.call(e) && identical(e[[1]], as.name("<-")) && is.call(e[[3]]) &&
      identical(e[[3]][[1]], as.name("function")) && is.name(e[[2]]) &&
      as.character(e[[2]]) %in% c("solve_q", "fit", "products")) eval(e)
f <- rd("dec20b_proximal_fortified.csv")
a <- f$d; Z <- as.matrix(f[c("z1", "z2")]); W <- as.matrix(f["w"]); Xc <- as.matrix(f["x"])
B <- cbind(1, products(Z, 1), Xc)
H <- cbind(a, W, a * W, a * Xc, B)
dH <- cbind(rep(1, nrow(f)), 0 * W, W, Xc, 0 * B)
G <- cbind(a, a * Xc, a * Z, B)
V <- cbind(a, a * Z, a * Xc, 1 - a, (1 - a) * Z, (1 - a) * Xc)
N <- cbind(B, a, W); C <- cbind(0 * B, 1, 0 * W)
N <- cbind(N, a * W, a * Xc); C <- cbind(C, W, Xc)
out$fortified <- fit(f$y, a, H, dH, G, V, N, C, B)

pk <- c("ivDiag", "AER", "clubSandwich", "sandwich", "fixest", "nleqslv", "geex", "estimatr")
out$versions <- c(list(R = as.character(getRversion())),
                  lapply(setNames(pk, pk), function(p) as.character(packageVersion(p))))
write_json(out, file.path(here, "opt27_iv_R.json"), digits = I(17), auto_unbox = TRUE, pretty = 1)
