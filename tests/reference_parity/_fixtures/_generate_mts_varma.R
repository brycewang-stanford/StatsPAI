# Reference values for the VARMA family of sp.* from R package MTS.
# Run in this folder: Rscript _generate_mts_varma.R
# Writes mts_varma_data.csv, mts_varma_seasonal.csv and mts_varma.json.
suppressPackageStartupMessages({library(MTS); library(jsonlite)})
set.seed(20141)
quiet <- function(expr) {
  sink(tempfile()); on.exit(sink()); force(expr)
}

# ---- series 1: three variables, Kronecker structure (1, 1, 2) -------------
nT <- 260; burn <- 100; k <- 3
S <- matrix(c(1, .4, .2, .4, 1, .3, .2, .3, 1), 3)
e <- matrix(rnorm((nT + burn) * k), ncol = k) %*% chol(S)
A1 <- matrix(c(.6, .1, -.2, .1, .4, .2, 0, .2, .3), 3)
A2 <- matrix(c(0, 0, .25, 0, 0, -.2, 0, 0, .3), 3)
M1 <- matrix(c(.4, -.1, .2, 0, .3, .1, .1, 0, .2), 3)
z <- matrix(0, nT + burn, k)
for (t in 3:(nT + burn))
  z[t, ] <- c(.5, 0, 1) + A1 %*% z[t-1, ] + A2 %*% z[t-2, ] + e[t, ] + M1 %*% e[t-1, ]
z <- z[-(1:burn), ]
# scalar components of orders (1, 0), (0, 1), (1, 1)
e <- matrix(rnorm((nT + burn) * k), ncol = k) %*% chol(S)
Tm <- matrix(c(1, .3, 0, .2, 1, 0, -.3, .2, 1), 3)
Ph <- matrix(c(.6, 0, .2, -.2, 0, .3, .1, 0, .5), 3)
Th <- matrix(c(0, .2, .3, 0, .8, .2, 0, .1, -.4), 3)
u <- matrix(0, nT + burn, k); Ti <- solve(Tm)
for (t in 2:(nT + burn))
  u[t, ] <- e[t, ] + Ti %*% (Ph %*% u[t-1, ] - Th %*% e[t-1, ])
u <- u[-(1:burn), ]
x1 <- as.numeric(arima.sim(list(ar = .7), nT))
x2 <- rnorm(nT)
w <- cbind(z[, 1] + .5 * x1 + c(0, .8 * x1[-nT]), z[, 2] - .3 * x1 + .4 * x2)
d <- data.frame(y1 = z[, 1], y2 = z[, 2], y3 = z[, 3], x1, x2, w1 = w[, 1], w2 = w[, 2],
  u1 = u[, 1], u2 = u[, 2], u3 = u[, 3])
write.csv(format(d, digits = 17), "mts_varma_data.csv", row.names = FALSE, quote = FALSE)
d <- as.matrix(read.csv("mts_varma_data.csv"))
z <- unname(d[, 1:3]); z2 <- unname(d[, 1:2]); xx <- unname(d[, 4:5]); w <- unname(d[, 6:7]); u <- unname(d[, 8:10])

# ---- series 2: seasonal moving average of period 4 -------------------------
n4 <- 200
e <- matrix(rnorm((n4 + 10) * 2), ncol = 2)
t1 <- matrix(c(.5, .2, 0, .3), 2); t4 <- matrix(c(.6, 0, .2, .4), 2)
s <- matrix(0, n4 + 10, 2)
for (t in 6:(n4 + 10))
  s[t, ] <- e[t, ] - t1 %*% e[t-1, ] - t4 %*% e[t-4, ] + t1 %*% t4 %*% e[t-5, ]
s <- s[-(1:10), ]
write.csv(format(data.frame(s1 = s[, 1], s2 = s[, 2]), digits = 17),
          "mts_varma_seasonal.csv", row.names = FALSE, quote = FALSE)
s <- unname(as.matrix(read.csv("mts_varma_seasonal.csv")))

ll <- function(res, sig) {
  n <- nrow(res); kk <- ncol(res); S <- crossprod(res) / n
  -n / 2 * (kk * log(2 * pi) + log(det(S)) + kk)
}
keep <- function(m) list(Ph0 = m$Ph0, Phi = m$Phi, Theta = m$Theta, secoef = m$secoef,
  Sigma = m$Sigma, aic = m$aic, bic = m$bic, loglik = ll(m$residuals), n = nrow(m$residuals),
  last = tail(m$residuals, 1))
out <- list(versions = list(R = R.version.string, MTS = as.character(packageVersion("MTS"))))

m11 <- quiet(VARMA(z2, p = 1, q = 1)); out$varma11 <- keep(m11)
out$varma11_pred <- quiet(VARMApred(m11, h = 4))[c("pred", "se.err")]
m21 <- quiet(VARMA(z2, p = 2, q = 1)); out$varma21 <- keep(m21)
m01 <- quiet(VARMA(z2, p = 0, q = 1)); out$varma01 <- keep(m01)
out$psi <- quiet(PSIwgt(Phi = m21$Phi, Theta = m21$Theta, lag = 6))$psi.weight
out$cov <- quiet(VARMAcov(Phi = m11$Phi, Theta = m11$Theta, Sigma = m11$Sigma, lag = 3, trun = 400))[c("autocov", "ccm")]

out$kronid <- quiet(Kronid(z, plag = 4))
kf <- quiet(Kronfit(z, c(1, 1, 2)))
out$kronfit <- c(kf[c("Phi", "Theta", "Ph0", "Sigma", "aic", "bic", "coef", "secoef")],
  list(loglik = ll(kf$residuals), n = nrow(kf$residuals)))
out$scmid <- quiet(SCMid(u, maxp = 3, maxq = 3))
out$scmid_h1 <- quiet(SCMid(z2, maxp = 2, maxq = 2, h = 1, crit = .1))
s2 <- quiet(SCMid2(z, maxp = 2, maxq = 1)); out$scmid2 <- s2
ord <- matrix(c(1, 0, 1, 0, 1, 1), 3)
sf <- quiet(SCMfit(u, ord, c(1, 2, 3)))
out$scmfit <- c(sf[intersect(names(sf), c("Phi", "Theta", "Tmtx", "Ph0", "cnst", "Sigma", "aic", "bic",
  "coef", "secoef", "SCMpar", "seSCMpar", "Ph0"))], list(loglik = ll(sf$residuals), n = nrow(sf$residuals)))
out$eccm <- quiet(Eccm(z, maxp = 4, maxq = 4))[c("pEccm", "vEccm")]
out$eccm_mean <- quiet(Eccm(z2, maxp = 3, maxq = 3, include.mean = TRUE))["pEccm"]
out$eccm_fwd <- quiet(Eccm(z2, maxp = 3, maxq = 3, include.mean = TRUE, rev = FALSE))["pEccm"]

sv <- quiet(sVARMA(s, order = c(0, 0, 1), sorder = c(0, 0, 1), s = 4, include.mean = FALSE))
out$svarma <- c(sv[intersect(names(sv), c("regPhi", "seaPhi", "regTheta", "seaTheta", "Ph0", "Sigma", "aic",
  "bic", "coef", "secoef", "Theta"))], list(loglik = ll(sv$residuals), n = nrow(sv$residuals)))

sw <- quiet(sVARMA(s, order = c(0, 0, 1), sorder = c(0, 0, 1), s = 4, include.mean = FALSE, switch = TRUE))
out$svarma_switch <- c(sw[c("regTheta", "seaTheta", "secoef", "Sigma")],
  list(loglik = ll(sw$residuals), n = nrow(sw$residuals)))
# sVARMA conditions on the first 5 residuals of univariate seasonal fits
out$svarma_start <- sapply(1:2, function(j) as.numeric(residuals(arima(s[, j], order = c(0, 0, 1),
  seasonal = list(order = c(0, 0, 1), period = 4)))[1:5]))

out$varxorder <- quiet(VARXorder(w, xx, maxp = 4, maxm = 3))
vx <- quiet(VARX(w, 1, xx, 1)); out$varx <- vx[intersect(names(vx), c("coef", "se.coef", "Sigma", "Phi", "beta", "Ph0"))]
# REGts keeps every coefficient within 1.3 to 1.5 of se.par around par; the
# default pair (two-step estimates) binds here, so a wide one is passed
m1 <- quiet(Mlm(w, xx, constant = TRUE, output = FALSE))
m2 <- quiet(VAR(m1$residuals, 2, include.mean = FALSE, output = FALSE))
rg <- quiet(REGts(w, 2, xx, par = c(m1$beta, m2$coef), fixed = matrix(1, 7, 2),
  se.par = 20 * c(m1$se.beta, m2$secoef)))
out$regts <- c(rg[c("beta", "se.beta", "Phi", "se.Phi", "Sigma")], list(loglik = ll(rg$residuals), n = nrow(rg$residuals)))
vr <- quiet(VAR(z2, 2))
out$vmiss <- list(Phi = vr$Phi, Ph0 = vr$Ph0, Sigma = vr$Sigma,
  full = as.numeric(quiet(Vmiss(z2, vr$Phi, vr$Sigma, 50, vr$Ph0))),
  partial = as.numeric(quiet(Vpmiss(z2, vr$Phi, vr$Sigma, 120, mdx = c(0, 1), vr$Ph0))))
H <- cbind(c(1, 1, 1, 0, 0), c(0, 0, 0, 1, 1), c(1, 0, 0, 1, 0))
fx <- unname(d[, 1:5])
hf <- quiet(hfactor(fx, H, 2)); out$hfactor <- hf[c("Omega", "F", "Psi")]
out$hfactor$F <- head(hf$F, 5)
set.seed(12)
pan <- matrix(rnorm(12 * 30), 12); ap <- quiet(apca(pan, 2))
out$apca <- list(panel = pan, sdev = as.numeric(ap$sdev), factors = unname(ap$factors), loadings = unname(ap$loadings))
write_json(out, "mts_varma.json", digits = 17, auto_unbox = TRUE, matrix = "rowmajor", pretty = FALSE)
