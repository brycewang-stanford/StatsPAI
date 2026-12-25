# Kernels, discrete kernels, degrees and bandwidth rules of the semiparametric
# estimators and tests of R np that no comparison had used (2026-12-25).
# Data: np_semi_data.csv. Run: Rscript _generate_option_gaps_np_R.R
suppressMessages({library(np); library(jsonlite)})
options(np.messages = FALSE)
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f))
d <- read.csv(file.path(here, "np_semi_data.csv"))
d$u <- factor(d$g %% 3); d$o <- ordered(d$t)
X <- d[, c("a", "w")]
out <- list(version = as.character(packageVersion("np")))
num <- function(v) unname(as.numeric(v))
for (ck in c("gaussian", "epanechnikov", "uniform")) {
  o <- list()
  bw <- function(x, h) npudensbw(data.frame(x = x), bws = h, bandwidth.compute = FALSE, ckertype = ck)
  r <- npdeneqtest(data.frame(x = d$a), data.frame(x = d$b), bw.x = bw(d$a, .4), bw.y = bw(d$b, .4), boot.num = 9)
  o$deneq <- c(r$In, r$Tn)
  m <- lm(y ~ a + w, data = d, x = TRUE, y = TRUE)
  r <- npcmstest(model = m, xdat = X, ydat = d$y, distribution = "asymptotic", ckertype = ck)
  o$cms <- list(Jn = r$Jn, In = r$In, bw = r$bws$bw)
  for (rt in c("lc", "ll")) {
    b <- npregbw(xdat = X, ydat = d$y, bws = c(2.2, 2.6), regtype = rt, bandwidth.compute = FALSE, ckertype = ck)
    o$sig[[rt]] <- sapply(1:2, function(j) npsigtest(b, boot.num = 9, index = j, pivot = FALSE)$In)
    b <- npplregbw(xdat = X, ydat = d$y, zdat = d["z"], regtype = rt, bws = matrix(c(.5, .6, .7), 3, 1),
                   bandwidth.compute = FALSE, ckertype = ck)
    o$plreg[[rt]] <- unname(coef(npplreg(b)))
  }
  b <- npscoefbw(xdat = X, ydat = d$y, zdat = d["z"], bws = .55, bandwidth.compute = FALSE, ckertype = ck)
  s <- npscoef(b, betas = TRUE)
  o$scoef <- list(coef = unname(coef(s)), fitted = num(fitted(s)))
  b <- npcdensbw(ydat = d["y"], xdat = X, bws = c(.6, 1.1, 1.3), bandwidth.compute = FALSE,
                 cxkertype = ck, cykertype = ck)
  o$cden <- num(fitted(npcdens(b)))
  b <- npudensbw(d[, c("a", "z")], bws = c(.5, .6), bandwidth.compute = FALSE, ckertype = ck)
  o$den <- num(fitted(npudens(b)))
  out$kernel[[ck]] <- o
}
# discrete regressors with every kernel of theirs
for (uk in c("aitchisonaitken", "liracine")) for (ok in c("wangvanryzin", "liracine", "racineliyan")) {
  key <- paste(uk, ok, sep = "_")
  Z <- d[, c("z", "u", "o")]
  r <- tryCatch({
    b <- npudensbw(Z, bws = c(.6, .3, .4), bandwidth.compute = FALSE, ukertype = uk, okertype = ok)
    num(fitted(npudens(b))) }, error = function(e) NULL)
  if (!is.null(r)) out$den_mixed[[key]] <- r
  r <- tryCatch({
    b <- npcdensbw(ydat = d["y"], xdat = Z, bws = c(.6, .6, .3, .4), bandwidth.compute = FALSE,
                   uxkertype = uk, oxkertype = ok)
    num(fitted(npcdens(b))) }, error = function(e) NULL)
  if (!is.null(r)) out$cden_mixed[[key]] <- r
}
# partially linear and smooth coefficient models with discrete z
b <- npplregbw(xdat = X, ydat = d$y, zdat = d[, c("z", "u", "o")], regtype = "lc",
               bws = matrix(rep(c(.6, .3, .4), each = 3), 3, 3), bandwidth.compute = FALSE)
out$plreg_mixed <- unname(coef(npplreg(b)))
b <- npscoefbw(xdat = X, ydat = d$y, zdat = d[, c("z", "u", "o")], bws = c(.6, .3, .4), bandwidth.compute = FALSE)
out$scoef_mixed <- num(fitted(npscoef(b)))
out$plreg_kernels <- c(b$ukertype, b$okertype)
# bandwidths: least-squares cross-validation and the rule of thumb of the densities
lim <- list(nmulti = 5, ftol = 1e-14, tol = 1e-10, small = 1e-10)
for (m in c("cv.ls", "cv.ml", "normal-reference")) {
  b <- do.call(npudensbw, c(list(dat = d[, c("a", "z")], bwmethod = m), if (m != "normal-reference") lim))
  out$bw_den[[m]] <- list(bw = num(b$bw), f = num(b$fval))
  b <- do.call(npcdensbw, c(list(ydat = d["y"], xdat = d["z"], bwmethod = m), if (m != "normal-reference") lim))
  out$bw_cden[[m]] <- list(ybw = num(b$ybw), xbw = num(b$xbw), f = num(b$fval))
}
# single index with the other kernel
set.seed(1)
b <- npindexbw(xdat = d[, c("a", "b", "w")], ydat = d$s, method = "ichimura", nmulti = 8,
               ckertype = "epanechnikov", optim.reltol = 1e-14, optim.abstol = 1e-14, optim.maxit = 5000)
q <- npindex(b, gradients = TRUE)
out$index <- list(beta = b$beta[-1], bw = b$bw, value = b$fval, fitted = num(fitted(q)))
write_json(out, file.path(here, "option_gaps_np_R.json"), auto_unbox = TRUE, digits = NA)
