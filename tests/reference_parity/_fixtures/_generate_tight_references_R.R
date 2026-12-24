# R references rerun until they have converged, for
# tests/reference_parity/test_tight_references_parity.py.
#
# The other generators run the packages as they come. Many stop an optimiser
# or a root search early and offer no argument to change it. Here the same
# package functions run on the same data with a tight optim() / uniroot() in
# their scope (_tight_reference_helpers.R), with the package's own tolerance
# arguments where it has them, or, where the search is in compiled code, the
# package's own criterion is polished from the point it returned.
#
#   Rscript tests/reference_parity/_fixtures/_generate_tight_references_R.R
#   (from the repository root; about three minutes)
# Requires: evir, ismev, evd, extRemes, lmom, copula, sn, MASS, ghyp, rrcov,
#   multimode, laGP, sensitivitymult, weightedRank, ivmodel, np, rkriging, BMA,
#   numDeriv, jsonlite.
here <- "tests/reference_parity/_fixtures"
source(file.path(here, "_tight_reference_helpers.R"))
suppressMessages({
  library(evir); library(ismev); library(evd); library(extRemes); library(lmom)
  library(copula); library(sn); library(MASS); library(ghyp); library(rrcov)
  library(multimode); library(laGP); library(sensitivitymult); library(weightedRank)
  library(ivmodel); library(np); library(rkriging); library(BMA); library(jsonlite)
})
options(np.messages = FALSE, digits = 17)
n <- function(v) as.numeric(unlist(v))
fx <- function(f) fromJSON(file.path(here, f))
rd <- function(f, ...) read.csv(file.path(here, f), ...)
quiet <- function(e) suppressWarnings(suppressMessages(e))
out <- list()

# ---- stats::fisher.test -------------------------------------------------
fisher <- with_routines(stats::fisher.test, uniroot = tight_uniroot)
d <- rd("inference_dec20.csv")
ci <- function(...) { r <- fisher(d$d, d$b, ...); c(n(r$estimate), n(r$conf.int)) }
small <- matrix(c(3, 1, 2, 6), 2)
r <- fisher(small)
out$fisher <- list(two = ci(), ci90 = ci(conf.level = 0.90),
                   small = c(n(r$estimate), n(r$conf.int)))

# ---- extreme values ------------------------------------------------------
for (p in c("evir", "ismev", "evd", "extRemes")) tighten(p, optim = tight_optim)
x <- fx("evt_parity.json")$x
m <- evir::gpd(x, threshold = 1.5)
out$gpd <- list(est = n(m$par.ests),
                risk = unname(evir::riskmeasures(m, c(.5, .9, .95, .99))))
block <- matrix(x, 20)
mx <- apply(block, 2, max)
top <- t(apply(block, 2, function(z) sort(z, decreasing = TRUE)[1:4]))
rl <- function(tab, r) {
  k <- ismev::rlarg.fit(tab, r = r, show = FALSE, method = "BFGS", maxit = 1e5)
  list(est = n(k$mle), se = n(k$se), nllh = k$nllh)
}
holes <- top; holes[4, 3:4] <- NA
out$rlarg <- list(r1 = rl(top, 1), r2 = rl(top, 2), r4 = rl(top, 4),
                  missing = rl(holes, 4))
fe <- extRemes::fevd(x, threshold = 1.5, type = "PP", time.units = "250/year")
out$pp <- list(est = n(fe$results$par), nllh = n(fe$results$value),
               se = n(sqrt(diag(solve(fe$results$hessian)))))
# The GEV by L-moments: pelgev solves for the shape with a rational
# approximation; here lmom's own L-skewness of the law is inverted.
lam <- lmom::samlmu(mx)
start <- lmom::pelgev(lam)
k <- tight_uniroot(function(k) lmom::lmrgev(c(0, 1, k), 3)[3] - lam[3],
                   start[3] + c(-.01, .01))$root
unit <- lmom::lmrgev(c(0, 1, k), 2)
scale <- lam[2] / unit[2]
out$gev_pwm <- n(c(lam[1] - scale * unit[1], scale, k))
# Return levels. evd reads the ends of a profile interval off a linear
# interpolation on a mesh; here they are roots of evd's own profile, refitted
# at each value of the level.
fg <- evd::fgev(mx, prob = 1 / 20)
fp <- evd::fpot(x, 1.5, npp = 250, mper = 20)
ends <- function(fit, dev, at, step) {
  rise <- function(v) dev(v) - deviance(fit) - qchisq(.95, 1)
  c(tight_uniroot(rise, c(at - step[1], at))$root, tight_uniroot(rise, c(at, at + step[2]))$root)
}
dg <- function(v) deviance(quiet(evd::fgev(mx, prob = 1 / 20, quantile = v)))
dp <- function(v) deviance(quiet(evd::fpot(x, 1.5, npp = 250, mper = 20, rlevel = v)))
out$fgev <- list(est = n(fg$estimate), se = n(fg$std.err), ci = ends(fg, dg, n(fg$estimate)[1], c(1, 2)))
out$fpot <- list(est = n(fp$estimate), se = n(fp$std.err), ci = ends(fp, dp, n(fp$estimate)[1], c(2, 5)))

# ---- MASS::fitdistr (gamma): calls stats::optim by its full name ----------
J <- fx("fitdistr_mass.json")
optim_was <- stats::optim
tighten_stats(optim = tight_optim)
f <- quiet(fitdistr(J$data$gamma, "gamma"))
tighten_stats(optim = optim_was)
out$fitdistr_gamma <- list(est = n(f$estimate), se = n(f$sd))

# ---- copula::fitCopula ----------------------------------------------------
tighten("copula", optim = tight_optim)
C <- fx("copula_parity.json")
start <- list(gaussian = normalCopula(.5), t = tCopula(.4, df = 4),
              clayton = claytonCopula(1.5), gumbel = gumbelCopula(1.8),
              frank = frankCopula(4), joe = joeCopula(2))
two <- function(v) matrix(n(v), ncol = 2)
out$copula <- lapply(setNames(names(start), names(start)), function(k) {
  f <- quiet(fitCopula(start[[k]], pobs(two(C$fits[[k]]$x)), method = "mpl",
                       optim.method = "BFGS"))
  list(est = n(coef(f)), loglik = n(logLik(f)))
})
f <- fitCopula(gumbelCopula(1.5), two(C$ml$u), method = "ml", optim.method = "BFGS")
out$copula_ml <- list(est = n(coef(f)), se = n(sqrt(f@var.est)), loglik = n(logLik(f)))
f <- fitCopula(normalCopula(dim = 3, dispstr = "un"),
               pobs(matrix(n(C$tri$x), ncol = 3)), method = "mpl", optim.method = "BFGS")
out$copula_tri <- list(est = n(coef(f)), loglik = n(logLik(f)))

# ---- sn::selm -------------------------------------------------------------
tight_nlminb <- function(start, objective, gradient = NULL, hessian = NULL, ...,
                         control = list(), lower = -Inf, upper = Inf) {
  r <- stats::nlminb(start, objective, gradient, hessian, ..., control = control,
                     lower = lower, upper = upper)
  nm <- names(r$par)
  obj <- function(p) { names(p) <- nm; objective(p, ...) }
  r$par[] <- polish(n(r$par), obj)
  r$objective <- obj(n(r$par))
  r
}
tighten("sn", nlminb = tight_nlminb)
y <- fx("skew_t_parity.json")$y
for (fam in c("ST", "SN")) {
  s <- selm(y ~ 1, family = fam)
  out[[fam]] <- list(dp = n(coef(s, "DP", vector = TRUE)), loglik = n(logLik(s)),
                     se = n(sqrt(diag(slot(s, "param.var")$dp))))
}

# ---- ghyp: tail measures at the maximum ------------------------------------
tighten("ghyp", optim = tight_optim)
x <- rd("risk_tail_returns.csv")$r
s <- quiet(stepAIC.ghyp(x, dist = c("hyp", "NIG", "t"), symmetric = NULL, silent = TRUE,
                        control = list(maxit = 10000, reltol = 1e-15)))
out$ghyp <- list(
  names = sapply(s$all.models, function(f) paste(ghyp.name(f, abbr = TRUE, skew.attr = TRUE))),
  loglik = sapply(s$all.models, function(f) n(logLik(f))),
  var01 = sapply(s$all.models, function(f) qghyp(0.01, f)),
  es01 = sapply(s$all.models, function(f) ESghyp(0.01, f, distr = "return")))

# ---- rrcov::CovMMest, tighter controls ---------------------------------------
xr <- fx("robust_cov_parity.json")$x
k <- CovMMest(xr, control = CovControlMMest(maxiter = 5000, tolSolve = 1e-14,
  sest = CovControlSest(eps = 1e-15, maxiter = 2000, method = "sdet")))
out$mm <- list(center = n(k@center), cov = n(k@cov))

# ---- multimode::bw.crit on a finer grid ---------------------------------------
z <- rd("np_semi_data.csv")$z
out$bw_crit <- sapply(1:3, function(k) bw.crit(z, k, tol = 1e-12, n = 2^18))

# ---- smooth.spline: its criterion polished in spar -----------------------------
s <- rd("smooth_basis_data.csv")
sel <- function(...) {
  f0 <- smooth.spline(s$x, s$y, ...)
  crit <- function(p) smooth.spline(s$x, s$y, ..., spar = p)$cv.crit
  smooth.spline(s$x, s$y, ..., spar = polish(f0$spar, crit))$lambda
}
p8 <- tight_uniroot(function(p) smooth.spline(s$x, s$y, spar = p)$df - 8, c(.1, 1.4))$root
out$spline <- list(gcv = sel(), gcv_weights = sel(w = s$w),
                   df8 = smooth.spline(s$x, s$y, spar = p8)$lambda)

# ---- laGP: its log posterior (llikGP) polished at the local designs --------------
L <- fx("local_gp_R.json")
G <- rd("local_gp_R_data.csv")
Xg <- as.matrix(G[, c("a", "b")]); new <- as.matrix(L$new)
local_mode <- function(case, i) {
  ref <- L[[case]]; rows <- n(ref$design[i, ]); both <- grepl("nugget", case)
  make <- function(p) newGP(Xg[rows, ], G$y[rows], d = exp(p[1]),
                            g = if (both) exp(p[2]) else 1e-4, dK = TRUE)
  nl <- function(p) {
    gp <- make(p); on.exit(deleteGP(gp))
    -llikGP(gp, dab = L$lengthscale$ab, gab = if (both) L$nugget$ab else c(0, 0))
  }
  p <- log(c(ref$d[i], if (both) ref$g[i]))
  top <- L$lengthscale$max
  p <- if (ref$d[i] < top * (1 - 1e-6)) polish(p, nl) else replace(p, 1, log(top))
  gp <- make(p); on.exit(deleteGP(gp))
  q <- predGP(gp, new[i, , drop = FALSE], lite = TRUE)
  # aGP reports the variance of the t predictive law, predGP its squared scale
  c(exp(p[1]), if (both) exp(p[2]) else 1e-4, q$mean, q$s2 * q$df / (q$df - 2))
}
out$laGP <- lapply(setNames(nm = c("alc", "nn", "alc_nugget", "nn_nugget")),
                   function(case) t(sapply(1:4, function(i) local_mode(case, i))))

# ---- Rosenbaum's packages ----------------------------------------------------
# senmCI bisects senm's deviate itself; its ends are roots of that deviate.
S <- rd("rosenbaum_mstat_data.csv"); S <- S[S$design == "sets", ]
root <- function(q, alternative, ...) tight_uniroot(function(tau)
  senm(S$y, S$z, S$mset, tau = tau, alternative = alternative, ...)$deviate - q, c(-1, 4))$root
z2 <- qnorm(.975); z1 <- qnorm(.95)
both <- function(...) c(root(0, "greater", ...), root(0, "less", ...))
out$senmci <- list(
  g1 = list(estimate = both(), ci = c(root(z2, "greater"), root(z2, "less"))),
  inner = list(estimate = both(gamma = 1.5, inner = .5),
               ci = c(root(z2, "greater", gamma = 1.5, inner = .5), root(z2, "less", gamma = 1.5, inner = .5))),
  one_sided = c(root(z1, "greater", gamma = 1.5), root(z1, "less", gamma = 1.5)))
tighten("weightedRank", uniroot = tight_uniroot)
h <- as.matrix(rd("rosenbaum_itos_hdl.csv"))
wr <- list()
for (phi in c("wilc", "quade", "u868", "u878")) for (g in 1:2) {
  r <- wgtRankCI(h, phi = phi, gamma = g, alternative = "twosided", eps = 1e-9)
  wr[[paste(phi, g)]] <- list(estimate = n(r$estimate), ci = n(r$confidence))
}
out$wgtRankCI <- wr

# ---- ivmodel::CLR ----------------------------------------------------------
tighten("ivmodel", uniroot = tight_uniroot)
w <- rd("rd_iv_ivw.csv")
m <- ivmodel(Y = w$y, D = w$d, Z = as.matrix(w[, c("z1", "z2", "z3")]), X = as.matrix(w[, c("x1", "x2")]))
out$clr_ci <- n(CLR(m, beta0 = 0)$ci)

# ---- np: bandwidth searches with tight tolerances -------------------------------
K <- fx("np_kernel_np.json")
e <- rd("np_kernel_data.csv"); e$u <- factor(e$u); e$o <- ordered(e$o)
X <- e[, c("a", "b", "u", "o")]
sel <- list()
for (r in c("lc", "ll")) for (m in c("cv.ls", "cv.aic")) {
  set.seed(7)
  b <- npregbw(xdat = X, ydat = e$y, regtype = r, bwmethod = m, nmulti = 3,
               tol = 1e-12, ftol = 1e-15, small = 1e-12)
  sel[[paste(r, m)]] <- b$bw
}
# Powell's search still stops 3e-5 short in the local linear case. The
# leave-one-out criterion rebuilt from np's own kernel weights:
loo <- function(Xd, cont, y) function(h) {
  b <- npregbw(xdat = Xd, ydat = y, regtype = "ll", bws = h, bandwidth.compute = FALSE)
  W <- npksum(bws = b, txdat = Xd, return.kernel.weights = TRUE)$kw
  Z <- cbind(1, as.matrix(Xd[, cont]))
  mean(sapply(seq_along(y), function(i) {
    w <- W[, i]; w[i] <- 0
    y[i] - sum(Z[i, ] * solve(crossprod(Z * w, Z), crossprod(Z * w, y)))
  })^2)
}
crit <- loo(X, c("a", "b"), e$y)
sel[["ll cv.ls fval"]] <- crit(K$reg_select[["ll cv.ls"]]$bw)
sel[["ll cv.ls"]] <- polish(K$reg_select[["ll cv.ls"]]$bw, crit)
# the model of Stata's npregress: two continuous regressors, Gaussian kernel
line <- grep("^cv[|,]|^cv ", readLines(file.path(here, "np_kernel_stata.csv")), value = TRUE)
st <- as.numeric(sub(".*[|, ]", "", line))
crit2 <- loo(e[, c("a", "b")], c("a", "b"), e$y)
best <- polish(st, crit2)
out$np <- list(select = sel, stata_model = list(bw = best, at_best = crit2(best), stata = st, at_stata = crit2(st)))
set.seed(7)
b <- npcdistbw(ydat = e$y, xdat = e[, c("a", "u")], nmulti = 3, do.full.integral = TRUE,
               tol = 1e-12, ftol = 1e-15, small = 1e-12)
# and its criterion, the integrated squared error of the leave-one-out
# distribution function, rebuilt from np's kernel weights and polished
Xc <- e[, c("a", "u")]
above <- outer(e$y, e$y, "<=")                # 1(y_i <= y_j)
cdf_crit <- function(h) {
  bx <- npregbw(xdat = Xc, ydat = e$y, bws = h[2:3], bandwidth.compute = FALSE)
  W <- npksum(bws = bx, txdat = Xc, return.kernel.weights = TRUE)$kw
  diag(W) <- 0
  P <- pnorm(outer(e$y, e$y, function(yl, yj) (yj - yl) / h[1]))
  D <- (above - crossprod(W, P) / colSums(W))^2
  diag(D) <- 0
  mean(D)
}
out$np$cdf <- list(bw = polish(c(b$ybw, b$xbw), cdf_crit), fval = b$fval,
                   at_fval = cdf_crit(c(b$ybw, b$xbw)))
b <- npcdistbw(ydat = e$y, xdat = e[, c("a", "u")], bws = K$cden_select$cdf$bw, bandwidth.compute = FALSE)
out$np$q30 <- fitted(npqreg(b, tau = .3, tol = 1e-14, small = 1e-14))[1:12]

# ---- rkriging: nugget stated, and a search that converges -----------------------
kr <- fx("joseph_doe_R.json")$kriging
take <- function(f) {
  p <- Get.Kriging.Parameters(f); q <- Predict.Kriging(f, kr$test)
  list(lengthscale = p$lengthscale, nu2 = p$nu2, sigma2 = p$sigma2, mu = p$mu, mean = q$mean, sd = q$sd)
}
kp <- list(type = "Gaussian", lengthscale = .1, lengthscale.lower.bound = .01, lengthscale.upper.bound = 1)
nl <- list(algorithm = "NLOPT_LN_BOBYQA", maxeval = 5000)
kp2 <- kp; kp2$lengthscale <- .05
out$kriging <- list(
  nugget6 = take(Fit.Kriging(kr$x, kr$y, nugget = 1e-6, kernel.parameters = kp, nlopt.parameters = nl)),
  noisy = take(Fit.Kriging(kr$noisy$x, kr$noisy$y, interpolation = FALSE, kernel.parameters = kp2, nlopt.parameters = nl)))

# ---- BMA::bic.glm with converged IRLS ----------------------------------------
tighten_stats(glm.control = function(epsilon = 1e-14, maxit = 200, trace = FALSE)
  list(epsilon = 1e-14, maxit = 200, trace = FALSE))
g <- rd("bayes_bma.csv")
rhs <- paste(paste0("x", 1:9), collapse = "+")
one <- function(y, fam) {
  f <- quiet(bic.glm(as.formula(paste(y, "~", rhs)), data = g, glm.family = fam, OR = 20))
  list(postprob = f$postprob, postmean = n(f$postmean), postsd = n(f$postsd),
       condpostsd = n(f$condpostsd), bic = f$bic)
}
out$bicglm <- list(logit = one("yb", binomial()), poisson = one("yc", poisson()),
                   gamma_log = one("yg", Gamma(link = "log")), gamma_inverse = one("yg", Gamma()))

pk <- c("evir", "ismev", "evd", "extRemes", "lmom", "copula", "sn", "MASS", "ghyp", "rrcov",
        "multimode", "laGP", "sensitivitymult", "weightedRank", "ivmodel", "np", "rkriging", "BMA", "numDeriv")
out$versions <- c(list(R = R.version.string), sapply(pk, function(p) as.character(packageVersion(p)), simplify = FALSE))
write(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE, null = "null"),
      file.path(here, "tight_references_R.json"))
