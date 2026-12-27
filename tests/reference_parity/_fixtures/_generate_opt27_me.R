# Reference numbers for tests/reference_parity/test_opt27_me_R_parity.py.
# glmmTMB, ordinal::clmm and nlme as black boxes, on _fixtures/opt27_me.csv.
# Run from the repository root: Rscript <this file>
suppressMessages({library(glmmTMB); library(ordinal); library(nlme); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fx, "opt27_me.csv"))
d$fo <- factor(d$yor, ordered = TRUE); d$fi <- factor(d$id); d$fr <- factor(d$rater)
d$fa <- factor(d$arm)
out <- list(versions = lapply(c(glmmTMB = "glmmTMB", ordinal = "ordinal", nlme = "nlme", lme4 = "lme4"),
                              function(p) as.character(packageVersion(p))))
ctl <- glmmTMBControl(optCtrl = list(iter.max = 5000, eval.max = 10000, abs.tol = 0,
                                     rel.tol = 1e-15, x.tol = 0))
fams <- list(poisson = list("ypo", poisson()), nbinomial = list("ynb", nbinom2()),
             gamma = list("yga", Gamma("log")), binomial = list("ybi", binomial()),
             gaussian = list("yli", gaussian()))
re <- c(intercept = "(1 | id)", diagonal = "diag(1 + x | id)", unstructured = "(1 + x | id)",
        slope = "(0 + x | id)", crossed = "(1 | rater) + (1 | id)",
        identity = "homdiag(1 + x | id)")
newton <- function(m) {      # nlminb stops at 1e-7 of the optimum: polish it
  p <- m$fit$par
  for (i in 1:4) { g <- m$obj$gr(p); H <- optimHess(p, m$obj$fn, m$obj$gr)
                   q <- p - solve(H, as.numeric(g))
                   if (!isTRUE(m$obj$fn(q) <= m$obj$fn(p) + 1e-9)) break
                   p <- q }
  sdr <- TMB::sdreport(m$obj, par.fixed = p)
  list(p = p, V = sdr$cov.fixed, ll = -m$obj$fn(p))
}
for (f in names(fams)) for (s in names(re)) {
  form <- as.formula(paste(fams[[f]][[1]], "~ x + z + offset(lexp) +", re[[s]]))
  m <- tryCatch(suppressWarnings(glmmTMB(form, d, family = fams[[f]][[2]], control = ctl)),
                error = function(e) NULL)
  if (is.null(m)) { message("no ", f, " ", s); next }
  nw <- tryCatch(newton(m), error = function(e) NULL)
  if (is.null(nw) || anyNA(diag(nw$V)) || any(diag(nw$V) <= 0) || any(diag(nw$V) > 100)) {
    message("on the boundary: ", f, ".", s); next }
  nm <- names(nw$p); se <- sqrt(diag(nw$V)); names(se) <- nm
  out$fits[[paste0(f, ".", s)]] <- list(
    ll = nw$ll, b = unname(nw$p[nm == "beta"]), se = unname(se[nm == "beta"]),
    theta = unname(nw$p[nm == "theta"]), disp = unname(nw$p[nm == "betadisp"]),
    se_theta = unname(se[nm == "theta"]), se_disp = unname(se[nm == "betadisp"]),
    n = nobs(m))
}
# clmm's own optimiser: tightened, it still stops at gradients of 1e-4 (recorded)
ck <- clmm.control(method = "nlminb", gradTol = 1e-10, grtol = 1e-10)
cl <- list(offset = clmm(fo ~ x + z + offset(lexp) + (1 | fi), data = d, control = ck),
           crossed = clmm(fo ~ x + z + offset(lexp) + (1 | fr) + (1 | fi), data = d, control = ck),
           probit = clmm(fo ~ x + z + offset(lexp) + (1 | fr) + (1 | fi), data = d, link = "probit", control = ck))
for (k in names(cl)) {
  m <- cl[[k]]
  out$clmm[[k]] <- list(b = unname(coef(m)), ll = as.numeric(logLik(m)), n = m$dims$n,
                        grad = max(abs(m$gradient)))
}
# x2 = 2 x - 3: which column lme4 leaves out
m <- suppressMessages(lme4::lmer(yli ~ x + z + x2 + (1 | id), d))
out$lmer_kept <- names(lme4::fixef(m))
lc <- lmeControl(tolerance = 1e-12, msTol = 1e-13, maxIter = 500, msMaxIter = 500, opt = "nlminb",
                 returnObject = TRUE, niterEM = 200)
k <- d[complete.cases(d[, c("yli", "x", "z")]), ]
for (me in c("ML", "REML")) {
  m <- lme(yli ~ x + z, random = ~ 1 | fi, weights = varIdent(form = ~ 1 | fa), data = k,
           method = me, control = lc)
  v <- summary(m)$tTable
  out$varident[[me]] <- list(ll = as.numeric(logLik(m)), b = unname(v[, 1]), se = unname(sqrt(diag(vcov(m)))),
    sd_re = sqrt(as.numeric(getVarCov(m))), sigma = m$sigma,
    ratio = as.list(coef(m$modelStruct$varStruct, unconstrained = FALSE, allCoef = TRUE)), n = nrow(k))
}
write_json(out, file.path(fx, "opt27_me_R.json"), digits = I(17), auto_unbox = TRUE)
