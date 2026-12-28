# Data and R results of test_opt27_mediation_R_parity.py. Run from the
# repository root:
#   CMEDR_R=<folder of cmedR/R> Rscript tests/reference_parity/_fixtures/_generate_opt27_mediation.R
# cmedR 0.1.1 (MIT) is called as documented. It has no standard errors for its
# weighting estimators and no logit outcome in its multiply robust ones: those
# cells are composed from glm, lm and geex::m_estimate, and the composed
# functions are first checked against cmedR (stop() below).
suppressPackageStartupMessages({
  library(dplyr); library(rlang); library(tidyr); library(jsonlite)
  library(SuperLearner); library(geex); library(MASS); library(sandwich)
})
for (f in list.files(Sys.getenv("CMEDR_R"), full.names = TRUE)) {
  if (!grepl("data.R$", f)) source(f, encoding = "UTF-8-BOM")
}
fx <- "tests/reference_parity/_fixtures"
set.seed(20261227)
n <- 620
x1 <- round(rnorm(n, 3, 1.5), 5); x2 <- rbinom(n, 1, .4)
trt <- rbinom(n, 1, plogis(-1.2 + .4 * x1 - .5 * x2))
lb <- rbinom(n, 1, plogis(-1.4 + .7 * trt + .3 * x1))
m1 <- rbinom(n, 1, plogis(-1 + .8 * trt + .3 * x1 + .4 * lb))
m2 <- round(.2 + .5 * trt + .4 * m1 + .5 * lb + .3 * x1 + rnorm(n), 5)
y <- round(1 + .4 * trt + .5 * m1 + .6 * m2 + .3 * trt * m2 + .4 * lb +
  .4 * x1 - .3 * x2 + rnorm(n), 5)
yb <- rbinom(n, 1, plogis(-2.2 + .5 * trt + .5 * m1 + .4 * m2 + .2 * x1))
w <- round(rgamma(n, 2, 2) + .05, 4)
fw <- sample(0:3, n, TRUE, c(.15, .45, .25, .15))
g <- c(4, 9, 11, 30, 31, 57, 58, 90, 120, 121, 300, 7001)[
  sample(12, n, TRUE, c(5, 9, 1, 3, 3, 4, 6, 8, 2, 1, 7, 7))]
out <- list()
num <- function(v) unlist(lapply(v, function(z) as.numeric(z)[1]))

# ------------------------------------------------------ cross-fitted dmlmed
df <- data.frame(y, yb, trt, m1, m2, lb, x1, x2, w, fw, g)
C <- c("x1", "x2")
dml <- dmlmed(D = "trt", Y = "y", M = "m2", C = C, D_C_model = trt ~ x1 + x2,
  D_CM_model = trt ~ m2 + x1 + x2, Y_CDM_model = y ~ trt * (m2 + x1 + x2),
  Y_CD_model = y ~ trt * (x1 + x2), data = df, K = 4, V = 5, seed = 11,
  SL.library = "SL.glm", minimal = FALSE, censor = FALSE)
# its rows come back in another order: match them on the outcome
stopifnot(!anyDuplicated(y)); s <- dml$df2[match(y, dml$df2$y), ]
stopifnot(all(s$trt == trt))
# cmedR does not return the folds. Within one, logit P(D | C) is exactly
# linear in the covariates; three rows of a fold give its coefficients.
X <- cbind(1, x1, x2); eta <- qlogis(as.numeric(s$pi_hat_d_DC))
fold <- rep(NA_integer_, n); k <- 0L
while (anyNA(fold) && k < 4L) {
  left <- which(is.na(fold)); tri <- sample(left, 3)
  b <- tryCatch(solve(X[tri, ], eta[tri]), error = function(e) NULL)
  if (is.null(b)) next
  hit <- left[abs(eta[left] - X[left, ] %*% b) < 1e-9]
  # (two rows of one x2 group and one of another fold also fit a whole group)
  if (length(hit) < n / 5) next
  fold[hit] <- k; k <- k + 1L
}
stopifnot(k == 4L, !anyNA(fold), min(table(fold)) >= 150)
df$fold <- fold
write.csv(df, file.path(fx, "opt27_mediation.csv"), row.names = FALSE)
tab <- as.data.frame(dml$est2)
out$dml <- list(est = as.list(setNames(tab[[2]], c("ATE", "NDE", "NIE"))),
  names = tab[[1]], columns = names(tab),
  se = sapply(c("ATE", "NDE", "NIE"), function(k)
    sd(as.numeric(s[[k]])) / sqrt(n)),
  table = lapply(tab, as.character),
  # clustered: sandwich::vcovCL of the mean of cmedR's own summands (G/(G-1))
  cluster_se = sapply(c("ATE", "NDE", "NIE"), function(k) {
    v <- as.numeric(s[[k]])
    sqrt(vcovCL(lm(v ~ 1), cluster = g, type = "HC0", cadjust = TRUE)[1, 1]) }))

# ------------------------------------------------- weighted cmedR estimators
TWO <- list("m1", "m2")
r <- linmed(df, "trt", "m2", "y", C, m = 1, interaction_DM = TRUE, weights_name = "w")
out$lin_nat <- num(r[c("ATE", "NDE", "NIE", "CDE")])
r <- linmed(df, "trt", c("m1", "m2"), "y", C, m = c(1, .5), interaction_DM = TRUE,
  interaction_DC = TRUE, interaction_MC = TRUE, weights_name = "w")
out$lin_joint_x <- num(r[c("ATE", "NDE", "NIE", "CDE")])
r <- linpath(df, "trt", TWO, "y", C, interaction_DM = TRUE, interaction_DC = TRUE,
  interaction_MC = TRUE, weights_name = "w")
out$lin_paths_x <- c(ATE = r$ATE, unlist(r$PSE))
for (nm in c("lin", "logit")) {
  fl <- lb ~ trt + x1 + x2
  r <- rwrlite(df, "trt", C, m = 1, Y_formula = y ~ trt * m2 + lb + x1 + x2,
    M_formula = m2 ~ trt + x1 + x2, L_formula_list = list(fl), weights = df$w)
  if (nm == "lin") out$rwr <- num(r[c("OE", "IDE", "IIE", "CDE")])
}
rob <- function(tag, censor) {
  a <- list(base_weights_name = "w", censor = censor)
  r <- do.call(ipwmed, c(list(df, "trt", c("m1", "m2"), "y", trt ~ x1 + x2,
    trt ~ m1 + m2 + x1 + x2), a))
  out[[paste0("ipw_nat_", tag)]] <<- num(r[c("ATE", "NDE", "NIE")])
  r <- do.call(ipwpath, c(list(df, "trt", TWO, "y", C), a))
  out[[paste0("ipw_paths_", tag)]] <<- c(ATE = r$ATE, unlist(r$PSE))
  r <- do.call(ipwcde, c(list(df, "trt", "m1", "y", m = 1, trt ~ x1 + x2,
    m1 ~ trt + x1 + x2), a))
  out[[paste0("ipw_cde_", tag)]] <<- c(CDE = r$CDE)
  qb <- quasibinomial
  md <- glm(trt ~ x1 + x2, qb, df, weights = w)
  ml <- glm(lb ~ trt + x1 + x2, qb, df, weights = w)
  mm <- glm(m1 ~ trt + lb + x1 + x2, qb, df, weights = w)
  r <- do.call(ipwvent, c(list(df, "trt", "m1", "lb", "y", md, ml, mm), a))
  out[[paste0("ipw_vent_", tag)]] <<- num(r[c("ATE", "IDE", "IIE")])
}
rob("none", FALSE); rob("cens", TRUE)

# integer weights: cmedR on the replicated rows (its multiply robust
# functions take no weights)
big <- df[rep(seq_len(n), df$fw), ]
mr <- function(data, ...) {
  r <- mrmed(D = "trt", Y = "y", M = list("m2"), C = C, D_C_model = trt ~ x1 + x2,
    D_CM_model = trt ~ m2 + x1 + x2, data = data, censor = FALSE, ...)
  v <- as.data.frame(r[[grep("^est", names(r))[1]]])
  setNames(as.numeric(v[1, ]), sub("\\(.*", "", names(v)))
}
out$mr_fw <- mr(big, Y_CD_model = y ~ trt + x1 + x2, Y_CDM_model = y ~ trt * m2 + x1 + x2)
out$mr_noint <- mr(df, Y_CD_model = y ~ trt + x1 + x2, Y_CDM_model = y ~ trt + m2 + x1 + x2)
r <- mrpath(D = "trt", Y = "y", M = TWO, C = C, data = big, interaction_DM = TRUE,
  censor = FALSE)
out$mrpath_fw <- c(ATE = r$ATE, unlist(r$PSE))

# ---------------------------------------------- composed multiply robust score
ctl <- glm.control(epsilon = 1e-15, maxit = 100)
composed <- function(yv, link, tmle = FALSE, bounds = NULL, normalize = FALSE,
                     wt = rep(1, n)) {
  d <- df; d$Y <- d[[yv]]; d$wt <- wt / mean(wt)
  fam <- if (link == "logit") quasibinomial() else gaussian()
  cut <- function(p) if (is.null(bounds)) p else pmin(pmax(p, bounds[1]), bounds[2])
  at <- function(m, a) { nd <- d; nd$trt <- a; predict(m, nd, type = "response") }
  p <- cut(fitted(glm(trt ~ x1 + x2, quasibinomial, d, weights = wt, control = ctl)))
  e <- cut(fitted(glm(trt ~ m1 + m2 + x1 + x2, quasibinomial, d, weights = wt, control = ctl)))
  my <- glm(Y ~ trt * (m1 + m2) + x1 + x2, fam, d, weights = wt, control = ctl)
  A <- d$trt; pa <- cbind(1 - p, p); lo <- min(d$Y); sp <- diff(range(d$Y))
  move <- function(target, init, h) {
    f <- pmin(pmax((init - lo) / sp, 1e-6), 1 - 1e-6)
    m <- glm((target - lo) / sp ~ 1, quasibinomial, offset = qlogis(f), weights = h,
      control = ctl)
    lo + sp * plogis(qlogis(f) + coef(m))
  }
  one <- function(a, b) {
    mu <- at(my, a); d$nu <- mu
    v <- at(glm(nu ~ trt + x1 + x2, fam, d, weights = wt, control = ctl), b)
    h1 <- (A == a) / pa[, b + 1] * (if (a != b) (1 - e) / e else 1)
    h2 <- (A == b) / pa[, b + 1]
    if (normalize) { h1 <- h1 / weighted.mean(h1, d$wt); h2 <- h2 / weighted.mean(h2, d$wt) }
    if (tmle) { mu <- move(d$Y, mu, h1 * d$wt); v <- move(mu, v, h2 * d$wt) }
    list(e = weighted.mean(if (tmle) v else h1 * (d$Y - mu) + h2 * (mu - v) + v, d$wt),
      s = h1 * (d$Y - mu) + h2 * (mu - v) + v)
  }
  k <- list(one(1, 1), one(1, 0), one(0, 0))
  eff <- function(i, j) {
    phi <- ((k[[i]]$s - k[[i]]$e) - (k[[j]]$s - k[[j]]$e)) * d$wt
    G <- length(unique(g))
    c(est = k[[i]]$e - k[[j]]$e, se = sqrt(sum(phi^2)) / n,
      cluster_se = sqrt(sum(rowsum(phi, g)^2) * G / (G - 1)) / n)
  }
  list(NIE = eff(1, 2), NDE = eff(2, 3), TE = eff(1, 3))
}
chk <- mrmed(D = "trt", Y = "y", M = list("m1", "m2"), C = C, D_C_model = trt ~ x1 + x2,
  D_CM_model = trt ~ m1 + m2 + x1 + x2, Y_CD_model = y ~ trt + x1 + x2,
  Y_CDM_model = y ~ trt * (m1 + m2) + x1 + x2, data = df, censor = FALSE)
v <- as.numeric(as.data.frame(chk[[grep("^est", names(chk))[1]]])[1, ])
mine <- composed("y", "linear")
stopifnot(abs(v / c(mine$TE["est"], mine$NDE["est"], mine$NIE["est"]) - 1) < 1e-7)
out$c_logit <- composed("yb", "logit")
out$c_logit_w <- composed("yb", "logit", wt = df$w)
out$c_tmle <- composed("y", "linear", tmle = TRUE)
out$c_tmle_logit_w <- composed("yb", "logit", tmle = TRUE, wt = df$w)
out$c_bounds <- composed("y", "linear", bounds = c(.3, .7))
out$c_normalize <- composed("y", "linear", normalize = TRUE)
out$c_normalize_w <- composed("y", "linear", normalize = TRUE, wt = df$w)
out$c_w <- composed("y", "linear", wt = df$w)

# ------------------------------- sandwich of the weighting estimator (geex)
ipw_se <- function(wt, units) {
  d <- df; d$wt <- wt; d$id <- units
  p0 <- glm(trt ~ x1 + x2, quasibinomial, d, weights = wt, control = ctl)
  p1 <- glm(trt ~ m1 + x1 + x2, quasibinomial, d, weights = wt, control = ctl)
  p2 <- glm(trt ~ m1 + m2 + x1 + x2, quasibinomial, d, weights = wt, control = ctl)
  ef <- function(data) {
    X0 <- cbind(1, data$x1, data$x2); X1 <- cbind(1, data$m1, data$x1, data$x2)
    X2 <- cbind(1, data$m1, data$m2, data$x1, data$x2)
    A <- data$trt; Y <- data$y; W <- data$wt
    function(theta) { th <- theta
      p <- plogis(X0 %*% th[1:3]); a <- plogis(X1 %*% th[4:7]); b <- plogis(X2 %*% th[8:12])
      c(colSums(W * X0 * c(A - p)), colSums(W * X1 * c(A - a)), colSums(W * X2 * c(A - b)),
        sum(W * (1 - A) / (1 - p) * (Y - th[13])), sum(W * A / p * (Y - th[14])),
        sum(W * A * (1 - a) / (a * (1 - p)) * (Y - th[15])),
        sum(W * A * (1 - b) / (b * (1 - p)) * (Y - th[16])))
    }
  }
  A <- d$trt; hm <- function(v) weighted.mean(d$y, v * wt)
  th <- c(coef(p0), coef(p1), coef(p2), hm((1 - A) / (1 - fitted(p0))), hm(A / fitted(p0)),
    hm(A * (1 - fitted(p1)) / (fitted(p1) * (1 - fitted(p0)))),
    hm(A * (1 - fitted(p2)) / (fitted(p2) * (1 - fitted(p0)))))
  m <- m_estimate(ef, d, units = "id", compute_roots = FALSE, roots = unname(th))
  V <- vcov(m)[13:16, 13:16]; e <- th[13:16]
  R <- rbind(NIE = c(0, 1, 0, -1), NDE = c(-1, 0, 0, 1), TE = c(-1, 1, 0, 0),
    direct = c(-1, 0, 0, 1), via_M2 = c(0, 0, 1, -1), via_M1 = c(0, 1, -1, 0))
  G <- length(unique(units))
  list(est = setNames(as.list(drop(R %*% e)), rownames(R)), se = as.list(sqrt(diag(R %*% V %*% t(R)))),
    G = G)
}
out$se_plain <- ipw_se(rep(1, n), seq_len(n))
out$se_w <- ipw_se(df$w, seq_len(n))
out$se_w_cluster <- ipw_se(df$w, g)

# -------------------------- sandwich of the weighted linear effects (geex)
lin_se <- function(wt, units, logit) {
  d <- df; d$wt <- wt / mean(wt); d$id <- units
  mu <- c(weighted.mean(d$x1, wt), weighted.mean(d$x2, wt))
  d$c1 <- d$x1 - mu[1]; d$c2 <- d$x2 - mu[2]
  fam <- if (logit) quasibinomial() else gaussian()
  ml <- glm(lb ~ trt + c1 + c2, fam, d, weights = wt, control = ctl)
  d$r <- d$lb - fitted(ml)
  mm <- lm(m2 ~ trt + c1 + c2, d, weights = wt)
  my <- lm(y ~ trt * m2 + r + c1 + c2, d, weights = wt)
  b <- coef(my)[c("(Intercept)", "trt", "m2", "trt:m2", "r", "c1", "c2")]
  th <- unname(c(mu, coef(ml), coef(mm), b))
  ef <- function(data) {
    x <- cbind(data$x1, data$x2); A <- data$trt; W <- data$wt
    function(theta) { t <- theta
      cc <- sweep(x, 2, t[1:2]); Z <- cbind(1, A, cc); eta <- Z %*% t[3:6]
      r <- c(data$lb - (if (logit) plogis(eta) else eta))
      e <- c(data$m2 - Z %*% t[7:10])
      Q <- cbind(1, A, data$m2, A * data$m2, r, cc)
      u <- c(data$y - Q %*% t[11:17])
      c(colSums(W * cc), colSums(W * Z * r), colSums(W * Z * e), colSums(W * Q * u))
    }
  }
  m <- m_estimate(ef, d, units = "id", compute_roots = FALSE, roots = th)
  f <- function(t) { b <- t[11:17]; m <- t[7:10]
    c(IIE = (b[3] + b[4]) * m[2], IDE = b[2] + b[4] * m[1],
      OE = (b[3] + b[4]) * m[2] + b[2] + b[4] * m[1]) }
  J <- t(sapply(1:3, function(j) sapply(seq_along(th), function(i)
    Im(f(replace(as.complex(th), i, complex(real = th[i], imaginary = 1e-30)))[j]) / 1e-30)))
  list(est = as.list(f(th)), se = setNames(as.list(sqrt(diag(J %*% vcov(m) %*% t(J)))),
    c("IIE", "IDE", "OE")), G = length(unique(units)))
}
out$lin_logit_plain <- lin_se(rep(1, n), seq_len(n), TRUE)
out$lin_logit_w_cluster <- lin_se(df$w, g, TRUE)
out$lin_w <- lin_se(df$w, seq_len(n), FALSE)
if (max(abs(unlist(out$lin_w$est) / out$rwr[c("IIE", "IDE", "OE")] - 1)) > 1e-9)
  stop("composed linear effects differ from cmedR rwrlite")

# ------------------------------------------- incremental shift, composed
# arms: outcome regressions fitted inside each arm; flat: the regression of the
# treatment contrast on the covariates is a constant
shift <- function(d, yv, link, M, delta, folds, inter, mxc, normalize, wt, clus,
                  arms = FALSE, flat = FALSE) {
  N <- nrow(d); d$Y <- d[[yv]]; d$wt <- wt / mean(wt); A <- d$trt
  fam <- if (link == "logit") quasibinomial() else gaussian()
  me <- paste(M, collapse = " + ")
  mc <- if (mxc) paste0(" + (", me, "):(x1 + x2)") else ""
  fy <- paste("Y ~ trt +", me, "+ x1 + x2", if (inter) paste0(" + trt:(", me, ")") else "", mc)
  if (arms) fy <- paste("Y ~ trt * (", me, "+ x1 + x2)")
  z <- matrix(NA, N, 7)
  for (k in unique(folds)) {
    te <- which(folds == k); tr <- if (length(unique(folds)) == 1) te else which(folds != k)
    f <- function(fo, fm, dat = d[tr, ]) glm(as.formula(fo), fm, dat, weights = wt, control = ctl)
    pr <- function(m, nd, a = NULL) { if (!is.null(a)) nd$trt <- a; predict(m, nd, type = "response") }
    mg <- f("trt ~ x1 + x2", quasibinomial()); me1 <- f(paste("trt ~", me, "+ x1 + x2", mc), quasibinomial())
    m <- f(fy, fam); q <- f(if (arms) "Y ~ trt * (x1 + x2)" else "Y ~ trt + x1 + x2", fam)
    trd <- d[tr, ]; trd$dif <- pr(m, trd, 1) - pr(m, trd, 0)
    ph <- f(if (flat) "dif ~ 1" else "dif ~ x1 + x2", gaussian(), trd); T <- d[te, ]
    z[te, ] <- cbind(pr(mg, T), pr(me1, T), pr(m, T, 1), pr(m, T, 0), pr(ph, T), pr(q, T, 1), pr(q, T, 0))
  }
  p <- z[, 1]; den <- delta * p + 1 - p; gd <- delta * p / den
  h <- ifelse(A == 1, gd / z[, 2], (1 - gd) / (1 - z[, 2]))
  if (normalize) for (k in unique(folds)) { i <- folds == k; h[i] <- h[i] / weighted.mean(h[i], d$wt[i]) }
  a <- h * (d$Y - ifelse(A == 1, z[, 3], z[, 4])) + delta * z[, 5] * (A - p) / den^2 + gd * z[, 3] + (1 - gd) * z[, 4]
  b <- ifelse(A == 1, delta, 1) / den * (d$Y - ifelse(A == 1, z[, 6], z[, 7])) +
    delta * (z[, 6] - z[, 7]) * (A - p) / den^2 + gd * z[, 6] + (1 - gd) * z[, 7]
  G <- length(unique(clus))
  one <- function(v) { e <- weighted.mean(v, d$wt); u <- (v - e) * d$wt
    c(est = e, se = sqrt(sum(u^2)) / N, cluster_se = sqrt(sum(rowsum(u, clus)^2) * G / (G - 1)) / N) }
  list(fixed = one(a), both = one(b), direct = one(a - d$Y), indirect = one(b - a), total = one(b - d$Y))
}
old <- read.csv(file.path(fx, "mediation_dml.csv")); names(old)[names(old) == "d"] <- "trt"
ref <- read.csv(file.path(fx, "mediation_dml_r.csv")); ref <- ref[ref$case == "medshift", ]
for (dl in c(.5, 3)) {
  v <- shift(old, "y", "linear", c("m1", "m2"), dl, old$fold, FALSE, FALSE, TRUE,
    rep(1, nrow(old)), seq_len(nrow(old)))$fixed
  if (abs(v["est"] / ref$estimate[ref$what == dl] - 1) > 2e-7) stop("composed shift differs from medshift")
}
K1 <- rep(0L, n); one <- rep(1, n); M2 <- c("m1", "m2")
out$sh_logit <- shift(df, "yb", "logit", M2, 2, K1, TRUE, FALSE, FALSE, one, g)
out$sh_mxc <- shift(df, "y", "linear", M2, 2, K1, TRUE, TRUE, FALSE, one, g)
out$sh_w <- shift(df, "y", "linear", M2, .4, fold, TRUE, FALSE, TRUE, df$w, g)
out$sh_all <- shift(df, "yb", "logit", M2, 3, fold, TRUE, TRUE, FALSE, df$w, g)
out$sh_arms <- shift(df, "y", "linear", M2, 2, fold, TRUE, FALSE, FALSE, df$w, g, arms = TRUE)
out$sh_flat <- shift(df, "y", "linear", M2, 2, fold, TRUE, FALSE, TRUE, df$w, g, arms = TRUE, flat = TRUE)

# ------------ cross-fitted scores with every regression inside its arm, composed
# natural effects (post = FALSE) and interventional effects given lb; the
# nested regressions are linear, or a constant (flat)
crossfit <- function(post, flat, wt) {
  d <- df; d$Y <- d$y; d$wt <- wt / mean(wt); A <- d$trt; qb <- quasibinomial()
  rhs <- if (flat) "1" else "x1 + x2"; ls <- if (post) "lb + " else ""
  s <- matrix(NA, n, 3); ab <- list(c(1, 1), c(1, 0), c(0, 0))
  for (k in unique(fold)) {
    tr <- which(fold != k); te <- which(fold == k)
    f <- function(fo, fm, a = NULL, dat = d) {
      r <- if (is.null(a)) tr else tr[A[tr] == a]
      glm(as.formula(fo), fm, dat[r, ], weights = wt, control = ctl)
    }
    P <- function(m, l = NULL) { nd <- d; if (!is.null(l)) nd$lb <- l; predict(m, nd, type = "response") }
    of <- function(a, p) if (a == 1) p else 1 - p
    pg <- P(f("trt ~ x1 + x2", qb)); pe <- P(f("trt ~ m2 + x1 + x2", qb))
    for (j in 1:3) { a <- ab[[j]][1]; b <- ab[[j]][2]
      ra <- of(b, pe) / of(a, pe) * of(a, pg) / of(b, pg)
      my <- f(paste("Y ~ m2 +", ls, "x1 + x2"), gaussian(), a); mu <- P(my)
      if (!post) {
        h <- if (a != b) ra else 1; bar <- mu; plus <- 0
      } else {
        q1 <- P(f("lb ~ x1 + x2", qb, a)); r1 <- P(f("lb ~ m2 + x1 + x2", qb, a))
        h <- ifelse(d$lb == 1, q1 / r1, (1 - q1) / (1 - r1)) * (if (a != b) ra else 1)
        bar <- P(my, 1) * q1 + P(my, 0) * (1 - q1)
        dd <- d; dd$u <- mu * h; mq <- f(if (flat) "u ~ 1" else "u ~ lb + x1 + x2", gaussian(), a, dd)
        plus <- P(mq) - P(mq, 1) * q1 - P(mq, 0) * (1 - q1)
      }
      dd <- d; dd$v <- bar; v <- P(f(paste("v ~", rhs), gaussian(), b, dd))
      s[te, j] <- ((A == a) / of(a, pg) * (h * (d$Y - mu) + plus) +
        (A == b) / of(b, pg) * (bar - v) + v)[te]
    }
  }
  m <- apply(s, 2, weighted.mean, w = d$wt); G <- length(unique(g))
  eff <- function(i, j) { phi <- (s[, i] - m[i] - s[, j] + m[j]) * d$wt
    c(est = m[i] - m[j], se = sqrt(sum(phi^2)) / n,
      cluster_se = sqrt(sum(rowsum(phi, g)^2) * G / (G - 1)) / n) }
  setNames(list(eff(1, 2), eff(2, 3), eff(1, 3)), if (post) c("IIE", "IDE", "OE") else c("NIE", "NDE", "TE"))
}
# without weights the natural effects are those of cmedR's dmlmed above
v <- crossfit(FALSE, FALSE, one)
if (max(abs(sapply(v, `[[`, "est")[c("TE", "NDE", "NIE")] / unlist(out$dml$est) - 1)) > 1e-7)
  stop("composed cross-fitted effects differ from cmedR dmlmed")
out$cf_nat_flat <- crossfit(FALSE, TRUE, df$w)
out$cf_int <- crossfit(TRUE, FALSE, one)
out$cf_int_w <- crossfit(TRUE, FALSE, df$w)
out$cf_int_flat <- crossfit(TRUE, TRUE, df$w)
# ------------- weights from the density of the mediator, composed
# (cmed 0.5.1 lists nointeraction for its weighted controlled direct effect,
# but stops with "invalid syntax" on every call; cmedR has no such option)
dens <- function(fo, v, wt, at = df) {
  if (v == "m1") { p <- predict(glm(fo, quasibinomial, df, weights = wt, control = ctl), at, type = "response")
    ifelse(df$m1 == 1, p, 1 - p)
  } else { df$wn <- wt / mean(wt[wt > 0]); m <- lm(fo, df, weights = wn)
    dnorm(df[[v]], predict(m, at), summary(m)$sigma) }
}
set_d <- function(a) { z <- df; z$trt <- a; z }
wd <- function(v, wt) {
  df$wt <<- wt; ps <- fitted(glm(trt ~ x1 + x2, quasibinomial, df, weights = wt, control = ctl))
  f <- as.formula(paste(v, "~ trt + x1 + x2")); A <- df$trt; hm <- function(h) weighted.mean(df$y, h * wt)
  y1 <- hm(A / ps); y0 <- hm((1 - A) / (1 - ps))
  y10 <- hm(A / ps * dens(f, v, wt, set_d(0)) / dens(f, v, wt, set_d(1)))
  c(TE = y1 - y0, NDE = y10 - y0, NIE = y1 - y10)
}
wcde <- function(v, wt, m, inter) {
  df$wt <<- wt; ps <- fitted(glm(trt ~ x1 + x2, quasibinomial, df, weights = wt, control = ctl))
  A <- df$trt; pa <- weighted.mean(A, wt)
  h <- dens(as.formula(paste(v, "~ trt")), v, wt) * ifelse(A == 1, pa, 1 - pa) /
    (dens(as.formula(paste(v, "~ trt + x1 + x2")), v, wt) * ifelse(A == 1, ps, 1 - ps))
  df$h <<- h * wt
  b <- coef(lm(as.formula(paste("y ~ trt", if (inter) "*" else "+", v)), df, weights = h))
  unname(b[2] + (if (inter) b[4] * m else 0))
}
if (abs(wcde("m1", df$w, 1, TRUE) / out$ipw_cde_none - 1) > 1e-7)
  stop("composed controlled direct effect differs from cmedR ipwcde")
out$wd_m1 <- wd("m1", df$w); out$wd_m2 <- wd("m2", one)
out$wcde_m1 <- wcde("m1", df$w, 1, FALSE); out$wcde_m2 <- wcde("m2", one, .5, FALSE)
# a normal density with weights, some of them zero (rows lm does not count)
out$wd_m2_w <- wd("m2", df$w); out$wd_m2_fw <- wd("m2", df$fw)
out$wcde_m2_fw <- wcde("m2", df$fw, .5, FALSE)
out$versions <- list(R = R.version.string, cmedR = "0.1.1",
  geex = as.character(packageVersion("geex")), SuperLearner = as.character(packageVersion("SuperLearner")))
write_json(out, file.path(fx, "opt27_mediation_R.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
