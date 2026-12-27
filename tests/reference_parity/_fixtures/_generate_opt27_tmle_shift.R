# Options of sp.tmle_shift and sp.conditional_density.
#
#   R_LIBS=<library with txshift, sl3> Rscript _generate_opt27_tmle_shift.R
#
# "txshift": R txshift given the nuisances (external fits). txshift has no
# observation weights, clusters, trimming or limits of the support. For those the
# targeting step is composed from glm(quasibinomial, offset), and the standard
# error from survey::svymean of the influence function; the same composition
# without options is checked against txshift here (it stops otherwise).
suppressMessages({library(txshift); library(data.table); library(survey); library(jsonlite)})
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
d <- read.csv(file.path(here, "opt27_tmle.csv")); d <- d[complete.cases(d), ]
n <- nrow(d); ONE <- rep(1, n)
ctl <- glm.control(epsilon = 1e-15, maxit = 200)

# ---- nuisances: glm for the outcome, location-scale normal-kernel density
outcome <- function(y, bin, tr, w) {
  f <- if (bin) quasibinomial() else gaussian()
  dd <- data.frame(y = y, a = d$a, w1 = d$w1, w2 = d$w2, ww = w)[tr, ]
  m <- glm(y ~ a + w1 + w2, f, dd, weights = ww, control = ctl)
  function(a, at) predict(m, data.frame(a = a, w1 = d$w1[at], w2 = d$w2[at]), type = "response")
}
density_ls <- function(tr, w, scale = FALSE, A = d$a) {
  dd <- data.frame(a = A, w1 = d$w1, w2 = d$w2, ww = w)[tr, ]
  m <- lm(a ~ w1 + w2, dd, weights = ww); e <- dd$a - fitted(m)
  dd$e2 <- e^2; v <- lm(e2 ~ w1 + w2, dd, weights = ww)
  s0 <- sqrt(weighted.mean(e^2, dd$ww))
  sd <- function(nd) if (scale) sqrt(predict(v, nd)) else rep(s0, nrow(nd))
  r <- e / sd(dd); h <- bw.nrd0(r); p <- dd$ww / sum(dd$ww)
  function(a, at) { nd <- d[at, ]; s <- sd(nd); u <- (a - predict(m, nd)) / s
    sapply(u, function(z) sum(p * dnorm(z, r, h))) / s }
}
# ---- one shift, everything written out: H ratio, trimming, targeting, IC
shift <- function(y, bin, move, back, jac, lo = -Inf, hi = Inf, w = ONE, fold = NULL, trim = 1,
                  est = "tmle", fl = "weighted", ids = NULL, scale = FALSE, dens = NULL) {
  w <- w / mean(w); a <- d$a
  # 1.1 - 0.3 is inside a lower bound of 0.8 whatever the last bit says
  lo <- lo - 1e-9; hi <- hi + 1e-9
  to <- ifelse(move(a) <= hi & move(a) >= lo, move(a), a)
  qa <- qt <- ha <- ht <- numeric(n)
  for (k in if (is.null(fold)) 0 else unique(fold)) {
    te <- if (is.null(fold)) 1:n else which(fold == k)
    tr <- if (is.null(fold)) 1:n else which(fold != k)
    q <- outcome(y, bin, tr, w); g <- if (is.null(dens)) density_ls(tr, w, scale) else dens
    H <- function(x) (x <= hi & x >= lo) * jac * g(back(x), te) / g(x, te) +
      !(move(x) <= hi & move(x) >= lo)
    qa[te] <- q(a[te], te); qt[te] <- q(to[te], te)
    ha[te] <- H(a[te]); ht[te] <- H(to[te])
  }
  if (trim < 1) { cut <- sort(ha)[floor((n - 1) * trim) + 1]; ha <- pmin(ha, cut); ht <- pmin(ht, cut) }
  if (est == "tmle") {
    L <- if (bin) 0 else min(y); R <- if (bin) 1 else max(y) - min(y)
    u <- function(v) qlogis(pmin(pmax((v - L) / R, 1e-5), 1 - 1e-5))
    ys <- (y - L) / R; oa <- u(qa); ot <- u(qt)
    if (fl == "weighted") {
      m <- glm(ys ~ 1 + offset(oa), quasibinomial(), weights = w * ha, control = ctl)
      e <- coef(m); qa <- plogis(oa + e) * R + L; qt <- plogis(ot + e) * R + L
    } else {
      m <- glm(ys ~ 0 + ha + offset(oa), quasibinomial(), weights = w, control = ctl)
      e <- coef(m); qa <- plogis(oa + e * ha) * R + L; qt <- plogis(ot + e * ht) * R + L
    }
    psi <- mean(w * qt)
  } else psi <- mean(w * (qt + ha * (y - qa)))
  ic <- w * (ha * (y - qa) + qt - psi)
  # the effect: its influence function also has the observed mean
  m0 <- mean(w * y); ice <- ic - w * (y - m0)
  se <- function(v) as.numeric(SE(svymean(~v, svydesign(ids = if (is.null(ids)) ~1 else ids,
    weights = ONE, data = data.frame(v = v)))))
  list(mean = psi, mean_se = se(ic), effect = psi - m0, effect_se = se(ice))
}
add <- function(k) list(move = function(a) a + k, back = function(a) a - k, jac = 1)
mult <- function(k) list(move = function(a) a * k, back = function(a) a / k, jac = 1 / k)
go <- function(y, bin, s, ...) do.call(shift, c(list(y, bin), s, list(...)))
bound <- function(x) pmax(x, 1 / n)

# ---- txshift itself, for additive and (densities on A) multiplicative shifts
tx <- function(y, bin, s, est, fl, dens = density_ls(1:n, ONE)) {
  q <- outcome(y, bin, 1:n, ONE); at <- 1:n; a <- d$a
  sc <- function(v) if (est == "tmle") pmin(pmax(
    (v - min(y)) / (max(y) - min(y)), 1e-5), 1 - 1e-5) else v
  # the four columns are the densities whose ratios txshift forms; it takes Q in
  # [0, 1] for the TMLE and as it is for the one-step
  g <- data.table(downshift = s$jac * dens(s$back(a), at), noshift = dens(a, at),
                  upshift = dens(s$move(a), at) / s$jac, upupshift = dens(s$move(s$move(a)), at))
  delta <- .3   # only a label with external fits
  r <- txshift(W = as.matrix(d[, c("w1", "w2")]), A = a, Y = y, delta = delta, estimator = est,
    fluctuation = fl, max_iter = 100, gps_bound = 1e-8,
    g_exp_fit_args = list(fit_type = "external"), Q_fit_args = list(fit_type = "external"),
    gn_exp_fit_ext = g, Qn_fit_ext = data.table(noshift = sc(q(a, at)), upshift = sc(q(s$move(a), at))))
  list(mean = r$psi, mean_se = sqrt(r$var), eif = r$eif)
}
out <- list()
for (o in c("yc", "yb")) for (nm in c("additive", "multiplicative"))
  for (e in c("tmle", "onestep")) for (f in c("weighted", "standard")) {
    s <- if (nm == "additive") add(.3) else mult(1.2)
    r <- tx(d[[o]], o == "yb", s, e, f)[1:2]
    mine <- go(d[[o]], o == "yb", s, est = e, fl = f)
    # the composition is txshift where txshift applies (glm stops at 1e-8 there)
    stopifnot(max(abs(unlist(r) / unlist(mine[1:2]) - 1)) < 1e-9)
    out[[paste("txshift", nm, o, e, f, sep = "_")]] <- c(r, mine[3:4])
  }
hz <- local({ cols <- as.matrix(d[, c("hz_down", "hz_no", "hz_up", "hz_upup")])
  function(a, at) { k <- round((a - d$a[at]) / .3) + 2; cols[cbind(at, k)] } })
top <- 2.2; low <- .8; B <- range(d$a)
for (o in c("yc", "yb")) for (f in c("weighted", "standard")) {
  b <- o == "yb"; y <- d[[o]]; A <- add(.3); M <- mult(.8)
  put <- function(name, r) out[[paste(name, o, f, sep = "_")]] <<- r
  put("bounds_upper", go(y, b, A, hi = top, fl = f))
  put("bounds_both_down", go(y, b, M, lo = low, hi = top, fl = f))
  put("bounds_default", go(y, b, A, lo = B[1], hi = B[2], fl = f))
  put("trim", go(y, b, A, trim = .9, fl = f))
  put("trim_bounds", go(y, b, A, lo = B[1], hi = B[2], trim = .95, fl = f))
  put("folds", go(y, b, A, fold = d$fold, fl = f))
  put("weights", go(y, b, A, w = d$wt, fl = f))
  put("cluster", go(y, b, A, ids = ~d$cl, fl = f))
  put("everything", go(y, b, M, lo = low, hi = top, w = d$wt, ids = ~d$cl, fold = d$cfold,
                       trim = .95, fl = f))
  put("onestep_everything", go(y, b, M, lo = low, hi = top, w = d$wt, ids = ~d$cl,
                               fold = d$cfold, trim = .95, est = "onestep"))
  put("hazard", go(y, b, A, fl = f, dens = hz, lo = B[1], hi = B[2]))
}
# A treatment whose residual variance is linear in the covariates: scale_learner
d0 <- d; d$a <- d$la
for (f in c("weighted", "standard"))
  out[[paste0("scale_", f)]] <- go(d$yc, FALSE, add(-.2), scale = TRUE, fl = f)

# ---- the line through several shifts: msm_vimshift, with sl3's density
suppressMessages(library(sl3))
g <- list(fit_type = "sl", sl_learners_density =
            Lrnr_density_semiparametric$new(mean_learner = Lrnr_glm$new()))
q <- list(fit_type = "glm", glm_formula = "Y ~ .")
grid <- c(-.2, .1, .25); W <- as.matrix(d[, c("w1", "w2")])
for (v in c("identity", "variance")) {
  m <- msm_vimshift(W = W, A = d$a, Y = d$yc, delta_grid = grid, estimator = "onestep",
                    weighting = v, g_exp_fit_args = g, Q_fit_args = q)
  out[[paste0("msm_", v)]] <- as.list(as.data.frame(m$msm_est))
}
one <- lapply(grid, function(k) txshift(W = W, A = d$a, Y = d$yc, delta = k, estimator = "onestep",
                                        g_exp_fit_args = g, Q_fit_args = q))
out$msm_input <- list(psi = sapply(one, `[[`, "psi"), eif = lapply(one, function(r) as.numeric(r$eif)))
d <- d0

# ---- conditional densities
kde <- function(w, scale) density_ls(1:n, w, scale, d$la)(d$la, 1:n)
dd <- list(ls_weights = kde(d$wt, FALSE), ls_scale = kde(ONE, TRUE), ls_scale_weights = kde(d$wt, TRUE))
hist_density <- function(tr, te, K, w, equal, full = range(d$la)) {
  A <- d$la; br <- if (equal) seq(min(A[tr]), max(A[tr]), length.out = K + 1) else
    unique(quantile(A[tr], seq(0, 1, length = K + 1), names = FALSE))
  br[1] <- full[1]; K <- length(br) - 1; br[K + 1] <- full[2]
  cell <- pmin(findInterval(A, br), K)
  long <- do.call(rbind, lapply(tr, function(i) { m <- min(cell[i], K - 1)
    data.frame(b = factor(1:m, 1:K), w1 = d$w1[i], w2 = d$w2[i], ww = w[i],
               y = as.numeric(1:m == cell[i])) }))
  m <- glm(y ~ b + w1 + w2, quasibinomial, long, weights = ww, control = ctl)
  H <- cbind(matrix(sapply(1:(K - 1), function(k) predict(m, data.frame(b = factor(k, 1:K),
    w1 = d$w1[te], w2 = d$w2[te]), type = "response")), length(te)), 1)
  S <- t(apply(1 - H, 1, cumprod))
  (H * cbind(1, S[, -K]))[cbind(seq_along(te), cell[te])] / diff(br)[cell[te]]
}
all <- 1:n
dd$hz_equal_range <- hist_density(all, all, 6, ONE, TRUE)
dd$hz_weights <- hist_density(all, all, 6, d$wt, FALSE)
dd$hz_equal_range_weights <- hist_density(all, all, 6, d$wt, TRUE)
# cross-validated log likelihood over the number of bins, on the folds of the file
for (e in c(FALSE, TRUE)) out[[paste0("cv_", e)]] <- sapply(c(4, 6, 9), function(K) {
  f <- numeric(n); for (k in unique(d$cvfold)) { te <- which(d$cvfold == k)
    f[te] <- hist_density(which(d$cvfold != k), te, K, d$wt, e) }
  -weighted.mean(log(f), d$wt) })
out$density <- dd
out$versions <- list(R = R.version.string, txshift = as.character(packageVersion("txshift")),
                     sl3 = as.character(packageVersion("sl3")), survey = as.character(packageVersion("survey")))
write_json(out, file.path(here, "opt27_tmle_shift_R.json"), digits = 17, auto_unbox = TRUE)
