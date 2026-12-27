# Options of sp.tmle, sp.ctmle and sp.hal_tmle.
#
#   R_LIBS=<library with hal9001 and LiblineaR> Rscript _generate_opt27_tmle.R
#
# tmle::tmle with the initial fits given: out-of-fold lm / glm for the
# cross-fitted TMLE; lm / glm refitted on the resampled rows of
# opt27_tmle_boot*.csv for the bootstrap; one call a level, with the influence
# curves combined, for the contrasts of three arms against a chosen level.
# ctmle::ctmleDiscrete with gbound and alpha that bind. hal9001 / LiblineaR fits
# as in _generate_hal_tmle_R.R, with other costs and bounds.
suppressMessages({library(survey); library(tmle); library(ctmle); library(hal9001); library(LiblineaR); library(jsonlite)})
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
rd <- function(f, ...) read.csv(file.path(here, f), ...)
d <- rd("opt27_tmle_curves.csv"); d$one <- 1
ctl <- glm.control(epsilon = 1e-14, maxit = 100)
E3 <- function(e) list(psi = e$psi, se = sqrt(if (is.null(e$var.log.psi)) e$var.psi else e$var.log.psi),
                       ci = e$CI, p = e$pvalue)
NAMES <- c("EY1", "EY0", "ATE", "RR", "OR")
have <- function(e) { e <- e[intersect(NAMES, names(e))]; e[sapply(e, function(v) is.list(v) && is.numeric(v$psi))] }
all_of <- function(t) lapply(have(t$estimates), E3)
fits <- function(y, a, dat, fold = rep(0, nrow(dat))) {
  fam <- if (y == "b2") binomial() else gaussian(); Q <- matrix(NA, nrow(dat), 2); g <- Q[, 1]
  dat$y <- dat[[y]]; dat$a <- dat[[a]]
  for (k in unique(fold)) { te <- fold == k; tr <- if (length(unique(fold)) > 1) !te else te
    q <- glm(y ~ a + x + z, fam, dat[tr, ], control = ctl)
    for (j in 0:1) Q[te, j + 1] <- predict(q, transform(dat[te, ], a = j), type = "response")
    g[te] <- predict(glm(a ~ x + z, binomial, dat[tr, ], control = ctl), dat[te, ], type = "response") }
  list(Q = Q, g = g)
}
run <- function(y, a, dat, fold = rep(0, nrow(dat)), ...) { f <- fits(y, a, dat, fold)
  tmle(dat[[y]], dat[[a]], dat[, c("x", "z")], Q = f$Q, g1W = f$g, gbound = c(.025, .975),
       family = if (y == "b2") "binomial" else "gaussian", ...) }
out <- list()
for (y in c("y2", "b2")) {
  out[[paste0("cv_", y)]] <- all_of(run(y, "a2", d, d$fold))
  # the folds of the file split the clusters, so these take whole ones. tmle's
  # id= averages the influence curve within a cluster, a variance of its own when
  # clusters differ in size; survey's is the one of the cluster sums.
  cf <- (as.integer(factor(d$cl)) %% 3); e <- run(y, "a2", d, cf)$estimates
  svy <- function(ic) as.numeric(SE(survey::svymean(~ic, survey::svydesign(~cl, weights = ~1, data = data.frame(ic, cl = d$cl)))))
  ic <- e$IC[c("IC.EY1", "IC.EY0", "IC.ATE", if (y == "b2") c("IC.logRR", "IC.logOR"))]
  out[[paste0("cv_cluster_", y)]] <- Map(function(v, i) list(psi = v$psi, se = svy(i)), have(e), ic)
}
# ---- bootstrap: the same resamples, everything refitted
h <- d[1:240, ]; code <- match(h$cl, unique(h$cl))
rows <- as.matrix(rd("opt27_tmle_boot.csv", header = FALSE)) + 1
pick <- as.matrix(rd("opt27_tmle_boot_cluster.csv", header = FALSE)) + 1
member <- split(seq_len(240), code)
boot <- function(y, draw) { r <- sapply(1:40, function(b) { e <- run(y, "a2", h[draw(b), ])$estimates
    sapply(have(e), function(v) v$psi) })
  apply(r, 1, function(v) c(se = sd(v), quantile(v, c(.025, .975), names = FALSE), se_log = suppressWarnings(sd(log(v))))) }
for (y in c("y2", "b2")) {
  r <- boot(y, function(b) rows[b, ]); out[[paste0("boot_", y)]] <- lapply(as.data.frame(r), as.numeric)
  r <- boot(y, function(b) unlist(member[pick[b, ]])); out[[paste0("boot_cluster_", y)]] <- lapply(as.data.frame(r), as.numeric)
}
# ---- three arms against a level that is not the first
lev <- c("drug", "mix", "none")
for (y in c("y3", "b2")) {
  bin <- y == "b2"; fam <- if (bin) binomial() else gaussian(); d$y <- d[[y]]; d$f <- factor(d$a3)
  q <- glm(y ~ f + x + z, fam, d, control = ctl)
  one <- lapply(lev, function(l) { A <- 1 * (d$a3 == l)
    g <- predict(glm(A ~ x + z, binomial, d, control = ctl), type = "response")
    m <- predict(q, transform(d, f = l), type = "response")
    e <- tmle(d$y, A, d[, c("x", "z")], Q = cbind(m, m), g1W = g, gbound = c(.025, 1), alpha = .9995,
              family = if (bin) "binomial" else "gaussian", obsWeights = d$wt)$estimates
    ic <- e$IC$IC.EY1; list(psi = e$EY1$psi, ic = ic - mean(ic), g = g, q = m, se = sqrt(e$EY1$var.psi)) })
  names(one) <- lev; tab <- list(); n <- nrow(d); s <- function(v) sqrt(var(v) / n)
  for (l in lev) tab[[paste0("E[Y(", l, ")]")]] <- list(psi = one[[l]]$psi, se = one[[l]]$se)
  r <- one$mix
  for (l in c("drug", "none")) { k <- one[[l]]
    tab[[paste("diff", l)]] <- list(psi = k$psi - r$psi, se = s(k$ic - r$ic))
    if (bin) { tab[[paste("RR", l)]] <- list(psi = k$psi / r$psi, se = s(k$ic / k$psi - r$ic / r$psi))
      o <- function(p) p / (1 - p); v <- function(z) z$ic / (z$psi * (1 - z$psi))
      tab[[paste("OR", l)]] <- list(psi = o(k$psi) / o(r$psi), se = s(v(k) - v(r))) } }
  out[[paste0("tsm_", y)]] <- list(table = tab, Q = sapply(one, `[[`, "q"), g = sapply(one, `[[`, "g"))
}
# ---- ctmle: bounds that bind
x <- rd("ctmle_data.csv"); x <- x[x$rep == 0, ]; W <- as.matrix(x[, c("x1", "x2", "x3")])
for (al in c(.995, .7)) for (gb in c(.025, .2)) { set.seed(1)
  f <- ctmleDiscrete(Y = x$y, A = x$a, W = W, Q = cbind(x$q0w, x$q1w), detailed = TRUE, gbound = gb, alpha = al)
  out[[paste("ctmle", al, gb, sep = "_")]] <- list(terms = f$candidates$terms,
    estimates = as.numeric(unlist(f$candidates$results.all$est)), k = f$best_k, var = f$var.psi) }
# the same with an outcome regression fitted here: E(Y | A, x2), x1 left out
q <- lm(y ~ a + x2, x); set.seed(1)
f <- ctmleDiscrete(Y = x$y, A = x$a, W = W, detailed = TRUE, gbound = .05, alpha = 1 - 5e-4,
                   Q = cbind(predict(q, transform(x, a = 0)), predict(q, transform(x, a = 1))))
out$ctmle_library <- list(terms = f$candidates$terms, estimates = as.numeric(unlist(f$candidates$results.all$est)))
# ---- hal_tmle: cost, bounds, ratios
d <- rd("hal_tmle_data.csv"); W <- as.matrix(d[, c("x1", "x2", "x3")]); A <- d$d; LAMBDA <- .002
step <- function(x) { v <- sort(unique(x)); outer(x, v, "<=") * 1 }
B <- cbind(step(W[, 1]), step(W[, 2]), step(W[, 3])); X <- cbind(d = A, W)
basis <- enumerate_basis(X, max_degree = 1, smoothness_orders = rep(0, 4), num_knots = NULL)
hal <- function(y) { fit <- fit_hal(X, y, family = "gaussian", lambda = LAMBDA, basis_list = basis,
    max_degree = 1, smoothness_orders = 0, reduce_basis = 1e-9, fit_control = list(cv_select = FALSE,
    thresh = 1e-15, maxit = 1e7, prediction_bounds = c(-Inf, Inf)))
  cbind(as.vector(predict(fit, new_data = cbind(d = 0, W))), as.vector(predict(fit, new_data = cbind(d = 1, W)))) }
span <- max(d$y) - min(d$y) + 1e-10; Q <- list(y = hal((d$y - min(d$y)) / span) * span + min(d$y))
b <- as.numeric(d$y > median(d$y)); Q$b <- hal(b)
prop <- function(cost) predict(LiblineaR(B, A, type = 6, cost = cost, bias = 1, epsilon = 1e-12), B,
                               proba = TRUE)$probabilities[, "1"]
for (cost in c(.3, 4)) { g1 <- prop(cost); for (gb in c(.025, .3)) for (y in names(Q))
  out[[paste("hal", cost, gb, y, sep = "_")]] <- c(all_of(tmle(if (y == "y") d$y else b, A, W, Q = Q[[y]],
    g1W = g1, gbound = c(gb, 1 - gb), alpha = 1 - 1e-5, family = if (y == "y") "gaussian" else "binomial")),
    list(q_range = range(Q[[y]]))) }
v <- function(p) as.character(packageVersion(p))
out$versions <- list(R = R.version.string, tmle = v("tmle"), ctmle = v("ctmle"), hal9001 = v("hal9001"), LiblineaR = v("LiblineaR"))
write_json(out, file.path(here, "opt27_tmle_R.json"), digits = 17, auto_unbox = TRUE)
