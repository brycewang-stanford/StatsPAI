# Options of sp.lmtp vs R lmtp 1.5.4 (AGPL, black box: outputs only), on the
# files of _generate_lmtp_R.R. Policy A + 0.5, SL.glm.
#   Rscript _generate_opt27_lmtp.R
# folds: lmtp draws its own; the fold of a row is the one whose training rows
# (the model frame it returns) lack the row, and is written to the JSON.
# .bound: documented to bound the predictions, but no value from 1e-5 to 0.49
# changes any estimate of lmtp 1.5.4 (stored as bound_ignored), so a bound that
# binds is composed from glm, checked to equal lmtp where it does not bind.
suppressMessages({library(lmtp); library(jsonlite)})
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
rd <- function(f) read.csv(file.path(here, f))
p <- rd("lmtp_point.csv"); l <- rd("lmtp_long.csv"); cc <- rd("lmtp_cens.csv")
sh <- function(data, trt) data[[trt]] + 0.5
design <- list(point = list(p, "A", NULL, NULL), long = list(l, c("A1", "A2"), list(NULL, "L2"), NULL),
               cens = list(cc, c("A1", "A2"), list(NULL, "L2"), c("C1", "C2")))
fit <- function(g, y, est, folds = 1, bounds = NULL, ...) { set.seed(3)
  est(g[[1]], g[[2]], y, "W", time_vary = g[[3]], cens = g[[4]], shift = sh, bounds = bounds,
      outcome_type = if (y == "Yb") "binomial" else "continuous", folds = folds,
      learners_outcome = "SL.glm", learners_trt = "SL.glm", control = lmtp_control(...)) }
num <- function(r) list(est = r$estimate@x, se = r$estimate@std_error)
out <- list()
for (e in c("tmle", "sdr")) for (g in names(design)) for (y in c("Y", "Yb")) {
  f <- if (e == "tmle") lmtp_tmle else lmtp_sdr; k <- paste(e, g, y, sep = "_"); D <- design[[g]]
  out[[paste0("trim_", k)]] <- num(fit(D, y, f, .trim = .9))
  if (y == "Y") out[[paste0("bounds_", k)]] <- num(fit(D, y, f, bounds = c(-20, 25)))
  r <- fit(D, y, f, folds = 3, .return_full_fits = TRUE, .trim = .95); fold <- integer(nrow(D[[1]]))
  for (v in 1:3) { used <- r$fits_r[[v]][[1]]$fitLibrary[[1]]$object$data$W
    if (is.null(used)) used <- r$fits_r[[v]][[1]]$fitLibrary[[1]]$object$model$W
    fold[!(D[[1]]$W %in% used)] <- v }
  stopifnot(all(fold > 0), max(table(fold)) - min(table(fold)) <= 1)
  out[[paste0("folds_", k)]] <- c(num(r), list(fold = fold))
}
# ---- .bound
moves <- sapply(c(1e-5, .3, .45, .49), function(b) fit(design$point, "Yb", lmtp_tmle, .bound = b)$estimate@x)
stopifnot(diff(range(moves)) == 0); out$bound_ignored <- moves
ctl <- glm.control(epsilon = 1e-14, maxit = 100)
tmle2 <- function(y, bound, trim = .999) {   # two periods, no censoring
  n <- nrow(l); bin <- y == "Yb"; L <- if (bin) 0 else min(l[[y]]); R <- if (bin) 1 else diff(range(l[[y]]))
  H <- list("W + A1", "W + A1 + L2 + A2"); s <- transform(l, A1 = A1 + .5, A2 = A2 + .5)
  s1 <- transform(l, A1 = A1 + .5); s2 <- transform(l, A2 = A2 + .5)   # the history stays natural
  P <- list(s1, s2); r <- sapply(1:2, function(t) { b <- rbind(cbind(l, lab = 0), cbind(P[[t]], lab = 1))
    exp(predict(glm(as.formula(paste("lab ~", H[[t]])), binomial, b, control = ctl), l)) })
  r <- pmin(r, quantile(r, trim, names = FALSE)); cum <- cbind(r[, 1], r[, 1] * r[, 2])
  Y <- (l[[y]] - L) / R; ps <- Y; eif <- 0; cut <- function(v) pmin(pmax(v, bound), 1 - bound)
  for (t in 2:1) { d <- cbind(l, ps = ps); f <- as.formula(paste("ps ~", H[[t]]))
    m <- if (bin && t == 2) glm(f, binomial, d, control = ctl) else glm(f, gaussian, d)
    a <- qlogis(cut(predict(m, l, type = "response"))); b <- qlogis(cut(predict(m, P[[t]], type = "response")))
    e <- coef(glm(ps ~ 1 + offset(a), quasibinomial, weights = cum[, t], control = ctl))
    eif <- eif + cum[, t] * (ps - plogis(a + e)); ps <- plogis(b + e) }
  eif <- eif + ps; list(est = L + R * mean(ps), se = R * sd(eif) / sqrt(n)) }
for (y in c("Y", "Yb")) { a <- num(fit(design$long, y, lmtp_tmle)); b <- tmle2(y, 1e-5)
  stopifnot(abs(a$est / b$est - 1) < 1e-6, abs(a$se / b$se - 1) < 1e-6)
  out[[paste0("bound_", y)]] <- tmle2(y, .3) }
out$narrow <- inherits(try(fit(design$point, "Y", lmtp_tmle, bounds = c(-1, 3)), silent = TRUE), "try-error")
out$versions <- list(R = R.version.string, lmtp = as.character(packageVersion("lmtp")))
write_json(out, file.path(here, "opt27_lmtp_R.json"), digits = 17, auto_unbox = TRUE)
