# Options of sp.survival_tmle that survtmle does not have.
#
#   R_LIBS=<library with survtmle> Rscript _generate_opt27_survival_tmle.R
#
# survtmle has no observation weights, clusters, folds or one-step estimator and
# takes two arms. The hazard TMLE of one event type is therefore composed from
# glm (hazards, censoring and treatment, arm by arm) and glm with an offset for
# the targeting; standard errors are survey::svymean of the influence function.
# Without options the composition must equal survtmle, or this script stops.
suppressMessages({library(survtmle); library(survey); library(jsonlite)})
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
d <- read.csv(file.path(here, "opt27_tmle_curves.csv")); n <- nrow(d)
ctl <- glm.control(epsilon = 1e-14, maxit = 100); ONE <- rep(1, n)

# n x K probabilities from a logit with period indicators
hazard <- function(tr, risk, hit, w) {
  K <- ncol(risk)
  at <- which(risk & (1:n %in% tr), arr.ind = TRUE)
  long <- data.frame(y = hit[at] * 1, t = factor(at[, 2], 1:K), x = d$x[at[, 1]],
                     z = d$z[at[, 1]], ww = w[at[, 1]])
  f <- if (length(unique(at[, 2])) > 1) y ~ t + x + z else y ~ x + z
  m <- glm(f, quasibinomial, long, weights = ww, control = ctl)
  sapply(1:K, function(t) if (any(at[, 2] == t)) predict(m, data.frame(t = factor(t, 1:K),
    x = d$x, z = d$z), type = "response") else ONE * 0)
}
# risk by t0 in each arm, with its influence function
curves <- function(arm, w = ONE, fold = NULL, est = "tmle", K = 6) {
  # periods up to K: what happens later is unknown
  time <- pmin(d$time, K); any <- ifelse(d$time > K, 0, d$any)
  w <- w / mean(w); lev <- sort(unique(arm)); t <- col(matrix(0, n, K))
  risk <- time >= t; hit <- time == t & any == 1
  lost <- time == t & any == 0 & time < K
  crisk <- risk & !(time == t & !lost)
  h <- g <- G <- list()
  for (a in as.character(lev)) { h[[a]] <- G[[a]] <- matrix(0, n, K); g[[a]] <- numeric(n) }
  for (k in if (is.null(fold)) 0 else unique(fold)) {
    te <- if (is.null(fold)) 1:n else which(fold == k)
    tr <- if (is.null(fold)) 1:n else which(fold != k)
    for (a in as.character(lev)) {
      own <- tr[arm[tr] == a]
      h[[a]][te, ] <- hazard(own, risk, hit, w)[te, ]
      C <- hazard(own, crisk, lost, w)[te, ]
      # G(t-): uncensored before period t
      G[[a]][te, ] <- t(apply(1 - cbind(0, C[, -K]), 1, cumprod))
      m <- glm(arm == a ~ x + z, quasibinomial, d, weights = w, subset = 1:n %in% tr, control = ctl)
      g[[a]][te] <- predict(m, d[te, ], type = "response")
    }
  }
  tot <- Reduce(`+`, g); if (length(lev) > 2) g <- lapply(g, `/`, tot)
  out <- list()
  for (a in as.character(lev)) for (t0 in 1:K) {
    hz <- h[[a]][, 1:t0, drop = FALSE]; W <- 1 / (g[[a]] * pmax(G[[a]][, 1:t0, drop = FALSE], .01))
    at <- which(risk[, 1:t0, drop = FALSE] & arm == a, arr.ind = TRUE); y <- hit[at] * 1
    for (it in 1:200) {
      S <- t(matrix(apply(1 - hz, 1, cumprod), t0)); H <- W * S[, t0] / S
      score <- numeric(n); r <- rowsum(H[at] * (y - hz[at]), at[, 1])
      score[as.integer(rownames(r))] <- r
      if (est == "onestep" || abs(mean(w * score)) < 1e-14) break
      m <- glm(y ~ 0 + H + offset(o), quasibinomial, weights = ww, control = ctl,
               data = data.frame(y = y, H = H[at], o = qlogis(hz[at]), ww = w[at[, 1]]))
      hz <- plogis(qlogis(hz) + coef(m) * H)
    }
    F <- 1 - S[, t0]; psi <- mean(w * F); ic <- w * (score + F - psi)
    if (est == "onestep") { b <- mean(ic); psi <- psi + b; ic <- ic - b }
    out[[paste(a, t0)]] <- list(surv = 1 - psi, ic = -ic)
  }
  out
}
se <- function(v, ids = ~1) as.numeric(SE(svymean(~v, svydesign(ids = ids, weights = ONE,
                                                                data = data.frame(v = v)))))
table_of <- function(cv, lev, ref, times, ids = ~1) {
  row <- function(q, a, t, e, ic) data.frame(quantity = q, arm = a, time = t, estimate = e, se = se(ic, ids))
  rows <- list(); add <- function(...) rows[[length(rows) + 1]] <<- row(...)
  rmst <- function(a, t) list(surv = 1 + sum(sapply(seq_len(t - 1), function(s) cv[[paste(a, s)]]$surv)),
    ic = Reduce(`+`, lapply(seq_len(t - 1), function(s) cv[[paste(a, s)]]$ic)))
  last <- max(times)
  for (a in lev) { for (t in times) { r <- cv[[paste(a, t)]]; add("survival", a, t, r$surv, r$ic) }
    r <- rmst(a, last); add("rmst", a, last, r$surv, r$ic) }
  for (a in setdiff(lev, ref)) { for (t in times) { r <- cv[[paste(a, t)]]; b <- cv[[paste(ref, t)]]
      add("survival_diff", a, t, r$surv - b$surv, r$ic - b$ic) }
    r <- rmst(a, last); b <- rmst(ref, last); add("rmst_diff", a, last, r$surv - b$surv, r$ic - b$ic) }
  do.call(rbind, rows)
}
two <- as.character(0:1); three <- c("drug", "mix", "none"); all <- 1:6
base <- curves(d$a2)
# ---- survtmle itself at two horizons: the composition must be the same number
gap <- 0
for (t0 in c(2, 6)) {
  e <- ifelse(d$time > t0, 0, d$any); f <- paste0("trt*(", paste0("I(t==", 2:t0, ")", collapse = "+"), "+x+z)")
  r <- suppressWarnings(survtmle(ftime = pmin(d$time, t0), ftype = e, trt = d$a2,
    adjustVars = d[, c("x", "z")], t0 = t0, glm.trt = "x+z", glm.ftime = f, glm.ctime = f,
    method = "hazard", returnIC = TRUE, maxIter = 60, tol = 1e-12, gtol = 1e-4))
  cut <- curves(d$a2, K = t0)
  mine <- sapply(two, function(a) 1 - cut[[paste(a, t0)]]$surv)
  msd <- sapply(two, function(a) se(cut[[paste(a, t0)]]$ic)) * sqrt((n - 1) / n)
  gap <- max(gap, abs(r$est[, 1] - mine), abs(sqrt(diag(r$var)) / msd - 1))
}
cat("largest gap to survtmle:", gap, "\n"); stopifnot(gap < 5e-7)

out <- list(gap_to_survtmle = gap,
  plain = table_of(base, two, "0", all),
  reference = table_of(base, two, "1", c(2, 4)),
  onestep = table_of(curves(d$a2, est = "onestep"), two, "0", all),
  weights = table_of(curves(d$a2, d$wt), two, "0", all),
  onestep_weights = table_of(curves(d$a2, d$wt, est = "onestep"), two, "0", all),
  folds = table_of(curves(d$a2, fold = d$fold), two, "0", all),
  cluster = table_of(base, two, "0", all, ~d$cl),
  three_arms = table_of(curves(d$a3, d$wt), three, "none", c(3, 5), ~d$cl),
  versions = list(R = R.version.string, survtmle = as.character(packageVersion("survtmle")),
                  survey = as.character(packageVersion("survey"))))
write_json(out, file.path(here, "opt27_survival_tmle_R.json"), digits = 17, auto_unbox = TRUE)
