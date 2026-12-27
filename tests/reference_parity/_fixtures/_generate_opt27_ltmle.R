# Options of sp.ltmle, sp.ltmle_msm and sp.ltmle_survival (ltmle 1.3.0, GPL-2,
# black box, glm fits): gbounds that bind, one-period regimes, static mixed and
# dynamic regimes of a survival outcome.
#   Rscript _generate_opt27_ltmle.R
suppressPackageStartupMessages({ library(ltmle); library(jsonlite) })
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
# ltmle calls glm at R's default tolerance; its own options are left alone
d0 <- read.csv(file.path(here, "teffects_wide.csv")); n <- nrow(d0); out <- list()
effect <- function(f) { s <- summary(f)$effect.measures
  c(s$treatment$estimate, s$control$estimate, s$ATE$estimate, s$ATE$std.dev) }
fit <- function(y, abar, gb, one = FALSE) {
  d <- d0[, if (one) c("v", "L0", "A0", y) else c("v", "L0", "A0", "L1", "A1", y)]
  suppressMessages(ltmle(d, Anodes = if (one) "A0" else c("A0", "A1"), Lnodes = if (one) NULL else "L1",
    Ynodes = y, abar = abar, gbounds = gb, SL.library = NULL, estimate.time = FALSE, variance.method = "ic"))
}
rule <- cbind(d0$L0 > 0, d0$L1 > 0) * 1
for (y in c("Yb", "Y")) {
  for (gb in list(c(.01, 1), c(.35, 1), c(.35, .55))) {
    k <- paste(y, gb[1], gb[2], sep = "_"); f <- fit(y, list(c(1, 1), c(0, 0)), gb)
    out[[k]] <- effect(f)
    # how many cumulative probabilities the bounds move
    out[[paste0(k, "_moved")]] <- sum(abs(f$cum.g[, , 1] - f$cum.g.unbounded[, , 1]) > 1e-9)
  }
  out[[paste0(y, "_rule")]] <- effect(fit(y, list(rule, rule * 0 + 1), c(.35, 1)))
  out[[paste0(y, "_01")]] <- effect(fit(y, list(0, 1), c(.01, 1), one = TRUE))
  out[[paste0(y, "_10")]] <- effect(fit(y, list(1, 0), c(.01, 1), one = TRUE))
}
# ---- marginal structural model over the four static regimes
cmb <- rbind(c(0, 0), c(1, 0), c(0, 1), c(1, 1)); reg <- array(NA, c(n, 2, 4))
for (j in 1:4) for (t in 1:2) reg[, t, j] <- cmb[j, t]
sm <- array(rowSums(cmb), dim = c(4, 1, 1), dimnames = list(NULL, "cumA", NULL))
for (y in c("Yb", "Y")) for (gb in list(c(.35, 1), c(.35, .55))) {
  d <- d0[, c("v", "L0", "A0", "L1", "A1", y)]
  r <- suppressMessages(ltmleMSM(d, Anodes = c("A0", "A1"), Lnodes = "L1", Ynodes = y, regimes = reg,
    summary.measures = sm, working.msm = "Y ~ cumA", SL.library = NULL, estimate.time = FALSE,
    variance.method = "ic", gbounds = gb))
  out[[paste("msm", y, gb[1], gb[2], sep = "_")]] <- list(beta = unname(r$beta),
    se = unname(summary(r)$cmat[, 2]), iptw = unname(r$beta.iptw))
}
# ---- survival outcome
s0 <- read.csv(file.path(here, "ltmle_survival.csv"))
surv <- function(t, one, two) {
  d <- s0[, c("W", paste0(c("L", "A", "C", "Y"), rep(1:t, each = 4)))]
  for (v in paste0("C", 1:t)) d[[v]] <- BinaryToCensoring(is.uncensored = d[[v]])
  pick <- function(r) if (is.matrix(r)) r[, 1:t, drop = FALSE] else r[1:t]
  s <- summary(suppressMessages(ltmle(d, Anodes = paste0("A", 1:t), Cnodes = paste0("C", 1:t),
    Lnodes = paste0("L", 1:t), Ynodes = paste0("Y", 1:t), survivalOutcome = TRUE,
    abar = list(pick(one), pick(two)), variance.method = "ic", gbounds = c(.01, 1),
    estimate.time = FALSE)))$effect.measures
  c(s$treatment$estimate, s$treatment$std.dev, s$control$estimate, s$control$std.dev,
    s$ATE$estimate, s$ATE$std.dev)
}
L <- as.matrix(s0[, c("L1", "L2", "L3")]); L[is.na(L)] <- 0; up <- (L > 0) * 1
out$surv_static <- lapply(1:3, surv, one = c(1, 0, 1), two = c(0, 1, 1))
out$surv_dynamic <- lapply(1:3, surv, one = up, two = 1 - up)
out$versions <- list(R = R.version.string, ltmle = as.character(packageVersion("ltmle")))
write_json(out, file.path(here, "opt27_ltmle_R.json"), digits = 17, auto_unbox = TRUE)
