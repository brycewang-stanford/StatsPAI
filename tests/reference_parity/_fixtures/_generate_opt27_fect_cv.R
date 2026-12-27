#!/usr/bin/env Rscript
# Reference for tests/reference_parity/test_opt27_fect_cv_R_parity.py.
#
# fect(CV = TRUE) with the cross-validation options away from their defaults:
# cv.method, cv.prop, cv.nobs, cv.buffer, cv.donut, criterion and cv.rule.
# Two kinds of runs, all through the public fect():
#
# * "replay": the holdout cells are random, so the draws fect makes are
#   recorded (fect's own draw functions, wrapped to keep what they return)
#   and written next to the scores; StatsPAI replays them.
# * "fixed": a rolling design with no randomness left -- cv.prop = 1 takes
#   every eligible unit and min.T0 + cv.nobs = T leaves one possible anchor.
#   Every second unit lacks one early period, which makes it ineligible: it
#   keeps the hidden periods observed, so that their effects are identified.
#
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_fect_cv.R
suppressPackageStartupMessages({library(fect); library(jsonlite)})
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
ns <- asNamespace("fect")
cap <- new.env()
wrap <- function(name, many) {
  orig <- get(name, ns)
  unlockBinding(name, ns)
  assign(name, function(...) {
    r <- orig(...)
    cap$draws <- c(cap$draws, if (many) r else list(r))
    r
  }, envir = ns)
}
wrap("cv.sample", FALSE)
wrap(".build_cv_mask_rolling", TRUE)

unbalanced <- read.csv(file.path(here, "fect_stata.csv"))
late <- read.csv(file.path(here, "fect_cv_data.csv"))
late <- late[late$time <= 20, ]
onset <- tapply(ifelse(late$D == 1, late$time, Inf), late$id, min)
late <- late[onset[as.character(late$id)] >= 18, ]
late <- late[!(late$id %% 2 == 0 & late$time == 1 + late$id %% 3), ]

run <- function(data, formula, index, ...) {
  cap$draws <- list()
  set.seed(3)
  invisible(suppressMessages(capture.output(
    f <- fect(formula, data = data, index = index, CV = TRUE, se = FALSE,
              parallel = FALSE, tol = 1e-3, max.iteration = 5000, ...))))
  ife <- !is.null(f$CV.out.ife)
  tab <- if (ife) f$CV.out.ife else f$CV.out.mc
  list(selected = if (ife) f$r.cv else f$lambda.cv, att = f$att.avg,
       MSPE = unname(tab[, "MSPE"]), GMSPE = unname(tab[, "GMSPE"]),
       Moment = unname(tab[, "Moment"]),
       draws = lapply(cap$draws, function(d) list(cv = d$cv.id, est = d$est.id)))
}
U <- function(...) run(unbalanced, y ~ d + x1 + x2, c("id", "t"), k = 4, ...)
L <- function(...) {
  out <- run(late, Y ~ D + X1 + X2, c("id", "time"), k = 2, cv.prop = 1, ...)
  out$draws <- NULL
  out
}
out <- list(
  replay = list(
    ife_treated_gmspe_1pct = U(method = "ife", r = c(0, 4), cv.method = "treated_units",
                               criterion = "gmspe", cv.rule = "1pct"),
    mc_treated_gmspe_1pct = U(method = "mc", cv.method = "treated_units",
                              criterion = "gmspe", cv.rule = "1pct"),
    ife_block_moment = U(method = "ife", r = c(0, 4), cv.method = "block", cv.prop = 0.2,
                         cv.nobs = 4, cv.donut = 1, criterion = "moment", cv.rule = "min"),
    ife_rolling_prop_buffer = U(method = "ife", r = c(0, 4), cv.method = "rolling",
                                cv.prop = 0.5, cv.nobs = 2, cv.buffer = 3, cv.rule = "min"),
    mc_rolling_nobuffer = U(method = "mc", cv.method = "rolling", cv.prop = 0.4,
                            cv.nobs = 4, cv.buffer = 0, criterion = "gmspe",
                            cv.rule = "1pct")),
  fixed = list(
    buffer1 = L(method = "ife", r = c(0, 4), min.T0 = 17, cv.nobs = 3, cv.buffer = 1,
                cv.rule = "1pct"),
    buffer5 = L(method = "ife", r = c(0, 4), min.T0 = 17, cv.nobs = 3, cv.buffer = 5,
                criterion = "gmspe", cv.rule = "min"),
    nobs5 = L(method = "mc", min.T0 = 15, cv.nobs = 5, cv.buffer = 2, cv.rule = "1pct")),
  versions = list(R = R.version.string, fect = as.character(packageVersion("fect"))))
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE), file.path(here, "opt27_fect_cv_R.json"))
for (g in c("replay", "fixed")) for (n in names(out[[g]])) {
  o <- out[[g]][[n]]
  cat(n, " selected", o$selected, " att", o$att, " draws", length(o$draws), "\n")
}
