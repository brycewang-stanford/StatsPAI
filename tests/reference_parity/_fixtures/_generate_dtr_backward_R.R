# Reference numbers for sp.a_learning / sp.snmm / sp.q_learning.
#
#   R_LIBS=~/.statspai-rlib-pc-forest1 Rscript \
#     tests/reference_parity/_fixtures/_generate_dtr_backward_R.R
#
# Reads _fixtures/dtr_backward.csv, writes _fixtures/dtr_backward_R.json.
#
# * DTRreg::DTRreg(method = "gest", weight = "none"): G-estimation of the
#   blip parameters. dtr = TRUE carries the optimal-regime pseudo-outcome
#   back (A-learning); dtr = FALSE carries the blip-to-zero outcome back
#   (structural nested mean model). The treatment-free model is the
#   intercept DTRreg always includes: with a logistic treatment model on
#   the same history its coefficient drops out of the blip equation
#   (the score equation of the logit makes sum (A - pi) H = 0), so psi is
#   the solution of sum (A - pi) H (Y - A H'psi) = 0.
# * DynTxRegime::qLearn with linear main-effect and contrast models on the
#   same history: backward-induction Q-learning.
suppressPackageStartupMessages({
  library(DTRreg)
  library(DynTxRegime)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
d <- read.csv(file.path(here, "dtr_backward.csv"))

configs <- list(
  k3_baseline = list(
    actions = c("a1", "a2", "a3"),
    hist = list(c("b0", "x1"), c("b0", "a1", "x1", "x2"),
                c("b0", "a1", "x1", "a2", "x2", "x3"))
  ),
  k2_nobaseline = list(
    actions = c("a1", "a2"),
    hist = list(c("x1"), c("a1", "x1", "x2"))
  )
)

rhs <- function(v) as.formula(paste("~", paste(v, collapse = " + ")))

gest <- function(cfg, dtr) {
  K <- length(cfg$actions)
  blip <- lapply(cfg$hist, rhs)
  treat <- lapply(seq_len(K), function(k)
    as.formula(paste(cfg$actions[k], "~", paste(cfg$hist[[k]], collapse = " + "))))
  tf <- rep(list(~ 1), K)
  m <- DTRreg(d$y, blip.mod = blip, treat.mod = treat, tf.mod = tf, data = d,
              method = "gest", weight = "none", var.estim = "none", dtr = dtr)
  out <- list(
    psi = lapply(m$psi, as.numeric),
    treatment_free_intercept = lapply(m$beta, as.numeric),
    propensity_range = lapply(m$analysis$A.hat, range)
  )
  if (dtr) {
    # opt.treat of a stage after the first is evaluated with the EARLIER
    # actions replaced by their recommended values (covariates as observed)
    out$opt_treat <- lapply(m$analysis$opt.treat, as.integer)
    # outcome had the estimated regime been followed from stage 1 on: the
    # stage-1 pseudo-outcome plus the stage-1 regret
    out$value <- mean(m$analysis$Y[[1]] + m$analysis$regret[[1]])
  }
  out
}

qlearn <- function(cfg) {
  K <- length(cfg$actions)
  fit <- NULL
  stages <- vector("list", K)
  for (k in K:1) {
    mo_main <- buildModelObj(model = rhs(cfg$hist[[k]]), solver.method = "lm")
    mo_cont <- buildModelObj(model = rhs(cfg$hist[[k]]), solver.method = "lm")
    response <- if (is.null(fit)) d$y else fit
    fit <- qLearn(moMain = mo_main, moCont = mo_cont, data = d,
                  response = response, txName = cfg$actions[k], verbose = FALSE)
    ot <- optTx(fit)
    stages[[k]] <- list(
      coef = as.list(coef(fit)$outcome$Combined),
      opt_treat = as.integer(ot$optimalTx),
      advantage = as.numeric(ot$decisionFunc[, 2] - ot$decisionFunc[, 1])
    )
  }
  list(value = as.numeric(estimator(fit)), stages = stages)
}

res <- list(
  meta = list(
    R = R.version.string,
    DTRreg = as.character(packageVersion("DTRreg")),
    DynTxRegime = as.character(packageVersion("DynTxRegime")),
    modelObj = as.character(packageVersion("modelObj")),
    n = nrow(d)
  )
)
for (nm in names(configs)) {
  cfg <- configs[[nm]]
  res[[nm]] <- list(
    a_learning = gest(cfg, TRUE),
    snmm = gest(cfg, FALSE),
    q_learning = qlearn(cfg)
  )
}
writeLines(toJSON(res, digits = 17, auto_unbox = TRUE, pretty = TRUE),
           file.path(here, "dtr_backward_R.json"))
