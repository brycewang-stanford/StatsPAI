# step(glm) paths for tests/reference_parity/test_stepwise_glm_parity.py
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_stepwise_glm_R.R
suppressMessages(library(jsonlite))
dir <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(dir, "marginaleffects_data.csv"))
d <- transform(d, x2 = x^2, z2 = z^2, xz = x * z, wx = w * x, wb = w * b,
               G = factor(g), s = 1.6 * x - z + 0.8 * w)
full <- ~ x + z + b + w + x2 + z2 + xz + wx + wb + G
families <- list(logit = list("y", binomial()), probit = list("y", binomial("probit")),
                 cloglog = list("y", binomial("cloglog")), poisson = list("cnt", poisson()))
ctl <- glm.control(epsilon = 1e-13, maxit = 100)
out <- list()
for (f in names(families)) for (crit in c("aic", "bic")) {
  for (mode in c("forward", "backward", "both_empty", "both_full")) {
    outcome <- families[[f]][[1]]
    empty <- glm(reformulate("1", outcome), families[[f]][[2]], d, control = ctl)
    everything <- glm(update(full, paste(outcome, "~ .")), families[[f]][[2]], d,
                      control = ctl)
    start <- if (mode %in% c("forward", "both_empty")) empty else everything
    s <- step(start, scope = list(lower = ~1, upper = full),
              direction = sub("_.*", "", mode), trace = 0,
              k = if (crit == "aic") 2 else log(nrow(d)))
    out[[paste(f, crit, mode, sep = "_")]] <- list(
      family = f, criterion = crit, mode = mode,
      steps = I(as.character(s$anova$Step)[-1]), path = I(s$anova$AIC),
      ll = as.numeric(logLik(s)), terms = I(attr(terms(s), "term.labels")))
  }
}
# A regressor that stands in for two others: it enters first and leaves again.
for (f in names(families)) {
  outcome <- families[[f]][[1]]
  s <- step(glm(reformulate("1", outcome), families[[f]][[2]], d, control = ctl),
            scope = list(lower = ~1, upper = ~ s + x + z), direction = "both",
            trace = 0)
  out[[paste(f, "aic_proxy", sep = "_")]] <- list(
    family = f, criterion = "aic", mode = "proxy",
    steps = I(as.character(s$anova$Step)[-1]), path = I(s$anova$AIC),
    ll = as.numeric(logLik(s)), terms = I(attr(terms(s), "term.labels")))
}
out$versions <- list(R = R.version.string)
write_json(out, file.path(dir, "stepwise_glm_R.json"), digits = 15, auto_unbox = TRUE,
           pretty = TRUE)
