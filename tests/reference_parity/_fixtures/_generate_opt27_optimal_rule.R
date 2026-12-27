# Options of sp.optimal_rule.
#
#   R_LIBS=<library with polle> Rscript _generate_opt27_optimal_rule.R
#
# "polle_*": R polle, policy_learn(type = "blip" / "drql") + policy_eval, with a
# utility of -y (maximize = FALSE), a quantile threshold on the blip (budget),
# alpha (min_propensity) and a known treatment probability. polle has no observation
# weights or clusters, and its variance leaves out the budget. Those cases
# are composed from glm / lm, glm(quasibinomial, offset) for the TMLE, and
# survey::svymean of the influence function; the composition must equal polle
# where both apply, or this script stops.
suppressMessages({library(polle); library(data.table); library(survey); library(jsonlite)})
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
d <- read.csv(file.path(here, "opt27_tmle_curves.csv")); n <- nrow(d); ONE <- rep(1, n)
ctl <- glm.control(epsilon = 1e-14, maxit = 100)
# a treatment probability that is known: polle takes it as a learner that returns it
suppressMessages(library(SuperLearner))
SL.known <- function(Y, X, newX, family, ...) list(pred = plogis(newX[, "lp"]), fit = structure(list(), class = "SL.known"))
predict.SL.known <- function(object, newdata, ...) plogis(newdata[, "lp"])

polle_value <- function(y, a, control, type = "blip", alpha = 0, g = g_glm(~ x + z), M = 1) {
  dd <- data.table(d[, c("x", "z")], lp = qlogis(d$pk), a = d[[a]], y = y)
  if (a == "a3") dd$a <- as.character(dd$a)
  pd <- policy_data(dd, action = "a", covariates = c("x", "z", "lp"), utility = "y")
  pe <- policy_eval(pd, policy_learn = policy_learn(type = type, control = control, alpha = alpha),
                    g_models = g, q_models = q_glm(~ A * (x + z)), M = M)
  list(value = unname(coef(pe)), se = sqrt(vcov(pe)[1]) * sqrt(n / (n - 1)),
       treated = mean(get_policy_actions(pe)$d != "0"), folds = pe$folds)
}

# value of the blip rule with two arms, everything written out
rule <- function(y, a, w = ONE, fold = NULL, sign = 1, ref = 0, budget = NULL, floor = 0,
                 known = NULL, est = "onestep", ids = ~1, bin = FALSE, lim = 0) {
  w <- w / mean(w); A <- d[[a]]; dd <- data.frame(y = y, A = A, x = d$x, z = d$z, w = w)
  Q <- g <- P <- matrix(0, n, 2); tau <- numeric(n); fam <- if (bin) quasibinomial() else gaussian()
  for (k in if (is.null(fold)) 0 else unique(fold)) {
    te <- if (is.null(fold)) 1:n else which(fold == k)
    tr <- if (is.null(fold)) 1:n else which(fold != k)
    q <- sapply(0:1, function(j) predict(glm(y ~ x + z, fam, dd[tr, ][A[tr] == j, ],
      weights = w, control = ctl), dd, type = "response"))
    p1 <- if (is.null(known)) predict(glm(A ~ x + z, quasibinomial, dd[tr, ], weights = w,
      control = ctl), dd, type = "response") else known
    p1 <- pmin(pmax(p1, lim), 1 - lim); p <- cbind(1 - p1, p1)
    s <- q + cbind(A == 0, A == 1) / p * (y - q)
    dd$b <- sign * (s[, 2 - ref] - s[, 1 + ref])   # gain of the other arm over ref
    gain <- predict(lm(b ~ x + z, dd[tr, ], weights = w), dd)
    if (floor > 0) {  # an arm is closed when it is improbable, unless it is the likelier one
      gain[p[, 2 - ref] < floor] <- -Inf
      if (is.null(budget)) gain[p[, 1 + ref] < floor] <- Inf }
    t0 <- 0; share <- 0
    if (!is.null(budget)) { v <- w[tr] / sum(w[tr]); gt <- gain[tr]
      # t0 = inf{t : P(gain > t) <= budget}, over the gains that occur
      if (sum(v[gt > 0]) > budget) {
        t0 <- min(Filter(function(t) sum(v[gt > t]) <= budget + 1e-12, sort(unique(gt))))
        share <- max(0, budget - sum(v[gt > t0])) / sum(v[gt == t0]) } }
    take <- (gain > t0) + (t0 > 0) * (gain == t0) * share
    P[te, 2 - ref] <- take[te]; P[te, 1 + ref] <- 1 - take[te]
    Q[te, ] <- q[te, ]; g[te, ] <- p[te, ]; tau[te] <- t0
  }
  value <- function(P) { at <- cbind(1:n, A + 1); H <- P[at] / g[at]
    if (est == "tmle") {
      L <- if (bin) 0 else min(y); R <- if (bin) 1 else max(y) - min(y)
      o <- qlogis(pmin(pmax((Q - L) / R, 1e-5), 1 - 1e-5))
      e <- coef(glm((y - L) / R ~ 0 + H + offset(o[at]), quasibinomial, weights = w, control = ctl))
      Qs <- plogis(o + e * P / g) * R + L; m <- rowSums(P * Qs); psi <- mean(w * m)
      return(list(psi = psi, ic = w * (H * (y - Qs[at]) + m - psi))) }
    m <- rowSums(P * Q) + H * (y - Q[at]); psi <- mean(w * m); list(psi = psi, ic = w * (m - psi)) }
  se <- function(v) as.numeric(SE(svymean(~v, svydesign(ids = ids, weights = ONE, data = data.frame(v = v)))))
  r <- value(P); treated <- P[, 2 - ref]
  if (!is.null(budget)) r$ic <- r$ic - sign * tau * w * (treated - budget)
  e0 <- value(cbind(ONE, 0 * ONE)); e1 <- value(cbind(0 * ONE, ONE)); m0 <- mean(w * y)
  row <- function(name, e, ic) data.frame(parameter = name, estimate = e, se = se(ic))
  list(treated = mean(w * treated), table = rbind(row("E[Y(rule)]", r$psi, r$ic),
    row("E[Y(0)]", e0$psi, e0$ic), row("E[Y(1)]", e1$psi, e1$ic),
    row("rule - 0", r$psi - e0$psi, r$ic - e0$ic), row("rule - 1", r$psi - e1$psi, r$ic - e1$ic),
    row("rule - observed", r$psi - m0, r$ic - w * (y - m0))))
}
same <- function(p, r, tol = 1e-8, se = TRUE) stopifnot(abs(p$value / r$table$estimate[1] - 1) < tol,
  !se || abs(p$se / r$table$se[1] - 1) < tol)
blip <- function(...) control_blip(blip_models = q_glm(~ x + z), ...)
out <- list()
add <- function(name, p, r, ...) { if (!is.null(p)) { same(p, r, ...); r$polle <- p[1:3] }; out[[name]] <<- r }
add("plain", polle_value(d$y2, "a2", blip()), rule(d$y2, "a2"))
add("minimize", polle_value(-d$y2, "a2", blip()), local({ r <- rule(-d$y2, "a2")
  s <- rule(d$y2, "a2", sign = -1); stopifnot(abs(r$table$estimate[1] + s$table$estimate[1]) < 1e-10)
  r$table <- s$table; r$table$estimate <- -r$table$estimate; r }))
out$minimize$table$estimate <- -out$minimize$table$estimate; out$minimize$polle$value <- -out$minimize$polle$value
# 480 rows: a budget of 0.25 treats 120; the 75.1% quantile lies past the 120th
# largest gain, so that exactly these are above polle's threshold
add("budget", polle_value(d$y2, "a2", blip(quantile_prob_threshold = .7495)), rule(d$y2, "a2", budget = .25),
    se = FALSE)
add("min_propensity", polle_value(d$y2, "a2", blip(), alpha = .45), rule(d$y2, "a2", floor = .45))
add("propensity", polle_value(d$y, "ak", blip(), g = g_sl(~ lp, SL.library = "SL.known", env = globalenv(), cvControl = list(V = 2))), rule(d$y, "ak", known = d$pk))
# cross-fitted, on polle's own folds: only a check of the composition
# (the budget is left out here: polle takes its quantile inside each training fold)
p <- polle_value(d$b2, "a2", blip(), M = 4, alpha = .4)
pf <- integer(n); for (k in 1:4) pf[p$folds[[k]]] <- k
same(p, rule(d$b2, "a2", fold = pf, floor = .4))
f <- d$fold
for (e in c("onestep", "tmle")) { put <- function(k, ...) out[[paste(k, e, sep = "_")]] <<- rule(..., est = e)
  put("plain", d$y2, "a2", fold = f); put("minimize", d$y2, "a2", fold = f, sign = -1)
  put("binary", d$b2, "a2", fold = f, bin = TRUE)
  put("budget", d$y2, "a2", fold = f, budget = .25)
  put("budget_minimize_reference", d$y2, "a2", fold = f, budget = .2, sign = -1, ref = 1)
  put("weights", d$y2, "a2", w = d$wt, fold = f); put("cluster", d$y2, "a2", fold = f, ids = ~d$cl)
  put("budget_weights_cluster", d$y2, "a2", w = d$wt, fold = f, ids = ~d$cl, budget = .3)
  put("min_propensity", d$y2, "a2", fold = f, floor = .45)
  put("min_propensity_budget", d$y2, "a2", fold = f, floor = .45, budget = .15)
  put("propensity", d$y, "ak", fold = f, known = d$pk)
  put("propensity_weights_budget", d$y, "ak", w = d$wt, fold = f, known = d$pk, budget = .3)
}
drql <- control_drql(qv_models = q_glm(~ x + z))
out$three_arms <- polle_value(d$y3, "a3", drql, "drql", g = g_empir(~ 1))[1:2]
out$versions <- list(R = R.version.string, polle = as.character(packageVersion("polle")),
                     survey = as.character(packageVersion("survey")))
write_json(out, file.path(here, "opt27_optimal_rule_R.json"), digits = 17, auto_unbox = TRUE)
