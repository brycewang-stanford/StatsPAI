# Value of an estimated treatment rule, R polle (policy_learn + policy_eval).
# Linear learners everywhere, so the only random element is the fold split,
# which polle returns and the Python test reuses.
suppressMessages({library(polle); library(data.table)})
set.seed(7)
n <- 400
d <- data.table(x = round(rnorm(n), 6), z = round(rnorm(n), 6))
d$a2 <- rbinom(n, 1, plogis(.5 * d$x - .3 * d$z))
p <- cbind(1, exp(.4 * d$z), exp(.4 * d$x)); p <- p / rowSums(p)
d$a3 <- apply(p, 1, function(q) sample(0:2, 1, prob = q))
d$y2 <- round(d$z + d$a2 * (d$x + .3 * d$z) + rnorm(n), 6)
d$y3 <- round(d$z + (d$a3 == 1) * d$x + (d$a3 == 2) * d$z + rnorm(n), 6)
out <- list(); folds <- list()
put <- function(case, name, value)
  out[[length(out) + 1]] <<- data.frame(case = case, name = name, value = value)
run <- function(case, a, y, learner, M, gm = g_glm(~ x + z)) {
  dd <- d[, c("x", "z", a, y), with = FALSE]
  if (a == "a3") dd[[a]] <- as.character(dd[[a]])
  pd <- policy_data(dd, action = a, covariates = c("x", "z"), utility = y)
  set.seed(11)
  pe <- policy_eval(pd, policy_learn = learner, g_models = gm,
                    q_models = q_glm(~ A * (x + z)), M = M)
  put(case, "value", coef(pe)[1])
  put(case, "se", sqrt(vcov(pe)[1]))
  if (M > 1) {
    f <- integer(n); for (k in seq_along(pe$folds)) f[pe$folds[[k]]] <- k - 1L
    folds[[case]] <<- f
  }
}
blip <- function(...) policy_learn(type = "blip",
  control = control_blip(blip_models = q_glm(~ x + z), ...))
run("binary_in_sample", "a2", "y2", blip(), 1)
run("binary_cross_fit", "a2", "y2", blip(), 4)
run("binary_only_x", "a2", "y2", policy_learn(type = "blip",
  control = control_blip(blip_models = q_glm(~ x))), 4)
ok <- requireNamespace("nnet", quietly = TRUE)
drql <- policy_learn(type = "drql", control = control_drql(qv_models = q_glm(~ x + z)))
res <- try(run("three_cross_fit", "a3", "y3", drql, 4, gm = g_empir(~1)), silent = TRUE)
if (inherits(res, "try-error")) print(res)
for (k in names(folds)) d[[paste0("fold_", k)]] <- folds[[k]]
write.csv(d, "optimal_rule.csv", row.names = FALSE)
r <- do.call(rbind, out); r$version <- paste0("polle ", packageVersion("polle"))
write.csv(r, "optimal_rule_r.csv", row.names = FALSE)
