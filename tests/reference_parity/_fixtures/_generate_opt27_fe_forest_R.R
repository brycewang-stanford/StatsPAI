# Options of the post-fit functions of a causal forest with two-way fixed
# effects, on predictions and priorities that the CSV fixes.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_fe_forest_R.R
#   then, in _fixtures/: stata-mp -b do _generate_opt27_fe_forest_Stata.do
# Writes opt27_fe_forest.csv and opt27_fe_forest_R.json.
#
# The variance rule 'forest' centres the treated residuals on the forest's
# prediction before the cohort x period blocks: did_imputation() on y - tau d
# has the same weights and those residuals, hence that standard error.
# The dyadic variance of Aronow, Samii and Assenova is composed: with N
# members, sum over i of V(rows of member i in one cluster, every other pair in
# its own) minus (N - 1) V(clustered by pair) counts every pair of rows that
# shares a member once.
suppressMessages({library(fixest); library(didimputation); library(sandwich)
library(grf); library(jsonlite)})
setFixest_estimation(fixef.tol = 1e-11) # also inside did_imputation()
here <- "tests/reference_parity/_fixtures/"
set.seed(2701)
pairs <- t(combn(LETTERS[1:12], 2)); m <- nrow(pairs)
u <- data.frame(a = pairs[, 1], b = pairs[, 2], unit = 7 * sample(900, m),
  cohort = sample(c(0, 2003, 2005, 2006), m, TRUE, c(.4, .2, .2, .2)),
  x1 = rnorm(m), alpha = rnorm(m))
d <- merge(u, data.frame(time = 2000:2008)); n <- nrow(d)
d$x2 <- rnorm(n) + .3 * d$alpha; d$z <- rnorm(n) + .1 * (d$time - 2000)
d$d <- as.integer(d$cohort > 0 & d$time >= d$cohort)
d$tau <- .4 + .5 * d$x1 + .2 * d$x2 + rnorm(n) * .1
d$y <- d$alpha + .1 * (d$time - 2000)^1.3 + .4 * d$x2 - .3 * d$z +
  d$d * (.4 + .8 * d$x1) + rnorm(n) * .7
d$prio <- round(d$x1 + .5 * d$x2, 1) # with ties
d$keep <- as.integer(d$z > -.2)
d <- d[-sample(which(d$cohort == 0 | d$time != d$cohort), 40), ]
d <- d[sample(nrow(d)), c("a", "b", "unit", "time", "cohort", "d", "y", "x1", "x2",
                          "z", "tau", "prio", "keep")]
num <- c("y", "x1", "x2", "z", "tau"); d[num] <- lapply(d[num], round, 5)
# rank weights of the RATE over the treated cells, averaged over ties
rank_weights <- function(p, target) {
  k <- seq_along(p); n <- length(p); o <- order(-p)
  w <- if (target == "AUTOC") rev(cumsum(rev(1 / k))) - 1 else
    (n - k + 1) / n - (n + 1) / (2 * n)
  out <- numeric(n); out[o] <- w / n
  ave(out, p)
}
on <- d$d == 1
d$u_autoc <- d$u_qini <- 0
d$u_autoc[on] <- rank_weights(d$prio[on], "AUTOC")
d$u_qini[on] <- rank_weights(d$prio[on], "QINI")
write.csv(format(d, digits = 17, trim = TRUE), paste0(here, "opt27_fe_forest.csv"),
          row.names = FALSE, quote = FALSE)
d <- read.csv(paste0(here, "opt27_fe_forest.csv")); on <- d$d == 1
d$y_less <- d$y - d$tau * d$d
out <- list(n = nrow(d))

bjs <- function(w, rule = "bjs", controls = FALSE, cluster = NULL) {
  d$w <- w * on
  fs <- if (controls) ~ x2 + z | unit + time else NULL
  run <- function(yname) as.data.frame(did_imputation(d, yname = yname,
    gname = "cohort", tname = "time", idname = "unit", wtr = "w", first_stage = fs,
    cluster_var = cluster))
  a <- run("y")
  c(a$estimate, if (rule == "bjs") a$std.error else run("y_less")$std.error)
}
for (rule in c("bjs", "forest")) for (controls in c(FALSE, TRUE)) {
  key <- paste0(rule, if (controls) "_controls" else "")
  out$att[[key]] <- bjs(rep(1, nrow(d)), rule, controls)
  out$subset[[key]] <- bjs(d$keep, rule, controls)
  out$years[[key]] <- lapply(2003:2008, function(t) bjs(d$time == t, rule, controls))
}
out$n_years <- sapply(2003:2008, function(t) sum(on & d$time == t))
out$subset$n <- sum(on & d$keep == 1)
d$half <- d$unit %% 5
out$att$cluster5 <- bjs(rep(1, nrow(d)), "forest", FALSE, "half")
members <- LETTERS[1:12]
for (k in seq_along(members)) d[[paste0("m", k)]] <-
  ifelse(d$a == members[k] | d$b == members[k], -1, d$unit)
dyadic <- function(w, rule) {
  by <- sapply(1:12, function(k) bjs(w, rule, FALSE, paste0("m", k))[2]^2)
  sqrt(sum(by) - 11 * bjs(w, rule)[2]^2)
}
out$dyadic <- list(att_bjs = dyadic(rep(1, nrow(d)), "bjs"),
  att_forest = dyadic(rep(1, nrow(d)), "forest"),
  member_a = bjs(d$a == "C" | d$b == "C", "forest")[1])

# the scores, and grf's RATE on them
fs <- feols(y ~ 1 | unit + time, d[!on, ], fixef.tol = 1e-11)
gamma <- d$y[on] - predict(fs, d[on, ])
for (target in c("AUTOC", "QINI")) {
  r <- rank_average_treatment_effect.fit(gamma, d$prio[on], target = target, q = c(.25, .5, 1))
  set.seed(9) # grf's half-sample bootstrap; whole units are drawn
  b <- rank_average_treatment_effect.fit(gamma, d$prio[on], target = target, q = 1,
    R = 5000, clusters = d$unit[on])
  out$rate[[target]] <- list(estimate = r$estimate, toc = r$TOC$estimate,
    bootstrap_se = b$std.err)
}

# the regression on within-transformed variables
W <- demean(d[, c("y", "d")], d[, c("unit", "time")], tol = 1e-13)
g <- data.frame(y = W[, 1], mean = W[, 2] * mean(d$tau), dev = W[, 2] * (d$tau - mean(d$tau)))
m <- lm(y ~ 0 + mean + dev, g)
out$within <- list(coef = unname(coef(m)))
for (type in paste0("HC", 0:3)) out$within[[type]] <-
  unname(sqrt(diag(vcovCL(m, cluster = d$unit, type = type))))

# leads by groups of the units' mean prediction
q <- function(G) {
  s <- tapply(d$tau, d$unit, mean)
  setNames(((rank(s, ties.method = "first") - 1) * G) %/% length(s) + 1, names(s))
}
for (G in 2:3) {
  v <- d[!on, ]; v$g <- q(G)[as.character(v$unit)]
  names <- c()
  for (a in seq_len(G)) for (k in 1:2) {
    s <- paste0("g", a, "_", k); names <- c(names, s)
    v[[s]] <- as.numeric(v$g == a & v$cohort > 0 & v$time - v$cohort == -k)
  }
  f <- feols(as.formula(paste("y ~", paste(names, collapse = "+"), "| unit + time")), v,
             cluster = ~unit, fixef.tol = 1e-11)
  b <- coef(f)[names]; V <- vcov(f)[names, names]
  out$pretrend[[paste0("g", G)]] <- list(coef = unname(b), se = unname(sqrt(diag(V))),
    joint = drop(b %*% solve(V, b)))
}
# ---- the policy tree on the halves of fe_forest_ops.csv: smallest leaf, a
# covariate in the untreated model, clusters of units
p <- read.csv(paste0(here, "fe_forest_ops.csv")); p$twenty <- p$unit %% 20
impute <- function(h) {
  f <- feols(y ~ z | unit + time, h[h$d == 0, ])
  t <- h[h$d == 1, ]; t$score <- t$y - predict(f, t); t
}
fit <- impute(p[p$train == 1, ]); ev <- p[p$train == 0, ]; cells <- impute(ev)
tree <- policytree::policy_tree(as.matrix(fit[, c("x1", "x2")]), cbind(0, fit$score - .2),
  depth = 1, min.node.size = 80)
act <- predict(tree, as.matrix(cells[, c("x1", "x2")])) - 1
free <- policytree::policy_tree(as.matrix(fit[, c("x1", "x2")]), cbind(0, fit$score - .2),
  depth = 1, min.node.size = 1)
ev$w <- 0; ev$w[ev$d == 1] <- act; ev$all <- ev$d
a <- as.data.frame(did_imputation(ev, yname = "y", gname = "cohort", tname = "time",
  idname = "unit", wtr = c("w", "all"), first_stage = ~ z | unit + time,
  cluster_var = "twenty"))
out$policy <- list(value = tree$nodes[[1]]$split_value,
  variable = c("x1", "x2")[tree$nodes[[1]]$split_variable], policy = act,
  free = free$nodes[[1]]$split_value, share = mean(act), estimate = a$estimate, se = a$std.error)
out$versions <- as.list(sapply(c("fixest", "didimputation", "sandwich", "grf",
  "policytree"),
  function(p) as.character(packageVersion(p))))
write_json(out, paste0(here, "opt27_fe_forest_R.json"), digits = I(17), auto_unbox = TRUE)
