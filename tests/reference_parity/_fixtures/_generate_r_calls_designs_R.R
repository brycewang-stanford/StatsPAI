# R's classic tests and its packages for causal designs, one call per line, for
# the translations of sp.from_r. Run from this directory, after
# _generate_r_calls_R.R:
#   Rscript _generate_r_calls_designs_R.R
suppressPackageStartupMessages({
  library(did2s); library(didimputation); library(gsynth); library(DRDID)
  library(bacondecomp); library(rddensity)
})
fixest::setFixest_notes(FALSE); fixest::setFixest_nthreads(1)
df <- merge(read.csv("stata_more_commands_data.csv"), read.csv("r_calls_extra.csv"), by = "tt")
set.seed(1229)
# staggered adoption: 90 units, 10 years, cohorts 4, 6, 8 and never (0)
panel <- expand.grid(year = 1:10, id = 1:90)
panel$g <- c(0, 4, 6, 8)[(panel$id - 1) %% 4 + 1]
panel$treat <- as.integer(panel$g > 0 & panel$year >= panel$g)
panel$state <- (panel$id - 1) %/% 6 + 1
panel$x1 <- round(rnorm(900), 6)
panel$w <- round(runif(90, 0.5, 2)[panel$id], 6)
panel$rel <- ifelse(panel$treat == 1, panel$year - panel$g + 1, 0)
panel$y <- round(rnorm(90)[panel$id] + 0.1 * panel$year + 0.5 * panel$x1 +
  panel$treat * (0.5 + 0.1 * (panel$year - panel$g)) + rnorm(900), 6)
# two periods for DRDID
two <- data.frame(id = rep(1:300, each = 2), post = rep(0:1, 300))
z1 <- round(rnorm(300), 6); z2 <- round(rnorm(300), 6)
d <- as.integer(runif(300) < plogis(0.4 * z1 - 0.3 * z2))
two$z1 <- z1[two$id]; two$z2 <- z2[two$id]; two$d <- d[two$id]
two$sw <- round(runif(300, 0.5, 2), 6)[two$id]
two$y <- round(rnorm(300)[two$id] + two$z1 + two$post * (0.5 * two$z1 + two$d) + rnorm(600), 6)
# interactive fixed effects, 40 units and 25 periods, 6 treated after period 18
fac <- matrix(rnorm(50), 25, 2); lam <- matrix(rnorm(80), 40, 2)
sim <- expand.grid(time = 1:25, unit = 1:40)
sim$D <- as.integer(sim$unit <= 6 & sim$time > 18)
sim$X1 <- round(rnorm(1000), 6)
sim$Y <- round(rowSums(fac[sim$time, ] * lam[sim$unit, ]) + 0.3 * sim$X1 +
  sim$D * 2 + rnorm(1000, sd = 0.3), 6)
rdd <- data.frame(x = round(c(rnorm(700, 0.2), rnorm(300, 0.6, 0.3)), 6))
save <- function(d, name) write.csv(d, paste0("r_calls_", name, ".csv"), row.names = FALSE)
save(panel, "panel"); save(two, "two"); save(sim, "sim"); save(rdd, "rdd")

tests <- c(
  't.test(yy ~ bb, data = df)',
  't.test(yy ~ bb, data = df, var.equal = TRUE, conf.level = 0.9)',
  't.test(df$yy, mu = 0.5)',
  't.test(df$x1, df$x2, paired = TRUE)',
  't.test(df$x1, df$x2)',
  't.test(yy ~ bb, data = df, alternative = "less")',
  'wilcox.test(yy ~ bb, data = df)',
  'wilcox.test(yy ~ bb, data = df, exact = FALSE, correct = FALSE)',
  'wilcox.test(t ~ bb, data = df[df$tt <= 60, ])',
  'wilcox.test(df$x1, df$x2, paired = TRUE)',
  'wilcox.test(df$yy, mu = 1, exact = TRUE)',
  'kruskal.test(yy ~ g, data = df)',
  'kruskal.test(df$yy, df$g)',
  'oneway.test(yy ~ g, data = df, var.equal = TRUE)',
  'shapiro.test(df$yy)',
  'cor.test(df$x1, df$yy)',
  'cor.test(~ x1 + yy, data = df, conf.level = 0.9)',
  'var.test(yy ~ bb, data = df)',
  'var.test(df$x1, df$x2, alternative = "greater")',
  'prop.test(c(40, 60), c(100, 120))',
  'prop.test(c(40, 60), c(100, 120), correct = FALSE)',
  'rddensity(X = rdd$x, c = 0)',
  'rddensity(rdd$x, c = 0.5, p = 3)',
  'rddensity(rdd$x, c = 0, h = c(0.5, 0.6))'
)
models <- c(
  'did2s(panel, yname = "y", first_stage = ~ 0 | id + year, second_stage = ~ i(treat, ref = FALSE), treatment = "treat", cluster_var = "id")',
  'did2s(panel, yname = "y", first_stage = ~ x1 | id + year, second_stage = ~ treat, treatment = "treat", cluster_var = "state")',
  'did2s(panel, "y", ~ 0 | id + year, ~ i(rel, ref = 0), "treat", "state", weights = "w")',
  'did_imputation(data = panel, yname = "y", gname = "g", tname = "year", idname = "id")',
  'did_imputation(panel, "y", "g", "year", "id", first_stage = ~ x1 | id + year, cluster_var = "state")',
  'did_imputation(panel, "y", "g", "year", "id", horizon = c(0, 1, 2))',
  'did_imputation(panel, "y", "g", "year", "id", wname = "w")',
  'drdid(yname = "y", tname = "post", idname = "id", dname = "d", xformla = ~ z1 + z2, data = two)',
  'drdid(yname = "y", tname = "post", idname = "id", dname = "d", xformla = ~ z1 + z2, data = two, estMethod = "trad")',
  'drdid(yname = "y", tname = "post", idname = "id", dname = "d", xformla = ~ z1 + z2, data = two, panel = FALSE)',
  'drdid("y", "post", "id", "d", ~ z1, two, weightsname = "sw")',
  'bacon(y ~ treat, data = panel, id_var = "id", time_var = "year")',
  'gsynth(Y ~ D, data = sim, index = c("unit", "time"), force = "two-way", CV = TRUE, r = c(0, 5), se = FALSE)',
  'gsynth(Y ~ D + X1, data = sim, index = c("unit", "time"), force = "two-way", CV = FALSE, r = 2)'
)
rows <- data.frame(call = character(), term = character(), b = character(), se = character())
f <- function(v) if (length(v) == 0 || is.null(v) || is.na(v)) "" else formatC(as.numeric(v), digits = 17, format = "g")
add <- function(call, term, b, se = NA) rows[nrow(rows) + 1, ] <<- list(call, term, f(b), f(se))
for (call in tests) {
  m <- suppressWarnings(eval(parse(text = call)))
  if (inherits(m, "CJMrddensity")) {
    add(call, "p", m$test$p_jk); add(call, "statistic", m$test$t_jk)
    add(call, "h_left", m$h$left); add(call, "h_right", m$h$right); next
  }
  add(call, "statistic", m$statistic); add(call, "p", m$p.value)
  if (!is.null(m$conf.int) && !grepl("alternative", call)) {
    add(call, "low", m$conf.int[1]); add(call, "high", m$conf.int[2])
  }
}
for (call in models) {
  extra <- if (grepl("^gsynth", call)) ", tol = 1e-10, parallel = FALSE)" else ")"
  m <- suppressWarnings(suppressMessages(eval(parse(text = sub("\\)$", extra, call)))))
  if (inherits(m, "fixest")) {
    s <- fixest::coeftable(m)
    for (i in seq_len(nrow(s))) add(call, rownames(s)[i], s[i, 1], s[i, 2])
  } else if (inherits(m, "drdid")) {
    add(call, "att", m$ATT, m$se)
  } else if (inherits(m, "gsynth")) {
    add(call, "att", m$att.avg); add(call, "factors", m$r.cv)
    if (!is.null(m$beta) && length(m$beta) && !is.na(m$beta[1])) add(call, "beta", m$beta[1])
  } else if (grepl("^bacon", call)) {
    add(call, "twfe", sum(m$estimate * m$weight))
    for (k in unique(m$type)) add(call, k, sum(m$weight[m$type == k]))
  } else {
    m <- as.data.frame(m)
    for (i in seq_len(nrow(m))) add(call, m$term[i], m$estimate[i], m$std.error[i])
  }
}
write.table(rows, "r_calls_designs_R.csv", sep = "\t", row.names = FALSE, quote = FALSE)
for (p in c("did2s", "didimputation", "gsynth", "DRDID", "bacondecomp", "rddensity"))
  cat(p, as.character(packageVersion(p)), "\n")
