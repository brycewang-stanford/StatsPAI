# Options and outputs of the DiD-family functions that earlier parity fixtures
# left out. Writes parts_m2_did_R.json, read by
# ../test_parts_m2_did_parity.py. Every input file is committed by another
# generator. Run in this folder:
#   Rscript _generate_parts_m2_did.R
# Packages: fixest 0.14.0, did 2.5.1, bacondecomp, TwoWayFEWeights 2.1.0,
# CohortHonestDiD 1.1.1, DIDHAD 2.0.0, spdep, jsonlite.
suppressPackageStartupMessages({
  library(fixest); library(did); library(jsonlite); library(spdep)
})
setFixest_notes(FALSE)
setFixest_nthreads(1)
out <- list(meta = lapply(
  c(fixest = "fixest", did = "did", bacondecomp = "bacondecomp",
    TwoWayFEWeights = "TwoWayFEWeights", CohortHonestDiD = "CohortHonestDiD",
    DIDHAD = "DIDHAD", spdep = "spdep"),
  function(p) as.character(packageVersion(p))))
out$meta$R <- R.version.string

# lincom after feols: estimate, se, t(df) p and limits
lin <- function(m, w, df) {
  b <- coef(m)[names(w)]; V <- vcov(m)[names(w), names(w), drop = FALSE]
  e <- sum(w * b); s <- sqrt(drop(t(w) %*% V %*% w)); q <- qt(0.975, df)
  list(coef = e, se = s, p = 2 * pt(-abs(e / s), df), lo = e - q * s, hi = e + q * s)
}
tab <- function(m, nm) {
  ci <- confint(m)
  list(names = nm, coef = unname(coef(m)[nm]), se = unname(se(m)[nm]),
       p = unname(pvalue(m)[nm]), lo = ci[nm, 1], hi = ci[nm, 2])
}

# ---- design_robust_event_study: fixest's own default covariance ------------
d <- read.csv("design_robust_es_data.csv")
d$rel <- ifelse(d$g > 0, d$t - d$g, NA)
samples <- list(balanced = d, unbalanced = d[d$keep == 1, ])
cases <- list(
  balanced_w3_unit = list("balanced", 3, 3, "id"),
  balanced_w2_state = list("balanced", 2, 2, "st"),
  unbalanced_w3_unit = list("unbalanced", 3, 3, "id"),
  unbalanced_w2_state = list("unbalanced", 2, 2, "st"))
out$design_robust <- lapply(cases, function(cs) {
  s <- samples[[cs[[1]]]]
  ks <- setdiff(seq(-cs[[2]], cs[[3]]), -1)
  nm <- paste0("es_", ifelse(ks < 0, paste0("m", -ks), ks))
  for (j in seq_along(ks)) s[[nm[j]]] <- as.numeric(!is.na(s$rel) & s$rel == ks[j])
  s$post_bin <- as.numeric(!is.na(s$rel) & s$rel > cs[[3]])
  f <- as.formula(paste("y ~", paste(c(nm, "post_bin"), collapse = "+"), "| id + t"))
  m <- feols(f, s, cluster = as.formula(paste0("~", cs[[4]])), fixef.tol = 1e-11,
             fixef.iter = 100000)
  post <- nm[ks >= 0]
  c(list(sample = cs[[1]], leads = cs[[2]], lags = cs[[3]], cluster = cs[[4]]),
    tab(m, nm),
    list(avg = lin(m, setNames(rep(1 / length(post), length(post)), post),
                   length(unique(s[[cs[[4]]]])) - 1)))
})

# ---- spatial_did ----------------------------------------------------------
d <- read.csv("dec20_spatial_did.csv")
W <- as.matrix(read.csv("dec20_spatial_did_W.csv"))
units <- sort(unique(d$unit))
Wn <- W / ifelse(rowSums(W) == 0, 1, rowSums(W))
lagw <- function(v) {  # W v within each period
  o <- numeric(length(v))
  for (tt in unique(d$time)) {
    i <- which(d$time == tt); x <- setNames(v[i], d$unit[i])[as.character(units)]
    o[i] <- (Wn %*% x)[match(d$unit[i], units)]
  }
  o
}
d$wd <- lagw(d$d)
G <- length(unique(d$unit)); R_ <- length(unique(d$region))
total <- c(d = 1, wd = 1)
m1 <- feols(y ~ d + wd | unit + time, d, cluster = ~unit)
m2 <- feols(y ~ d + wd + x | unit + time, d, cluster = ~region)
m3 <- feols(y ~ d + wd | unit + time, d, vcov = "hetero")
out$spatial_did <- list(
  unit = c(tab(m1, c("d", "wd")), list(total = lin(m1, total, G - 1))),
  region = c(tab(m2, c("d", "wd", "x")), list(total = lin(m2, total, R_ - 1))),
  robust = c(tab(m3, c("d", "wd")),
             list(total = lin(m3, total, degrees_freedom(m3, "t")))))
first <- tapply(ifelse(d$d == 1, d$time, NA), d$unit, function(v) suppressWarnings(min(v, na.rm = TRUE)))
rel <- d$time - first[as.character(d$unit)]
rel[!is.finite(rel)] <- NA
ks <- setdiff(seq(max(min(rel, na.rm = TRUE), -5), min(max(rel, na.rm = TRUE), 5)), -1)
nm <- character(0)
for (k in ks) {
  a <- paste0("E", ifelse(k < 0, paste0("m", -k), k))
  d[[a]] <- as.numeric(!is.na(rel) & rel == k)
  d[[paste0("W", a)]] <- lagw(d[[a]])
  nm <- c(nm, a, paste0("W", a))
}
f <- as.formula(paste("y ~", paste(nm, collapse = "+"), "| unit + time"))
mes <- feols(f, d, cluster = ~unit)
leads <- nm[grepl("^Em", nm)]; wleads <- paste0("W", leads)
chi <- function(v) drop(coef(mes)[v] %*% solve(vcov(mes)[v, v], coef(mes)[v]))
out$spatial_did$event <- c(list(k = ks), tab(mes, nm),
                           list(chi_direct = chi(leads), chi_spill = chi(wleads)))
lw <- mat2listw(Wn, style = "W", zero.policy = TRUE)
res <- resid(m1)
I <- sapply(sort(unique(d$time)), function(tt) {
  i <- which(d$time == tt); i <- i[match(units, d$unit[i])]
  moran.test(res[i], lw, zero.policy = TRUE)$estimate[["Moran I statistic"]]
})
out$spatial_did$moran_by_period <- I

# ---- harvest_did: precision weights on did's cells ---------------------------
h <- read.csv("did_synth_misc_harvest.csv")
a <- att_gt("y", "t", "id", "g", data = h, control_group = "notyettreated",
            base_period = "universal", bstrap = FALSE, cband = FALSE)
psi <- as.matrix(a$inffunc); n <- nrow(psi); e <- a$t - a$group
hz <- function(k) {
  j <- which(e == k); w <- 1 / a$se[j]^2; w <- w / sum(w)
  list(att = sum(w * a$att[j]), psi = drop(psi[, j, drop = FALSE] %*% w))
}
ks <- setdiff(sort(unique(e)), -1)
H <- lapply(ks, hz)
att <- sapply(H, `[[`, "att"); P <- sapply(H, `[[`, "psi")
s <- sqrt(colSums(P^2)) / n
po <- ks >= 0; w <- (1 / s[po]^2) / sum(1 / s[po]^2)
V <- crossprod(P[, !po]) / n^2
out$harvest_composed <- list(
  k = ks, att = att, se = s, overall = sum(w * att[po]),
  overall_se = sqrt(sum((P[, po] %*% w)^2)) / n, weights = w,
  pre_chi2 = drop(att[!po] %*% solve(V, att[!po])))

# ---- influence functions with options; aggte with balance_e ------------------
mp <- read.csv("cs_parity_mpdta.csv")
mp$first.treat <- mp$first_treat
mp$region <- mp$state
runs <- list(
  cov = list(xformla = ~lpop, panel = TRUE),
  cov_reg = list(xformla = ~lpop, panel = TRUE, est_method = "reg"),
  cov_ipw = list(xformla = ~lpop, panel = TRUE, est_method = "ipw"),
  rc = list(xformla = ~1, panel = FALSE),
  rc_cov = list(xformla = ~lpop, panel = FALSE),
  cluster = list(xformla = ~1, panel = TRUE, clustervars = "region"))
agg <- function(a, ...) {
  g <- aggte(a, bstrap = FALSE, cband = FALSE, ...)
  list(overall = g$overall.att, overall_se = g$overall.se, egt = g$egt,
       att = g$att.egt, se = g$se.egt)
}
out$influence <- lapply(runs, function(r) {
  a <- do.call(att_gt, c(list(
    yname = "lemp", tname = "year", idname = "countyreal", gname = "first.treat",
    data = mp, control_group = "nevertreated", base_period = "varying",
    bstrap = FALSE, cband = FALSE), r))
  psi <- as.matrix(a$inffunc)
  list(group = a$group, time = a$t, att = a$att, se = a$se, n = nrow(psi),
       # rows in did's own order: a norm, a cross product and a sorted column
       # identify the matrix without its row labels
       cross = crossprod(psi) / nrow(psi), sorted_last = sort(psi[, ncol(psi)]),
       simple = agg(a, type = "simple"), dynamic = agg(a, type = "dynamic"),
       balance1 = agg(a, type = "dynamic", balance_e = 1),
       group_agg = agg(a, type = "group"), calendar = agg(a, type = "calendar"))
})

# ---- joint Wald test on the leads of the CS event study ----------------------
castle <- read.csv("../../../src/statspai/datasets/data/castle_2013.csv")
castle$gvar <- ifelse(is.na(castle$effyear), 0, castle$effyear)
wald <- function(a, pick) {
  g <- aggte(a, type = "dynamic", bstrap = FALSE, cband = FALSE)
  P <- g$inf.function$dynamic.inf.func.e; j <- which(pick(g$egt) & !is.na(g$se.egt))
  V <- crossprod(P[, j, drop = FALSE]) / nrow(P)^2; b <- g$att.egt[j]
  s <- drop(b %*% solve(V, b))
  list(e = g$egt[j], stat = s, df = length(j), p = pchisq(s, length(j), lower.tail = FALSE))
}
a1 <- att_gt("lemp", "year", "countyreal", "first.treat", data = mp,
             base_period = "universal", bstrap = FALSE, cband = FALSE)
a2 <- att_gt("lemp", "year", "countyreal", "first.treat", data = mp, xformla = ~lpop,
             base_period = "varying", bstrap = FALSE, cband = FALSE)
out$pretrends <- list(mp_universal = wald(a1, function(e) e < -1),
                      mp_varying = wald(a2, function(e) e < 0),
                      mp_window = wald(a2, function(e) e < 0 & e >= -2))

# ---- twfe_decomposition without a never-treated group -------------------------
cs <- castle[castle$gvar > 0, ]
cs$treat <- as.numeric(cs$year >= cs$gvar)
b <- bacondecomp::bacon(l_homicide ~ treat, data = cs, id_var = "sid",
                        time_var = "year", quietly = TRUE)
m <- feols(l_homicide ~ treat | sid + year, cs, cluster = ~sid)
w <- TwoWayFEWeights::twowayfeweights(cs, "l_homicide", "sid", "year", "treat", type = "feTR")
out$bacon <- list(rows = b[, c("treated", "untreated", "estimate", "weight", "type")],
                  fit = tab(m, "treat"),
                  dcdh = list(n_plus = w$nr_plus, n_minus = w$nr_minus,
                              sum_plus = w$sum_plus, sum_minus = w$sum_minus))

# ---- twowayfeweights(type = "fdTR") -------------------------------------------
fd <- read.csv("dcdh_textbook_data.csv")
fdtr <- function(...) {
  w <- TwoWayFEWeights::twowayfeweights(fd, "dy", "g", "year", "dd", type = "fdTR",
                                        D0 = "d", ...)
  c(w[intersect(names(w), c("beta", "nr_plus", "nr_minus", "nr_weights", "sum_plus",
                            "sum_minus", "sensibility", "sensibility2"))],
    list(weights = w$dat_result))
}
out$fdtr <- list(plain = fdtr(summary_measures = TRUE),
                 controls = fdtr(summary_measures = TRUE, controls = "x"))

# ---- cate_pretrend_test: clusters of several units ---------------------------
z <- read.csv("fe_forest_ops.csv")
u <- z[z$d == 0, ]
u$rel <- ifelse(u$cohort > 0, u$time - u$cohort, NA)
leads <- c()
for (g in c("hi", "lo")) for (k in 1:2) {
  v <- paste0(g, "_m", k); leads <- c(leads, v)
  u[[v]] <- as.numeric(u$grp == g & !is.na(u$rel) & u$rel == -k)
}
u$cell <- u$unit %% 23
m <- feols(as.formula(paste("y ~", paste(leads, collapse = "+"), "| unit + time")), u,
           cluster = ~cell, fixef.tol = 1e-11)
bb <- coef(m)[leads]; V <- vcov(m)[leads, leads]
Rq <- rbind(c(-1, 0, 1, 0), c(0, -1, 0, 1)); r <- Rq %*% bb
out$cate_pretrend <- c(tab(m, leads), list(
  n_clusters = length(unique(u$cell)), joint = drop(bb %*% solve(V, bb)),
  equal = drop(t(r) %*% solve(Rq %*% V %*% t(Rq), r))))

# ---- cohort_anchored_event_study: the author's package ------------------------
sim <- read.csv("design_robust_es_data.csv")
sub <- sim[sim$id <= 48, ]
sub$D <- as.numeric(sub$g > 0 & sub$t >= sub$g)
cf <- CohortHonestDiD::cohort_fit(data = sub, index = c("id", "t"), Y = "y", D = "D",
                                  estimator = "cs_nt")
info <- cf$coordinate_info
out$cohort_anchored <- list(cohort = info$cohort, event_time = info$event_time,
                            beta = unname(cf$betahat), sizes = as.list(cf$cohort_sizes))

# ---- cluster_staggered_rollout: uneven periods, holes ------------------------
cl <- read.csv("cluster_staggered_data.csv")
cal <- c(2000, 2001, 2003, 2004, 2007, 2008, 2012, 2013, 2015)
tt <- sort(unique(cl$time)); stopifnot(length(tt) == length(cal))
cl$year <- cal[match(cl$time, tt)]
# cohort 2 starts in a year nobody is observed in: 2005 is between 2004 and 2007
gs <- sort(unique(cl$first_treat[cl$first_treat > 0]))
cl$start <- ifelse(cl$first_treat == 0, 0, ifelse(cl$first_treat == gs[1], 2005, 2008))
cell <- aggregate(y ~ cluster + year + start, cl, mean)
holes <- cell[(cell$cluster * 7 + match(cell$year, cal) * 3) %% 11 != 0, ]
roll <- function(dd, unb) {
  a <- att_gt("y", "year", "cluster", "start", data = dd, control_group = "nevertreated",
              base_period = "universal", est_method = "reg", bstrap = FALSE,
              cband = FALSE, allow_unbalanced_panel = unb)
  list(group = a$group, time = a$t, att = a$att)
}
out$rollout <- list(cal = cal, uneven = roll(cell, FALSE), holes = roll(holes, TRUE))

# ---- did_had: kernels, linear trends, cumulative dose --------------------------
hd <- read.csv("../../stata_parity/option_parity/data_87_did_had.csv")
had <- function(..., data = hd) {
  r <- DIDHAD::did_had(data, "y", "g", "t", "d", graph_off = TRUE, ...)
  as.data.frame(r$results$resmat)
}
# a dose that changes after adoption, and one more pre-period
lng <- hd
lng$d <- lng$d * (1 + 0.2 * (lng$g %% 3) * (lng$t - 4))
extra <- lng[lng$t == 1, ]; at5 <- lng[lng$t == 5, ]
extra$y <- extra$y + 0.3 * at5$y[match(extra$g, at5$g)]
extra$t <- 0
lng <- rbind(lng, extra)
out$did_had <- list(
  tri = had(effects = 3, placebo = 2, kernel = "tri"),
  uni = had(effects = 3, placebo = 2, kernel = "uni"),
  gau = had(effects = 3, placebo = 2, kernel = "gau"),
  trends = had(effects = 3, placebo = 1, trends_lin = TRUE),
  dynamic = had(effects = 3, placebo = 2, dynamic = TRUE),
  long_trends = had(effects = 3, placebo = 2, trends_lin = TRUE, data = lng),
  long_dynamic = had(effects = 3, placebo = 2, dynamic = TRUE, data = lng),
  long_both = had(effects = 3, placebo = 2, trends_lin = TRUE, dynamic = TRUE, data = lng))

writeLines(toJSON(out, digits = 17, auto_unbox = TRUE, na = "string", null = "null"),
           "parts_m2_did_R.json")
