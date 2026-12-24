# R numbers for difference-in-differences functions whose other reference is
# Stata: fixest (didregress), etwfe + marginaleffects (jwdid), Rfuzzydid
# (fuzzy_did), eventstudyr (xtevent_smpath). Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_side_s2_did_R.R
suppressPackageStartupMessages({
  library(fixest); library(etwfe); library(Rfuzzydid); library(eventstudyr)
})
setFixest_nthreads(1)
# Richardson Jacobians: the default forward difference is good to 1e-6 only
options(marginaleffects_numDeriv = list(method = "Richardson"),
        marginaleffects_safe = FALSE)
fx <- "tests/reference_parity/_fixtures/"
source(paste0(fx, "_side_s2_put.R"))
rd <- function(f) read.csv(paste0(fx, f))

## ---- didregress: within estimator, clustered by the group ----------------
d <- rd("didregress_mpdta.csv")
for (s in c("two_group", "staggered")) for (x in c("none", "x")) {
  dd <- if (s == "two_group") d[d$first_treat %in% c(0, 2006), ] else d
  f <- if (x == "x") lemp ~ d + x | countyreal + year else lemp ~ d | countyreal + year
  # didregress counts every absorbed effect, xtdidregress none of those
  # nested in the clusters
  for (k in c("full", "nonnested")) {
    m <- feols(f, dd, cluster = ~countyreal, ssc = ssc(K.fixef = k),
               fixef.tol = 1e-11)
    ct <- coeftable(m)["d", ]; ci <- confint(m, "d")
    putn(paste("dr", s, x, k, sep = "."),
        c(b = ct[[1]], se = ct[[2]], p = ct[[4]], lo = ci[[1]], hi = ci[[2]]))
  }
}

## ---- jwdid: Poisson ETWFE and its aggregations ----------------------------
# the cluster factor is G / (G - 1) only, as in ppmlhdfe
p <- rd("etwfe_poisson_jwdid_hettype.csv")
nok <- ssc(K.adj = FALSE)
for (cg in c("notyet", "never")) {
  m <- suppressMessages(etwfe(y ~ 1, tvar = year, gvar = g, data = p,
    family = "poisson", cgroup = cg, vcov = ~id, ssc = nok, glm.tol = 1e-12))
  for (ty in c("simple", "group", "calendar", "event")) {
    if (cg == "never" && ty == "event") next
    for (pr in c("response", "link")) {
      e <- as.data.frame(emfx(m, type = ty, predict = pr, compress = FALSE,
                              post_only = TRUE))
      lab <- if (ty == "simple") "all" else
        e[[c(group = "g", calendar = "year", event = "event")[ty]]]
      putn(paste("jw", cg, ty, pr, "b", sep = "."), setNames(e$estimate, lab))
      if (pr == "link")
        putn(paste("jw", cg, ty, pr, "se", sep = "."), setNames(e$std.error, lab))
    }
  }
}
# response-scale standard error with the unit effects in the model: explicit
# unit dummies, delta method over every coefficient (units with no count at
# all are dropped by the fit and enter the average as zeros)
pos <- p[ave(p$y, p$id, FUN = sum) > 0, ]
pos$cell <- ifelse(pos$g > 0 & pos$year >= pos$g, paste0("c", pos$g, "_", pos$year), "0")
X <- model.matrix(~ factor(id) + factor(year) + factor(cell), pos)
f <- glm.fit(X, pos$y, family = poisson(), control = glm.control(1e-15, 100))
mu <- f$fitted.values; bread <- solve(crossprod(X * sqrt(mu)))
sc <- rowsum(X * (pos$y - mu), pos$id)
V <- bread %*% crossprod(sc) %*% bread * 360 / 359  # 360 units in the data
tr <- pos$cell != "0"; cc <- grepl("cell", colnames(X))
X1 <- X[tr, ]; X0 <- X1; X0[, cc] <- 0
m1 <- exp(drop(X1 %*% f$coefficients)); m0 <- exp(drop(X0 %*% f$coefficients))
ntr <- sum(p$g > 0 & p$year >= p$g)
grad <- colSums(X1 * m1 - X0 * m0) / ntr
put("jw.dummies.b", sum(m1 - m0) / ntr)
put("jw.dummies.se", sqrt(sum(grad * (V %*% grad))))

## ---- fuzzy_did -------------------------------------------------------------
fz <- function(key, d, f, group = "g", ..., tc = TRUE, cic = TRUE) {
  r <- fuzzydid(d, f, group = group, time = "t", did = TRUE, tc = tc,
                cic = cic, nose = TRUE, ...)$late
  putn(paste0("fz.", key), setNames(r$estimate, r$estimator))
}
d2 <- rd("fuzzydid_2x2.csv"); d2$x2 <- factor(d2$x2)
dord <- rd("fuzzydid_ordered.csv"); dm <- rd("fuzzydid_multi.csv")
fz("2x2_base", d2, y ~ d)
fz("2x2_numerator", d2, y ~ d, numerator = TRUE)
fz("2x2_x1", d2, y ~ d + x1, cic = FALSE)
fz("2x2_x1_x2", d2, y ~ d + x1 + x2, cic = FALSE, treatment = "d")
fz("2x2_x1_ols_logit", d2, y ~ d + x1, cic = FALSE, modelx = c("ols", "logit"))
fz("2x2_x1_ols_probit", d2, y ~ d + x1, cic = FALSE, modelx = c("ols", "probit"))
fz("2x2_yb_x1_logit_logit", d2, yb ~ d + x1, cic = FALSE, modelx = c("logit", "logit"))
fz("ordered_base", dord, y ~ d)
fz("ordered_newcateg_1_3", dord, y ~ d, newcateg = c(1, 3))
fz("ordered_x1", dord, y ~ d + x1, cic = FALSE)
fz("multi_base", dm, y ~ d, group = "gt", group_forward = "gf")
fz("multi_newcateg_0_2", dm, y ~ d, group = "gt", group_forward = "gf", newcateg = c(0, 2))

## ---- xtevent_smpath --------------------------------------------------------
# lead / lag endpoints: window(k) is post + overidpost = k + 1, overidpre = k
sm <- function(key, data, k, x = NULL) {
  m <- EventStudy("OLS", data, "y", "z", "id", "t", controls = x, post = k,
                  overidpost = 1, pre = 0, overidpre = k, normalize = -1,
                  kernel = "fixest")
  e <- EventStudyPlot(m, smpath = TRUE, supt = NULL)$data
  putn(paste0("sm.", key, ".b"), setNames(e$estimate, e$label_num))
  putn(paste0("sm.", key, ".path"), setNames(e$smoothest_path, e$label_num))
}
sm("cont2", rd("xtevent_continuous.csv"), 2, "x")
sm("cont3", rd("xtevent_continuous.csv"), 3, "x")
sm("bin4", rd("xtevent_binary.csv"), 4)
save_side("side_s2_did_R.csv")
