# Reference values for sp.panel(method="re", random_method=, effect="twoways",
# iterate=) and sp.panel_lm_test. Run in this folder:
#   Rscript _generate_panel_ec_R.R
# Writes panel_ec_R.json from panel_ec_data.csv.
suppressMessages({library(plm); library(lme4); library(jsonlite)})
d <- read.csv("panel_ec_data.csv")
samples <- list(balanced = d, unbalanced = d[d$keep == 1, ], holes = d[d$holes == 1, ])
fo <- y ~ x1 + x2 + w
out <- list(versions = list(R = R.version.string, plm = as.character(packageVersion("plm")),
                            lme4 = as.character(packageVersion("lme4"))))
for (s in names(samples)) {
  p <- pdata.frame(samples[[s]], index = c("id", "t"))
  re <- list()
  for (e in c("individual", "twoways")) for (m in c("swar", "walhus", "amemiya", "nerlove")) {
    # plm refuses amemiya / nerlove with the time-invariant w
    f <- if (m %in% c("swar", "walhus")) fo else y ~ x1 + x2
    r <- plm(f, p, model = "random", effect = e, random.method = m)
    re[[paste(e, m, sep = "_")]] <- list(sigma2 = unname(as.numeric(ercomp(r)$sigma2)),
      names = names(ercomp(r)$sigma2), coef = as.list(coef(r)), se = as.list(sqrt(diag(vcov(r)))))
  }
  ml <- list()
  for (e in c("individual", "twoways")) for (reml in c(FALSE, TRUE)) {
    f <- if (e == "twoways") y ~ x1 + x2 + w + (1 | id) + (1 | t) else y ~ x1 + x2 + w + (1 | id)
    r <- lmer(f, samples[[s]], REML = reml, control = lmerControl(optimizer = "bobyqa",
              optCtrl = list(rhobeg = 0.01, rhoend = 1e-11)))
    v <- as.data.frame(VarCorr(r)); vv <- setNames(v$vcov, v$grp)
    ml[[paste(e, if (reml) "reml" else "ml", sep = "_")]] <- list(vcov = as.list(vv),
      coef = as.list(fixef(r)), se = as.list(sqrt(diag(as.matrix(vcov(r))))),
      logLik = as.numeric(logLik(r)))
  }
  pool <- plm(fo, p, model = "pooling")
  lm <- list()
  for (e in c("individual", "time", "twoways")) for (t in c("bp", "honda", "kw", "ghm")) {
    if (t == "ghm" && e != "twoways") next
    r <- plmtest(pool, effect = e, type = t)
    lm[[paste(t, e, sep = "_")]] <- c(unname(r$statistic), r$p.value)
  }
  for (k in c("ar", "re1", "re2", "j")) {
    r <- switch(k, ar = pbsytest(pool, test = "ar"), j = pbsytest(pool, test = "j"),
                re1 = pbsytest(pool, test = "re", re.normal = TRUE),
                re2 = pbsytest(pool, test = "re", re.normal = FALSE))
    lm[[paste0("pbsy_", k)]] <- c(unname(r$statistic), r$p.value)
  }
  if (s == "balanced") for (a in c("twosided", "onesided")) {
    r <- pbltest(fo, p, alternative = a); lm[[paste0("pbl_", a)]] <- c(unname(r$statistic), r$p.value)
  }
  out[[s]] <- list(re = re, ml = ml, lm = lm)
}
write_json(out, "panel_ec_R.json", auto_unbox = TRUE, digits = NA, pretty = TRUE)
