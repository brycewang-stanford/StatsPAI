# R reference: ivreg + sandwich, AER::ivreg, ivmodel, fixest, ivDiag. Usage: Rscript run_r.R DATA_DIR RLIB
# RLIB holds the current ivDiag (1.0.9). ivDiag 1.0.6 returns a different effective F when the
# model has controls and more than one instrument; see run_r_ivdiag_old.R.
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]; .libPaths(c(args[2], .libPaths()))
suppressPackageStartupMessages({library(ivreg); library(sandwich); library(ivmodel); library(fixest); library(ivDiag)})
setFixest_nthreads(2)
out <- function(case, key, x) for (i in seq_along(x)) cat(sprintf("RESULT %s %s%s %.12g\n", case, key, if (length(x) > 1) paste0(".", i) else "", as.numeric(x[i])))
cat(R.version.string, "\n")
for (p in c("AER", "ivreg", "sandwich", "ivmodel", "fixest", "ivDiag")) cat("VERSION", p, as.character(packageVersion(p)), "\n")

card <- read.csv(file.path(dir, "card.csv"))
xs <- c("exper", "expersq", "black", "south", "smsa")
for (case in c("just", "over")) {
  z <- if (case == "just") "nearc4" else c("nearc2", "nearc4")
  f <- as.formula(paste("lwage ~ educ +", paste(xs, collapse = "+"), "|", paste(c(xs, z), collapse = "+")))
  m <- ivreg::ivreg(f, data = card)
  out(case, "b", coef(m)["educ"])
  out(case, "se_iid", sqrt(vcov(m)["educ", "educ"]))
  for (h in c("HC0", "HC1")) out(case, paste0("se_", tolower(h)), sqrt(vcovHC(m, type = h)["educ", "educ"]))
  a <- AER::ivreg(f, data = card)
  out(case, "b_AER", coef(a)["educ"]); out(case, "se_iid_AER", sqrt(vcov(a)["educ", "educ"]))
  d <- summary(m, diagnostics = TRUE)$diagnostics
  out(case, "F_iid", d[grep("Weak", rownames(d))[1], "statistic"])
  out(case, "wu", d["Wu-Hausman", "statistic"])
  if (case == "over") out(case, "sargan", d["Sargan", "statistic"])
  # fixest, robust first stage and its own tests
  ff <- as.formula(paste("lwage ~", paste(xs, collapse = "+"), "| educ ~", paste(z, collapse = "+")))
  fx <- feols(ff, card, vcov = "HC1", notes = FALSE)
  out(case, "b_fixest", coef(fx)["fit_educ"]); out(case, "se_hc1_fixest", se(fx)["fit_educ"])
  out(case, "ivf_fixest", fitstat(fx, "ivf")[[1]]$stat); out(case, "ivwald_hc1_fixest", fitstat(fx, "ivwald")[[1]]$stat)
  if (case == "just") out(case, "kpr_hc1_fixest", fitstat(fx, "kpr")$kpr$stat)  # fixest: not available when over-identified
  out(case, "wh_fixest", fitstat(fx, "wh")$wh$stat)
  if (case == "over") out(case, "sargan_fixest", fitstat(fx, "sargan")$sargan$stat)
  # ivmodel: LIML and the homoskedastic AR and CLR sets
  im <- ivmodel(Y = card$lwage, D = card$educ, Z = as.matrix(card[z]), X = as.matrix(card[xs]))
  li <- LIML(im); out(case, "liml_b", li$point.est); out(case, "liml_se_iid", li$std.err); out(case, "liml_k", li$k)
  ar <- AR.test(im); out(case, "ar_stat_F", ar$Fstat); out(case, "ar_p", ar$p.value); out(case, "ar_ci", ar$ci[1, ])
  clr <- CLR(im); out(case, "clr_ci", clr$ci[1, ])
  # ivDiag: heteroskedasticity-robust effective F and AR
  out(case, "Feff_ivDiag", eff_F(card, "lwage", "educ", z, controls = xs, prec = 10))
  ra <- suppressMessages(AR_test(card, "lwage", "educ", z, controls = xs, prec = 10, parallel = FALSE))
  out(case, "ar_rob_ci_ivDiag", ra$ci); out(case, "ar_rob_F_ivDiag", ra$Fstat[1])
}

adh <- read.csv(file.path(dir, "adh.csv"))
for (case in c("adh_w", "adh_u")) {
  w <- if (case == "adh_w") adh$timepwt48 else NULL
  fx <- feols(d_sh_empl_mfg ~ l_shind_manuf_cbp | division + yr | d_tradeusch_pw ~ d_tradeotch_pw_lag, adh,
              weights = w, cluster = ~statefip, notes = FALSE)
  out(case, "b", coef(fx)["fit_d_tradeusch_pw"]); out(case, "se_cl", se(fx)["fit_d_tradeusch_pw"])
  out(case, "F_iid", fitstat(fx, "ivf")[[1]]$stat); out(case, "F_cl", fitstat(fx, "ivwald")[[1]]$stat)
  out(case, "wu_fixest", fitstat(fx, "wh")$wh$stat)
  # the same model with dummies, ivreg + sandwich
  m <- if (is.null(w)) ivreg::ivreg(d_sh_empl_mfg ~ d_tradeusch_pw + l_shind_manuf_cbp + factor(division) + factor(yr) | d_tradeotch_pw_lag + l_shind_manuf_cbp + factor(division) + factor(yr), data = adh) else
    ivreg::ivreg(d_sh_empl_mfg ~ d_tradeusch_pw + l_shind_manuf_cbp + factor(division) + factor(yr) | d_tradeotch_pw_lag + l_shind_manuf_cbp + factor(division) + factor(yr), data = adh, weights = timepwt48)
  out(case, "b_ivreg", coef(m)["d_tradeusch_pw"])
  out(case, "se_cl_ivreg", sqrt(vcovCL(m, cluster = adh$statefip, type = "HC1")["d_tradeusch_pw", "d_tradeusch_pw"]))
  dg <- summary(m, diagnostics = TRUE)$diagnostics; out(case, "F_iid_ivreg", dg[1, "statistic"]); out(case, "wu_ivreg", dg["Wu-Hausman", "statistic"])
  ef <- eff_F(adh, "d_sh_empl_mfg", "d_tradeusch_pw", "d_tradeotch_pw_lag", controls = "l_shind_manuf_cbp", FE = c("division", "yr"), cl = "statefip", weights = if (is.null(w)) NULL else "timepwt48", prec = 10)
  out(case, "Feff_cl_ivDiag", ef)
  ra <- suppressMessages(AR_test(adh, "d_sh_empl_mfg", "d_tradeusch_pw", "d_tradeotch_pw_lag", controls = "l_shind_manuf_cbp", FE = c("division", "yr"), cl = "statefip", weights = if (is.null(w)) NULL else "timepwt48", prec = 10, parallel = FALSE))
  out(case, "ar_cl_ci_ivDiag", ra$ci); out(case, "ar_cl_F_ivDiag", ra$Fstat[1])
}
