# Why two Track A references sit off the optimum (2026-12-24):
#   26 lme4::glmer(nAGQ = 1): the tolerance of its inner penalised IRLS
#      (glmerControl tolPwrss, default 1e-7) and of its optimiser.
#   29 frontier::sfa: where it stops from its own start, and from StatsPAI's
#      committed optimum.
#   Rscript _generate_parts_c1_track_a_causes.R      (from the repository root)
suppressMessages({library(lme4); library(frontier); library(plm); library(jsonlite)})
here <- "tests/reference_parity/_fixtures"
py <- function(m) {
  r <- fromJSON(file.path("tests/r_parity/results", paste0(m, "_py.json")))$rows
  setNames(r$estimate, r$statistic)
}
d <- read.csv("tests/r_parity/data/26_glmm_logit.csv")
d$gid <- as.factor(d$gid)
glmm <- function(ctl) {
  f <- glmer(y ~ x1 + (1 | gid), data = d, family = binomial(link = "logit"),
             nAGQ = 1L, control = ctl)
  list(beta = unname(fixef(f)), se = unname(sqrt(diag(as.matrix(vcov(f))))),
       logLik = as.numeric(logLik(f)))
}
tight <- list(rhoend = 1e-12, maxfun = 1e5)
g <- list(
  default = glmm(glmerControl()),
  tight_optimizer = glmm(glmerControl(optimizer = "bobyqa", optCtrl = tight)),
  tight_both = glmm(glmerControl(optimizer = "bobyqa", optCtrl = tight,
                                 tolPwrss = 1e-13)))

p <- pdata.frame(read.csv("tests/r_parity/data/29_panel_sfa.csv"),
                 index = c("unit", "year"))
sfa_fit <- function(start = NULL) {
  a <- list(formula = lny ~ lnk + lnl, data = p, ineffDecrease = TRUE,
            truncNorm = FALSE, timeEffect = FALSE)
  if (!is.null(start)) a$startVal <- start
  f <- do.call(sfa, a)
  co <- coef(f)
  list(value = unname(c(co[1:3], sqrt(co["gamma"] * co["sigmaSq"]),
                        sqrt((1 - co["gamma"]) * co["sigmaSq"]))),
       logLik = as.numeric(logLik(f)), names = names(co))
}
o <- py("29_panel_sfa")
s2 <- o[["sigma_u"]]^2 + o[["sigma_v"]]^2
own <- sfa_fit()
start <- setNames(c(o[["beta_intercept"]], o[["beta_lnk"]], o[["beta_lnl"]],
                    s2, o[["sigma_u"]]^2 / s2), own$names)
v <- function(k) as.character(packageVersion(k))
writeLines(toJSON(list(
  versions = list(R = R.version.string, lme4 = v("lme4"), frontier = v("frontier")),
  glmm_logit = g, panel_sfa = list(own_start = own, statspai_start = sfa_fit(start))),
  digits = I(17), auto_unbox = TRUE, pretty = TRUE),
  file.path(here, "parts_c1_track_a_causes_R.json"))
