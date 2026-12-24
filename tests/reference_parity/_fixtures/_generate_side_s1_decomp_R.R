#!/usr/bin/env Rscript
# Second-side references in R for the decomposition family:
#   sp.melly_decompose, sp.machado_mata, sp.cfm_decompose
#       Counterfactual::counterfactual (method "qr" and "logit")
#   sp.mediation_decompose  regmedint::regmedint; CMAverse is not needed
#   sp.source_decompose     GiniDecompLY::gini_decomp_source
#   sp.subgroup_decompose   dineq::mld_decomp, dineq::gini_decomp
#   sp.shapley_inequality   weights of the Shapley value over lm() fits and
#                           dineq's Theil index, mean log deviation and Gini
#   Rscript tests/reference_parity/_fixtures/_generate_side_s1_decomp_R.R
suppressMessages({
  library(jsonlite); library(Counterfactual); library(regmedint)
  library(GiniDecompLY); library(dineq)
})
here <- "tests/reference_parity/_fixtures"
v <- function(p) as.character(packageVersion(p))
out <- list(`_meta` = list(R = R.version.string, Counterfactual = v("Counterfactual"),
  regmedint = v("regmedint"), GiniDecompLY = v("GiniDecompLY"), dineq = v("dineq")))

# --- Counterfactual 1.1 (archived) stops under R >= 4.3 because it applies
# `&&` to vectors. Give its functions the element-wise operator.
ns <- asNamespace("Counterfactual")
invisible(compiler::enableJIT(0))
for (n in ls(ns, all.names = TRUE)) {
  f <- get(n, ns)
  if (is.function(f) && any(grepl("&&", deparse(f), fixed = TRUE))) {
    e <- new.env(parent = ns)
    e[["&&"]] <- function(e1, e2) e1 & e2
    assignInNamespace(n, as.function(c(formals(f), body(f)), envir = e), ns = ns)
  }
}
d <- read.csv(file.path(here, "dq_wage.csv"))
d$male <- 1 - d$female
q <- c(.1, .25, .5, .75, .9)
cf <- function(group, method, nreg, d) {
  d$g <- d[[group]]
  sink(nullfile()); on.exit(sink())
  r <- counterfactual(log_wage ~ educ + exper + tenure, data = d, group = g,
    treatment = TRUE, decomposition = TRUE, quantiles = q, method = method,
    nreg = nreg, noboot = TRUE, printdeco = FALSE)
  lapply(r, function(x) as.numeric(x))
}
out$quantiles <- q
for (g in c("female", "male")) {
  out[[paste0("qr_", g)]] <- cf(g, "qr", 100, d)
  out[[paste0("logit_", g)]] <- cf(g, "logit", 40, d)
}
# 500 and 200 rows: the weights of the pooled values no longer sum to nreg / 2
few <- d[order(d$female), ][1:700, ]
for (n in c(100, 37)) out[[paste0("qr_female_700_", n)]] <- cf("female", "qr", n, few)

# --- regmedint: linear / linear with interaction, covariates at their means --
m <- read.csv(file.path(here, "dq_med.csv"))
r <- regmedint(m, yvar = "y", avar = "a", mvar = "m", cvar = c("c1", "c2"),
  a0 = 0, a1 = 1, m_cde = mean(m$m[m$a == 0]), c_cond = c(mean(m$c1), mean(m$c2)),
  mreg = "linear", yreg = "linear", interaction = TRUE)
s <- summary(r)$summary_myreg
out$regmedint <- list(terms = rownames(s), est = unname(s[, "est"]),
  se = unname(s[, "se"]), p = unname(s[, "p"]),
  lo = unname(s[, "lower"]), hi = unname(s[, "upper"]))

# --- Gini by source and by group ----------------------------------------------
w <- read.csv(file.path(here, "decomp_stata.csv"))
w$cell <- 1 + w$female + 2 * w$married
src <- function(x) list(source = x$income_source, share = x$Share, gini = x$Gini,
  corr = x$Gini_corr, abs = x$Absolute_Contribution, rel = x$Relative_Contribution)
out$source <- src(gini_decomp_source(w, wage, capital, transfer))
out$source_w <- src(gini_decomp_source(w, wage, capital, transfer, .wgt = tenure))
grp <- function(x) list(parts = unname(unlist(x[[1]])), groups = unname(unlist(x[[2]][[1]])),
  contribution = unname(unlist(x[[2]][[2]])))
for (z in c("female", "cell")) for (k in c("none", "tenure")) {
  wt <- if (k == "none") NULL else w$tenure
  out[[paste("mld", z, k, sep = "_")]] <- grp(mld_decomp(w$wage, w[[z]], wt))
  out[[paste("gini", z, k, sep = "_")]] <- grp(gini_decomp(w$wage, w[[z]], wt))
}

# --- Shapley value of inequality in the fitted values of lm() -----------------
x <- c("educ", "exper", "tenure")
val <- function(S, f) if (!length(S)) 0 else
  f(fitted(lm(reformulate(S, "wage"), data = d)))
shap <- function(f) sapply(x, function(k) {
  rest <- setdiff(x, k); tot <- 0
  for (s in 0:length(rest)) for (S in if (s) combn(rest, s, simplify = FALSE) else list(character()))
    tot <- tot + factorial(s) * factorial(length(rest) - s) / factorial(length(x)) *
      (val(c(S, k), f) - val(S, f))
  tot
})
out$shapley <- list(theil_t = unname(shap(theil.wtd)), theil_l = unname(shap(mld.wtd)),
  gini = unname(shap(gini.wtd)))
out$fitted_min <- min(fitted(lm(wage ~ educ + exper + tenure, data = d)))
write_json(out, file.path(here, "side_s1_decomp_R.json"), digits = I(17),
  auto_unbox = TRUE, pretty = TRUE)
