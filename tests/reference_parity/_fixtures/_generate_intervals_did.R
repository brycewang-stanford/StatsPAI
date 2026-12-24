# p-values and 95% / 90% limits as the R difference-in-differences packages
# report them, for test_intervals_did_parity.py: did (tidy), etwfe::emfx,
# did2s (a fixest object), fixest::sunab, didimputation and DRDID (95% limits only).
# Data: did_commands_data.csv. Run from this folder:
#   Rscript _generate_intervals_did.R
suppressPackageStartupMessages({
  library(did); library(etwfe); library(did2s); library(didimputation)
  library(DRDID); library(fixest)
})
source("_intervals_dump.R")
setFixest_nthreads(1)
options(marginaleffects_numDeriv = list(method = "Richardson"))
d <- read.csv("did_commands_data.csv")
d$st <- d$id %% 23
d$tr <- d$g > 0 & d$year >= d$g
d$cnt <- floor(exp(d$y / 4) * 3)

# --- did: tidy() of att_gt and aggte, analytic, pointwise ---------------------
two <- function(spec, f, term) {
  a <- tidy(f(0.05)); b <- tidy(f(0.10))
  a <- a[!is.na(a$std.error), ]; b <- b[!is.na(b$std.error), ]
  for (i in seq_len(nrow(a))) {
    iv_row(spec, as.character(term(a))[i], a$estimate[i], a$std.error[i], a$p.value[i],
           a$point.conf.low[i], a$point.conf.high[i],
           b$point.conf.low[i], b$point.conf.high[i])
  }
}
gt <- function(alp, ...) {
  att_gt("y", "year", "id", "g", data = d, alp = alp, bstrap = FALSE,
         cband = FALSE, ...)
}
two("did_cells", function(al) gt(al, xformla = ~x1),
    function(t) paste(t$group, t$time, sep = "_"))
two("did_event", function(al) aggte(gt(al, xformla = ~x1), type = "dynamic", alp = al,
                                    bstrap = FALSE, cband = FALSE),
    function(t) t$event.time)

# --- etwfe::emfx --------------------------------------------------------------
fits <- list(etwfe = etwfe(y ~ 0, tvar = year, gvar = g, data = d, vcov = ~id),
             etwfe_never = etwfe(y ~ 0, tvar = year, gvar = g, data = d, vcov = ~id,
                                 cgroup = "never"))
for (nm in names(fits)) {
  for (ty in c("simple", "group", "calendar", "event")) {
    a <- as.data.frame(emfx(fits[[nm]], type = ty))
    b <- as.data.frame(emfx(fits[[nm]], type = ty, conf_level = 0.90))
    key <- switch(ty, simple = "simple", group = a$g, calendar = a$year, event = a$event)
    for (i in seq_len(nrow(a))) {
      if (is.na(a$std.error[i]) || a$std.error[i] == 0) next
      iv_row(paste(nm, ty, sep = "_"), as.character(key[i]), a$estimate[i],
             a$std.error[i], a$p.value[i], a$conf.low[i], a$conf.high[i],
             b$conf.low[i], b$conf.high[i])
    }
  }
}

# --- fixest::sunab, aggregated over the treated observations: t(G - 1) ----------
d$g_inf <- ifelse(d$g == 0, 10000, d$g)
s <- summary(feols(y ~ sunab(g_inf, year) | id + year, d, cluster = ~id), agg = "att")
ct <- coeftable(s)
iv_wald("sunab_att", setNames(ct[, 1], "ATT"), ct[, 2], ct[, 4], confint(s), confint(s, level = 0.90),
        length(unique(d$id)) - 1)

# --- did2s: Student t with N - 1 through fixest --------------------------------
s <- did2s(d, "y", ~0 | id + year, ~i(tr, ref = FALSE), "tr", "id", verbose = FALSE)
ct <- coeftable(s)
iv_wald("did2s", setNames(ct[, 1], "ATT"), ct[, 2], ct[, 4], confint(s),
        confint(s, level = 0.90), nobs(s) - 1)
d$rel <- ifelse(d$g > 0, pmax(d$year - d$g, -2), 99)
s <- did2s(d, "y", ~0 | id + year, ~i(rel, ref = 99), "tr", "id", verbose = FALSE)
ct <- coeftable(s)
iv_wald("did2s_event", setNames(ct[, 1], sub("^rel::", "", rownames(ct))), ct[, 2],
        ct[, 4], confint(s), confint(s, level = 0.90), nobs(s) - nrow(ct))

# --- didimputation: 95% limits, no p-value -------------------------------------
im <- as.data.frame(did_imputation(d, "y", "g", "year", "id", horizon = TRUE))
for (i in seq_len(nrow(im))) {
  iv_row("didimputation", im$term[i], im$estimate[i], im$std.error[i], NA,
         im$conf.low[i], im$conf.high[i])
}

# --- DRDID: 95% limits (1.96 rounded), p-value printed only --------------------
w <- transform(d[d$g %in% c(0, 2004) & d$year %in% c(2003, 2005), ], D = as.integer(g > 0))
for (m in c("trad", "imp")) {
  r <- drdid(y ~ x1 + x2, data = w, yname = "y", tname = "year", idname = "id",
             dname = "D", panel = TRUE, estMethod = m)
  iv_row(paste0("DRDID_", m), "ATT", r$ATT, r$se, NA, r$lci, r$uci)
}
iv_write("intervals_did_R.csv")
