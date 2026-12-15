# fixest's Driscoll-Kraay and panel Newey-West on panel_hac_data.csv.
# Run inside this folder after _generate_linear_engine_data.py:
#   Rscript _generate_panel_hac_R.R
suppressMessages({library(fixest); library(jsonlite)})
setFixest_nthreads(1)
d <- read.csv("panel_hac_data.csv")
forms <- list(pooled = y ~ x + x2, unit = y ~ x + x2 | id,
              twoway = y ~ x + x2 | id + t, iv = y ~ x2 | id | en ~ z + z2)
hac <- function(kind, L) as.formula(sprintf(
  "%s(%d) ~ %s", kind, L, if (kind == "DK") "t" else "id + t"))
cases <- list()
one <- function(form, data, kind, L, weighted = FALSE, ssc_args = NULL) {
  m <- if (weighted) feols(forms[[form]], data, weights = ~w, fixef.tol = 1e-11)
       else feols(forms[[form]], data, fixef.tol = 1e-11)
  s <- if (is.null(ssc_args)) summary(m, vcov = hac(kind, L))
       else summary(m, vcov = hac(kind, L), ssc = do.call(ssc, ssc_args))
  out <- list(form = form, kind = kind, lag = L, weighted = weighted,
              sample = if (nrow(data) == nrow(d)) "all" else
                if (any(data$t == 5)) "keep" else "no5", term = names(coef(s)),
              coef = unname(coef(s)), se = unname(se(s)), p = unname(pvalue(s)),
              df = unname(degrees_freedom(s, "t")))
  if (form == "iv") {
    f <- fitstat(m, "ivwald1", vcov = hac(kind, L))[[1]]
    out$first_f <- f$stat; out$first_p <- f$p
  }
  if (!is.null(ssc_args)) out$ssc <- ssc_args
  cases[[length(cases) + 1]] <<- out
}
for (kind in c("DK", "NW")) {
  for (balanced in c(TRUE, FALSE)) {
    D <- if (balanced) d else d[d$keep == 1, ]
    for (form in names(forms)) for (L in c(0, 3)) one(form, D, kind, L)
    one("unit", D, kind, 2, weighted = TRUE)
  }
  for (a in list(list(K.adj = FALSE), list(G.adj = FALSE), list(K.fixef = "none")))
    one("unit", d, kind, 3, ssc_args = a)
}
# a period nobody is observed in: the lag runs over the periods there are
one("unit", d[d$t != 5, ], "DK", 2)
one("unit", d[d$t != 5, ], "NW", 2)
writeLines(toJSON(list(versions = list(R = R.version.string,
  fixest = as.character(packageVersion("fixest"))), cases = cases),
  digits = NA, auto_unbox = TRUE), "panel_hac_R.json")
