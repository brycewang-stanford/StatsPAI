# Best-subset ARMA tables of TSA::armasubsets (package leaps underneath) on a
# simulated seasonal series and on R's lynx. Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_arma_subsets.R
suppressMessages({library(TSA); library(leaps); library(jsonlite)})
options(digits = 17)
set.seed(92397)
sim <- as.numeric(arima.sim(model = list(ar = c(rep(0, 11), .8),
                                         ma = c(rep(0, 11), .7)), n = 120))
series <- list(sim = round(sim, 6), lynx = round(log10(as.numeric(lynx)), 8))
one <- function(y, nar, nma, ...) {
  r <- armasubsets(y = y, nar = nar, nma = nma, y.name = "y", ...)
  s <- leaps:::summary.regsubsets(r)
  list(nar = nar, nma = nma, n = r$nn,
       terms = apply(s$which, 1, function(w)
         gsub("`", "", colnames(s$which)[w & colnames(s$which) != "(Intercept)"])),
       size = as.integer(rownames(s$which)),
       rss = s$rss, r2 = s$rsq, adj_r2 = s$adjr2, cp = s$cp, bic = s$bic,
       coef = lapply(seq_along(s$rss), function(i) unname(coef(r, i))))
}
out <- list(
  versions = list(R = R.version.string, TSA = as.character(packageVersion("TSA")),
                  leaps = as.character(packageVersion("leaps"))),
  data = series,
  fits = list(sim = one(series$sim, 14, 14),
              sim_best3 = one(series$sim, 5, 3, nbest = 3),
              lynx = one(series$lynx, 10, 6, nvmax = 12)))
write_json(out, "tests/reference_parity/_fixtures/arma_subsets_tsa.json",
           digits = NA, auto_unbox = TRUE)
