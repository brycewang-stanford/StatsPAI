# Collinear regressors in plm::pmg, plm::pcce, plm::pvcm and plm::pldv, on
# the panel of _generate_collinear_data.py. Run from this folder:
#   Rscript _generate_collinear_R.R        (plm 2.6.7)
# Writes collinear_R.csv, one row per coefficient; NA is what plm reports.
suppressMessages(library(plm))
d <- read.csv("collinear_panel.csv")
d$yc <- pmax(d$y, 0)
rows <- list()
rec <- function(sample, call, m) {
  b <- coef(m); V <- as.matrix(vcov(m))
  rows[[length(rows) + 1]] <<- data.frame(
    sample = sample, call = call, term = names(b),
    b = sprintf("%.16e", unname(b)), se = sprintf("%.16e", sqrt(diag(V))))
}
for (s in c("all", "unb")) {
  u <- if (s == "all") d else d[d$unb == 1, ]
  p <- pdata.frame(u, index = c("id", "t"))
  for (v in c("x1+p+x2", "p+x1+x2", "x1+q+x2", "x1+z+x2")) {
    f <- as.formula(paste("y ~", v))
    for (m in c("mg", "cmg")) {
      rec(s, paste("pmg", m, v), pmg(f, data = p, model = m))
      rec(s, paste("pmg", m, "trend", v), pmg(f, data = p, model = m, trend = TRUE))
    }
  }
  # z less its period mean varies within units on the unbalanced panel only
  for (v in c("x1+p+x2", "x1+q+x2", if (s == "unb") "x1+z+x2"))
    rec(s, paste("pmg dmg", v), pmg(as.formula(paste("y ~", v)), data = p, model = "dmg"))
  for (v in c("x1+p+x2", "p+x1+x2", "x1+q+x2")) {
    f <- as.formula(paste("y ~", v))
    rec(s, paste("pcce p", v), pcce(f, data = p, model = "p"))
    rec(s, paste("pvcm", v), suppressWarnings(pvcm(f, data = p, model = "random")))
  }
  for (v in c("x1+x2", "x1+z+x2", "z+x1+x2"))
    rec(s, paste("pldv", v), pldv(as.formula(paste("yc ~", v)), data = p,
                                  model = "fd", method = "bfgs",
                                  reltol = 0, tol = 0, gradtol = 1e-12))
}
# with its default tolerances pldv stops where x1 is off in the fifth digit
write.csv(do.call(rbind, rows), "collinear_R.csv", row.names = FALSE, quote = FALSE)
