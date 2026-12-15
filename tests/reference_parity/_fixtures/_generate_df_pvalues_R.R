# Dickey-Fuller p-values: urca::punitroot (MacKinnon 1996, N = Inf) on a grid
# and plm::purtest(test = "madwu") under both approximations, on a simulated
# panel written here. Run from this folder:
#   Rscript _generate_df_pvalues_R.R
suppressMessages({library(plm); library(urca); library(jsonlite)})
set.seed(4)
N <- 12; T <- 40
y <- sapply(1:N, function(i)
  if (i > 4) cumsum(rnorm(T)) else as.numeric(filter(rnorm(T), .6, method = "recursive")))
d <- data.frame(id = rep(1:N, each = T), t = rep(1:T, N), y = round(c(y), 6))
write.csv(d, "df_pvalues_panel.csv", row.names = FALSE)
grid <- round(seq(-6, 2, by = 0.25), 2)
out <- list(versions = list(plm = as.character(packageVersion("plm")),
                            urca = as.character(packageVersion("urca"))),
            grid = grid, punitroot = list(), purtest = list())
name <- c(n = "none", c = "intercept", ct = "trend")
for (tr in names(name)) {
  out$punitroot[[tr]] <- punitroot(grid, N = Inf, trend = if (tr == "n") "nc" else tr,
                                   statistic = "t")
  for (a in c("MacKinnon1994", "MacKinnon1996")) {
    p <- pdata.frame(d, index = c("id", "t"))
    r <- purtest(p$y, test = "madwu", lags = 1, exo = name[[tr]], p.approx = a)
    out$purtest[[paste(tr, a)]] <- list(
      P = unname(r$statistic$statistic),
      unit_p = unname(sapply(r$idres, function(q) q$p.trho)),
      unit_t = unname(sapply(r$idres, function(q) q$trho)))
  }
}
write_json(out, "df_pvalues_R.json", digits = 15, auto_unbox = TRUE, pretty = FALSE)
