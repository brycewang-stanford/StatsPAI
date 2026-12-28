# The kink design with the order left to rdrobust (p = deriv + 1 = 2), and with p = 1.
#   Rscript tests/reference_parity/_fixtures/_generate_rkd_default_order.R
# Writes rkd_default_order.csv and rkd_default_order_R.json. R rdrobust is called as a
# black box. The data have a score with ties, missing values in every column,
# text cluster ids and rows in random order.
suppressMessages({library(jsonlite); library(rdrobust)})
fx <- "tests/reference_parity/_fixtures"
set.seed(2912)
n <- 1500
x <- round(rnorm(n, 0.4, 0.8), 2)
id <- sample(1:40, n, replace = TRUE)
z <- x - 0.25
t <- 0.3 + 0.8 * z + 1.7 * pmax(z, 0) - 0.4 * z^2 + rnorm(n, 0, 0.4)
y <- 2 + 0.6 * t + 0.5 * z^2 - 0.3 * z^3 + rnorm(n, 0, 0.5) + 0.25 * rnorm(40)[id]
d <- data.frame(y, x, t, g = paste0("firm_", id))
d$y[sample(n, 40)] <- NA; d$x[sample(n, 25)] <- NA
d$t[sample(n, 30)] <- NA; d$g[sample(n, 20)] <- NA
write.csv(d, file.path(fx, "rkd_default_order.csv"), row.names = FALSE, na = "")

num <- function(v) unname(as.numeric(v))
one <- function(d, c, fuzzy, cluster, ...) {
  a <- list(y = d$y, x = d$x, c = c, deriv = 1, vce = "hc1", ...)
  if (fuzzy) a$fuzzy <- d$t
  if (cluster) a$cluster <- d$g
  r <- suppressWarnings(suppressMessages(do.call(rdrobust, a)))
  list(coef = num(r$coef)[c(1, 3)], se = num(r$se)[c(1, 3)], pv = num(r$pv)[c(1, 3)],
       ci = lapply(c(1, 3), function(i) num(r$ci[i, ])),
       h = num(r$bws[1, 1]), b = num(r$bws[2, 1]), p = num(r$p), q = num(r$q))
}
specs <- list(auto = list(), p1 = list(p = 1), h = list(h = 0.6), epa = list(kernel = "epa"),
              uni = list(kernel = "uni"), p3 = list(p = 3))
cells <- function(d, c) {
  out <- list()
  for (f in c(FALSE, TRUE)) for (k in c(FALSE, TRUE)) for (s in names(specs)) {
    key <- paste(if (f) "fuzzy" else "sharp", if (k) "cluster" else "hc1", s, sep = "_")
    out[[key]] <- do.call(one, c(list(d, c, f, k), specs[[s]]))
  }
  out
}
messy <- read.csv(file.path(fx, "rkd_default_order.csv"), na.strings = "")
clean <- read.csv(file.path(fx, "rd_iv_kink.csv"))
write_json(list(messy = cells(messy, 0.25), clean = cells(clean, 0),
                meta = list(R = R.version.string,
                            rdrobust = as.character(packageVersion("rdrobust")))),
           file.path(fx, "rkd_default_order_R.json"), digits = I(17), auto_unbox = TRUE)
