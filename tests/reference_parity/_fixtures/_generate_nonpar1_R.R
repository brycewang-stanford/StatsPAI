# R references for sp.lowess, sp.histogram and sp.lprobust (grid):
# stats::lowess, graphics::hist and nprobust::lprobust on nonpar1_smooth.csv.
#   cd tests/reference_parity/_fixtures && Rscript _generate_nonpar1_R.R
# Writes nonpar1_R.json. nprobust (GPL-3) is run as a black box.
suppressMessages({library(nprobust); library(jsonlite)})
options(digits = 17, warn = 1)
d <- read.csv("nonpar1_smooth.csv")
out <- list()

# ---- lowess: $y is in the order of sort(x); ties keep the data order ------
lw <- function(x, y, ...) {
  o <- order(x)                       # stable: ties in the order of the rows
  f <- lowess(x, y, ...)
  stopifnot(isTRUE(all.equal(f$x, x[o])))
  list(order = o - 1L, fitted = f$y)
}
out$lowess <- list(
  default      = lw(d$x2, d$y),
  f03_iter0    = lw(d$x2, d$y, f = 0.3, iter = 0),
  f05_iter5_d1 = lw(d$x2, d$y, f = 0.5, iter = 5, delta = 1),
  f02_delta0   = lw(d$x2, d$y, f = 0.2, delta = 0),
  ties_default = lw(d$x, d$y),
  ties_f04     = lw(d$x, d$y, f = 0.4, iter = 2, delta = 0),
  binary_iter0 = lw(d$x2, d$b, f = 0.5, iter = 0),
  binary       = lw(d$x2, d$b, f = 0.5))

# ---- hist ---------------------------------------------------------------
hs <- function(x, ...) {
  h <- hist(x, plot = FALSE, ...)
  list(breaks = h$breaks, counts = h$counts, density = h$density, mids = h$mids)
}
small <- c(0, 1, 2, 2, 3, 5, 6, 6, 8, 9.5)
out$hist <- list(
  g_sturges   = hs(d$g),
  y_sturges   = hs(d$y),
  x_sturges   = hs(d$x),            # values on the breaks
  x2_sturges  = hs(d$x2),
  b_sturges   = hs(d$b),            # two values
  g100_sturges = hs(d$g[1:100]),
  g17_sturges = hs(d$g[1:17]),
  ymilli_sturges = hs(d$y / 1000),  # small scale: unit 1e-3
  gbig_sturges = hs(d$g * 1e6),
  small_sturges = hs(small),
  x_edges_right = hs(d$x, breaks = c(0, 1, 2.5, 5, 7.5, 10)),
  x_edges_left  = hs(d$x, breaks = c(0, 1, 2.5, 5, 7.5, 10), right = FALSE),
  g_edges_left  = hs(d$g, breaks = seq(0, 35, by = 3.5), right = FALSE),
  g_edges_right = hs(d$g, breaks = seq(0, 35, by = 3.5)))

# ---- lprobust on a grid ---------------------------------------------------
ev <- d$c[1:5]
lp <- function(...) {
  r <- lprobust(d$y, d$x2, ..., covgrid = TRUE)
  e <- r$Estimate
  res <- lapply(colnames(e), function(k) unname(e[, k]))
  names(res) <- gsub(".", "_", colnames(e), fixed = TRUE)
  res$cov_us <- r$cov.us
  res$cov_rb <- r$cov.rb
  res$bwselect <- r$opt$bwselect
  res
}
out$lprobust <- list(
  imse_dpi      = lp(eval = ev),
  mse_dpi       = lp(eval = ev, bwselect = "mse-dpi"),
  mse_rot       = lp(eval = ev, bwselect = "mse-rot"),
  imse_rot      = lp(eval = ev, bwselect = "imse-rot"),
  ce_rot        = lp(eval = ev, bwselect = "ce-rot"),
  h_fixed       = lp(eval = ev, h = 1.2),
  h_b           = lp(eval = ev, h = 1.2, b = 1.9),
  h_rho         = lp(eval = ev, h = 1.2, rho = 0.6),
  h_vector      = lp(eval = ev, h = c(0.8, 1.0, 1.2, 1.4, 1.6)),
  p2_deriv1     = lp(eval = ev, h = 1.5, p = 2, deriv = 1),
  p3_deriv2_dpi = lp(eval = ev, p = 3, deriv = 2, bwselect = "mse-dpi"),
  tri           = lp(eval = ev, kernel = "tri"),
  uni           = lp(eval = ev, kernel = "uni", h = 1.1),
  gau           = lp(eval = ev, kernel = "gau", h = 0.5),
  nn5           = lp(eval = ev, h = 1.2, nnmatch = 5),
  level90       = lp(eval = ev, h = 1.2, level = 90),
  one_point     = lp(eval = 4.2),
  neval7        = lp(neval = 7),
  bwcheck150    = lp(eval = ev, bwselect = "mse-dpi", bwcheck = 150))

out$versions <- list(R = R.version.string,
                     nprobust = as.character(packageVersion("nprobust")))
write(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE), "nonpar1_R.json")
