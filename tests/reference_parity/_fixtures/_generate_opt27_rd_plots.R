# sp.rdplot: the band around the polynomial. rdplot() of R rdrobust draws no
# such band, so the reference is composed of standard commands: lm() on one
# side of the cutoff, with predict(se.fit = TRUE); under a kernel other than
# the uniform one, and with clusters, the coefficient covariance is
# sandwich::vcovHC(type = "HC1") / vcovCL(type = "HC1").
# sp.rdplotdensity: rddensity::rdplotdensity() at other cutoffs and orders.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_rd_plots.R
suppressMessages({
  library(rddensity)
  library(sandwich)
  library(jsonlite)
})
fx <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fx, "rdplot_cont.csv"))
d$g <- (seq_len(nrow(d)) * 7) %% 40
at <- c(1, 100, 250, 400, 500)  # points of the 500-point grid of each side

k_of <- function(u, kernel) {
  a <- abs(u)
  (a <= 1) * switch(kernel, uniform = 1, triangular = 1 - a, epanechnikov = 1 - a^2)
}
band <- function(c, p, h, kernel, weights = NULL, cluster = FALSE) {
  lapply(list(left = d$x < c, right = d$x >= c), function(side) {
    s <- d[side, ]
    ends <- range(s$x)  # of all rows, the one of zero weight at the edge too
    hh <- if (is.null(h)) max(abs(s$x - c)) else h
    k <- k_of((s$x - c) / hh, kernel)
    s$w <- k * (if (is.null(weights)) 1 else s[[weights]])
    s <- s[s$w > 0, ]
    s$z <- s$x - c
    fit <- lm(y ~ poly(z, p, raw = TRUE), data = s, weights = w)
    end <- if (is.null(h)) (if (s$x[1] < c) ends[1] else ends[2]) else
      (if (s$x[1] < c) c - h else c + h)
    grid <- if (s$x[1] < c) seq(end, c, length.out = 500) else seq(c, end, length.out = 500)
    z <- grid[at] - c
    pr <- predict(fit, data.frame(z = z), se.fit = TRUE)
    V <- if (cluster) vcovCL(fit, cluster = s$g, type = "HC1") else
      if (kernel != "uniform") vcovHC(fit, type = "HC1") else vcov(fit)
    X <- outer(z, 0:p, `^`)
    list(grid = grid[at], fit = unname(pr$fit), se = sqrt(rowSums((X %*% V) * X)),
         se_lm = unname(pr$se.fit), n = nrow(s))
  })
}
cells <- list(
  default = band(0, 4, NULL, "uniform"),
  h = band(0, 2, 0.4, "uniform"),
  weights = band(0, 2, NULL, "uniform", weights = "w"),
  triangular = band(0, 4, NULL, "triangular"),
  epanechnikov_h = band(0, 1, 0.4, "epanechnikov"),
  triangular_weights = band(0.2, 2, 0.5, "triangular", weights = "w"),
  cluster = band(0, 2, 0.6, "uniform", cluster = TRUE),
  cluster_triangular = band(0, 1, 0.5, "triangular", cluster = TRUE)
)

mass <- read.csv(file.path(fx, "rdplot_mass.csv"))$x
dens <- function(x, ...) {
  a <- list(...)
  r <- suppressWarnings(do.call(rddensity, c(list(x), a)))
  o <- suppressWarnings(rdplotdensity(r, x, plotN = 12, noPlot = TRUE))
  keep <- c("grid", "bw", "nh", "f_p", "f_q", "se_p", "se_q")
  col <- function(m) lapply(as.data.frame(m)[, keep], as.numeric)
  list(h = unname(unlist(r$h[c("left", "right")])), left = col(o$Estl$Estimate),
       right = col(o$Estr$Estimate))
}
density <- list(
  p1 = dens(d$x, p = 1),
  p3_c = dens(d$x, p = 3, c = 0.2),
  p4 = dens(d$x, p = 4),
  mass_c = dens(mass, c = 0.1),
  h_pair = dens(d$x, h = c(0.3, 0.5)),
  h_one_p1 = dens(d$x, h = 0.4, p = 1, c = -0.1)
)
out <- list(band = cells, density = density,
            meta = list(R = R.version.string,
                        rddensity = as.character(packageVersion("rddensity")),
                        lpdensity = as.character(packageVersion("lpdensity")),
                        sandwich = as.character(packageVersion("sandwich"))))
write_json(out, file.path(fx, "opt27_rd_plots_R.json"), digits = I(17), auto_unbox = TRUE)
