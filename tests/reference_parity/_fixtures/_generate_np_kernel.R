# Synthetic mixed data and R np results for sp.npregress, sp.npdensity and
# sp.npcdensity. Rscript _generate_np_kernel.R  (from this folder)
suppressMessages({library(np); library(jsonlite)})
options(np.messages = FALSE, digits = 17)
set.seed(42)
n <- 150
d <- data.frame(a = rnorm(n), b = runif(n, 0, 4),
                u = sample(c("p", "q", "r"), n, TRUE),
                o = sample(1:4, n, TRUE))
d$g <- c(1, 2, 5, 7)[d$o]        # the same categories at unequal distances
d$y <- sin(d$a) + 0.3 * d$b + 0.4 * (d$u == "q") + 0.15 * d$o + rnorm(n, 0, 0.3)
d[c("a", "b", "y")] <- round(d[c("a", "b", "y")], 6)
write.csv(d, "np_kernel_data.csv", row.names = FALSE, quote = FALSE)
d$u <- factor(d$u); d$o <- ordered(d$o); d$g <- ordered(d$g)
X <- d[, c("a", "b", "u", "o")]
h <- c(0.6, 0.9, 0.25, 0.35)
k <- 1:12                        # observations kept
out <- list()

# ---- regression at given bandwidths ----------------------------------
reg <- function(x, bw, ...) {
  b <- npregbw(xdat = x, ydat = d$y, bws = bw, bandwidth.compute = FALSE, ...)
  f <- npreg(b, gradients = TRUE)
  list(fit = fitted(f)[k], grad = unname(as.matrix(gradients(f))[k, , drop = FALSE]),
       r2 = f$R2)
}
out$reg <- list(
  lc = reg(X, h, regtype = "lc"),
  ll = reg(X, h, regtype = "ll"),
  ll_epan = reg(X, c(1.2, 1.5, .25, .35), regtype = "ll", ckertype = "epanechnikov"),
  lc_gauss4 = reg(X, h, regtype = "lc", ckerorder = 4),
  lc_epan4 = reg(X, c(1.2, 1.5, .25, .35), regtype = "lc",
                 ckertype = "epanechnikov", ckerorder = 4),
  lc_uniform = reg(X, c(1.1, 1.6, .25, .35), regtype = "lc", ckertype = "uniform"),
  ll_aa_wvr = reg(X, h, regtype = "ll", ukertype = "aitchisonaitken",
                  okertype = "wangvanryzin"),
  ll_rly = reg(X, h, regtype = "ll", okertype = "racineliyan"),
  ll_gap = reg(d[, c("a", "b", "u", "g")], h, regtype = "ll"),
  discrete = reg(X[, c("u", "o")], c(.25, .35), regtype = "lc")
)
# local quadratic, cross product included
b <- npregbw(xdat = X, ydat = d$y, bws = h, bandwidth.compute = FALSE,
             regtype = "lp", degree = c(2, 2), basis = "glp")
out$reg$lp2 <- list(fit = fitted(npreg(b))[k])

# ---- regression bandwidths -------------------------------------------
sel <- list()
for (r in c("lc", "ll")) for (m in c("cv.ls", "cv.aic")) {
  set.seed(7)
  b <- npregbw(xdat = X, ydat = d$y, regtype = r, bwmethod = m, nmulti = 3)
  sel[[paste(r, m)]] <- list(bw = b$bw, fval = b$fval)
}
out$reg_select <- sel

# ---- joint density ----------------------------------------------------
den <- function(x, bw, ...) {
  b <- npudensbw(dat = x, bws = bw, bandwidth.compute = FALSE, ...)
  fitted(npudens(b))[k]
}
out$den <- list(
  np_default = den(X, h), rly = den(X, h, okertype = "racineliyan"),
  lr_wvr = den(X, h, ukertype = "liracine", okertype = "wangvanryzin"),
  epan = den(X, h, ckertype = "epanechnikov"),
  gauss4 = den(X, h, ckerorder = 4), gauss6 = den(X, h, ckerorder = 6),
  epan8 = den(X, c(3 * h[1:2], h[3:4]), ckertype = "epanechnikov", ckerorder = 8),
  uniform = den(X, h, ckertype = "uniform"))
sel <- list()
for (m in c("cv.ml", "cv.ls")) for (ok in c("liracine", "racineliyan")) {
  set.seed(7)
  b <- npudensbw(dat = X, bwmethod = m, okertype = ok, nmulti = 3)
  sel[[paste(m, ok)]] <- list(bw = b$bw, fval = b$fval)
}
out$den_select <- sel
cdfbw <- npudistbw(dat = X[, c("a", "b", "o")], bws = h[c(1, 2, 4)],
                   bandwidth.compute = FALSE, okertype = "racineliyan")
out$cdf <- fitted(npudist(cdfbw))[k]

# ---- conditional density ----------------------------------------------
cx <- d[, c("a", "u", "o")]
cy <- d[, "y", drop = FALSE]
cd <- function(y, bw, ...) {
  b <- npcdensbw(ydat = y, xdat = cx, bws = bw, bandwidth.compute = FALSE, ...)
  fitted(npcdens(b))[k]
}
hc <- c(0.4, 0.5, 0.25, 0.35)
out$cden <- list(
  np_default = cd(cy, hc),
  rly = cd(cy, hc, oxkertype = "racineliyan"),
  epan = cd(cy, c(2 * hc[1:2], hc[3:4]), cxkertype = "epanechnikov",
            cykertype = "epanechnikov"))
b <- npcdensbw(ydat = d[, "u", drop = FALSE], xdat = d[, c("a", "y")],
               bws = c(.2, .5, .6), bandwidth.compute = FALSE)
out$cden$categorical_y <- fitted(npcdens(b))[k]
sel <- list()
for (m in c("cv.ml", "cv.ls")) {
  set.seed(7)
  b <- npcdensbw(ydat = cy, xdat = cx, bwmethod = m, nmulti = 3)
  sel[[m]] <- list(bw = c(b$ybw, b$xbw), fval = b$fval)
}
set.seed(7)
b <- npcdistbw(ydat = cy, xdat = d[, c("a", "u")], nmulti = 3,
               do.full.integral = TRUE)
sel$cdf <- list(bw = c(b$ybw, b$xbw), fval = b$fval,
                fit = fitted(npcdist(b))[k],
                q30 = fitted(npqreg(b, tau = 0.3))[k])
out$cden_select <- sel

out$versions <- list(R = as.character(getRversion()),
                     np = as.character(packageVersion("np")))
write(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE), "np_kernel_np.json")
