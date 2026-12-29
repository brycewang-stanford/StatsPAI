# The three points of ce_dpi_R.csv at which the coverage error reaches zero.
#   cd tests/reference_parity/_fixtures && Rscript _generate_ce_dpi_kink_R.R
# There the line search of R ends on one side of the zero or on the other,
# and the last digit of y decides which. Writes ce_dpi_kink_R.csv: the
# bandwidths R gives for y times (1 + 3e-16 z), 40 draws of z.
# nprobust (GPL-3) is run as a black box; its code was not read.
suppressPackageStartupMessages(library(nprobust))
d <- read.csv("ce_dpi_data.csv", na.strings = "")
set.seed(1)
out <- NULL
one <- function(case, x, eval, ...) for (i in 1:40) {
  y <- d$y * (1 + 3e-16 * rnorm(nrow(d)))
  r <- lpbwselect(y = y, x = x, eval = eval, p = 3, bwselect = "ce-dpi", ...)$bws
  out <<- rbind(out, data.frame(case = case, eval = eval, h = r[, "h"]))
}
one("epa 3 0 FALSE cr3", d$x, 0, vce = "cr3", cluster = d$g)
one("uni 3 0 TRUE nn", d$x, 0.05, kernel = "uni", interior = TRUE)
one("small uni 3 0 TRUE nn", d$x / 200, 0.05 / 200, kernel = "uni", interior = TRUE)
out <- out[!duplicated(paste(out$case, signif(out$h, 7))), ]
out <- out[order(out$case, out$h), ]
out$eval <- sprintf("%.10g", out$eval)
out$h <- sprintf("%.17g", out$h)
write.csv(out, "ce_dpi_kink_R.csv", row.names = FALSE, quote = FALSE)
