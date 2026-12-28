# rdrobust with p = 4 and a selected bandwidth. Rscript _generate_rd_quartic_R.R
suppressMessages(library(rdrobust))
frames <- list(messy = list(read.csv("rkd_default_order.csv", na.strings = c("NA", "")), 0.25),
               clean = list(read.csv("rd_iv_kink.csv"), 0))
out <- NULL
for (nm in names(frames)) for (deriv in 0:1) for (design in c("sharp", "fuzzy"))
  for (vce in c("hc1", "cluster")) for (kernel in c("tri", "epa", "uni")) {
    d <- frames[[nm]][[1]]
    r <- suppressWarnings(rdrobust(d$y, d$x, c = frames[[nm]][[2]], deriv = deriv, p = 4,
      fuzzy = if (design == "fuzzy") d$t else NULL, kernel = kernel, vce = "hc1",
      cluster = if (vce == "cluster") d$g else NULL))
    out <- rbind(out, data.frame(data = nm, deriv, design, vce, kernel, h = r$bws[1, 1],
      b = r$bws[2, 1], est = r$coef[1], est_bc = r$coef[2], se = r$se[1], se_rb = r$se[3],
      rdrobust = as.character(packageVersion("rdrobust"))))
  }
options(digits = 17)
write.csv(out, "rd_quartic_R.csv", row.names = FALSE)
