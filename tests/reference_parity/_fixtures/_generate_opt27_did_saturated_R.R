# Cohort x period saturated regression with unit effects on an unbalanced
# panel: etwfe::etwfe(ivar=, cgroup = "never") with emfx(), and the cell
# coefficients of the same regression with a covariate from fixest::feols
# (etwfe would interact the covariate with every cell).
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_did_saturated_R.R
suppressPackageStartupMessages({library(etwfe); library(fixest); library(jsonlite)})
setFixest_nthreads(1)
setFixest_estimation(fixef.tol = 3e-12, fixef.iter = 100000)
fx <- "tests/reference_parity/_fixtures/"
dat <- read.csv(paste0(fx, "opt27_did_panel.csv"))
out <- list(versions = list(etwfe = as.character(packageVersion("etwfe")),
                            fixest = as.character(packageVersion("fixest"))))
atts <- function(x, cl) {
  m <- etwfe(y ~ 1, tvar = year, gvar = g, ivar = id, data = x,
             vcov = as.formula(paste0("~", cl)), cgroup = "never")
  s <- as.data.frame(emfx(m, type = "simple"))
  g <- as.data.frame(emfx(m, type = "group"))
  list(n = nobs(m), att = s$estimate, se = s$std.error,
       g = g$g, att_g = g$estimate, se_g = g$std.error)
}
y <- dat[!is.na(dat$y), ]
out$id <- atts(y, "id")
out$state <- atts(y, "state")
# Periods two years apart. etwfe takes g - 1 as the reference period; in the
# years 2001, 2003, ... it does not exist and the estimates change sign, so
# the reference is the same panel with its periods numbered 1, 2, ...
gaps <- subset(y, year %in% c(2001, 2003, 2005, 2007, 2009) &
                    g %in% c(0, 2005, 2007))
out$gaps_as_dated <- atts(gaps, "state")
gaps$year <- (gaps$year - 1999) / 2
gaps$g <- ifelse(gaps$g > 0, (gaps$g - 1999) / 2, 0)
out$gaps <- atts(gaps, "state")
x <- y[!is.na(y$x1), ]
x$cell <- ifelse(x$g == 0 | x$rel == -1, "ref", paste(x$g, x$year, sep = "_"))
m <- feols(y ~ i(cell, ref = "ref") + x1 | id + year, x, vcov = ~state)
ct <- coeftable(m)
cells <- grep("^cell::", rownames(ct))
out$x1 <- list(n = nobs(m), cell = sub("cell::", "", rownames(ct)[cells]),
               b = ct[cells, 1], se = ct[cells, 2])
write(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
      paste0(fx, "opt27_did_saturated_R.json"))
