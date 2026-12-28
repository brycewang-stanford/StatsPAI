# R did::aggte(type = "dynamic", balance_e = b) on panels whose periods are not
# one unit apart. Run from this directory: Rscript _generate_aggte_balance_e_R.R
# Writes aggte_balance_e_panel.csv and aggte_balance_e_R.csv.
suppressMessages(library(did))
years <- list(uneven = c(1990, 1992, 1995, 1996, 2000, 2003),
              biennial = seq(2000, 2010, 2),
              late = c(2000, 2001, 2002, 2007, 2008, 2015))
never <- c(uneven = TRUE, biennial = FALSE, late = TRUE)
panel <- list()
for (nm in names(years)) {
  set.seed(match(nm, names(years)) * 10)
  Y <- years[[nm]]; n <- 120
  g <- sample(c(if (never[[nm]]) 0, Y[2:6]), n, TRUE); a <- rnorm(n)
  d <- expand.grid(id = 1:n, k = 1:6)
  d$year <- Y[d$k]; d$g <- g[d$id]
  d$y <- round(a[d$id] + 0.3 * d$k + rnorm(nrow(d)) * 0.5 +
    ifelse(d$g > 0 & d$year >= d$g, 0.5 + 0.07 * (d$year - d$g) + 0.3 * match(d$g, Y), 0), 6)
  panel[[nm]] <- cbind(design = nm, d[, c("id", "year", "g", "y")])
}
write.csv(do.call(rbind, panel), "aggte_balance_e_panel.csv", row.names = FALSE)
all <- read.csv("aggte_balance_e_panel.csv"); out <- list()
for (nm in names(years)) for (ant in 0:1) {
  m <- suppressWarnings(att_gt("y", "year", "id", "g", data = all[all$design == nm, ],
    control_group = "notyettreated", anticipation = ant, base_period = "varying",
    bstrap = FALSE, cband = FALSE, est_method = "reg"))
  for (b in c(0:6, 8)) {
    r <- tryCatch(suppressWarnings(aggte(m, "dynamic", balance_e = b, bstrap = FALSE, cband = FALSE)),
                  error = function(e) NULL)
    if (is.null(r)) next
    out[[length(out) + 1]] <- data.frame(design = nm, anticipation = ant, balance_e = b, e = r$egt,
      att = r$att.egt, se = r$se.egt, overall_att = r$overall.att, overall_se = r$overall.se,
      did = as.character(packageVersion("did")))
  }
}
options(digits = 17)
write.csv(do.call(rbind, out), "aggte_balance_e_R.csv", row.names = FALSE)
