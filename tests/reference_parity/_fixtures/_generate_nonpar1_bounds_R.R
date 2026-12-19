# R references for sp.balke_pearl and sp.diversity_index: bpbounds::bpbounds
# on nonpar1_bp_cells.csv and vegan on nonpar1_species.csv.
#   cd tests/reference_parity/_fixtures
#   R_LIBS=~/.statspai-rlib-pc-nonpar1 Rscript _generate_nonpar1_bounds_R.R
# Writes nonpar1_bounds_R.json. Both packages (GPL) are run as black boxes.
suppressMessages({library(bpbounds); library(vegan); library(jsonlite)})
options(digits = 17, warn = 1)
out <- list()

# ---- Balke-Pearl bounds: table of counts x (treatment) by y by z ---------
cells <- read.csv("nonpar1_bp_cells.csv", stringsAsFactors = FALSE)
bp_case <- function(s) {
  tab <- xtabs(n ~ d + y + z, data = s)
  names(dimnames(tab)) <- c("x", "y", "z")
  r <- bpbounds(tab)
  list(
    n = sum(s$n), inequality = r$inequality, lower = r$bplb, upper = r$bpub,
    p11low = r$p11low, p11upp = r$p11upp, p10low = r$p10low, p10upp = r$p10upp,
    monoinequality = r$monoinequality,
    mono_lower = if (is.null(r$monobplb)) NA else r$monobplb,
    mono_upper = if (is.null(r$monobpub)) NA else r$monobpub)
}
bp <- list()
for (k in unique(cells$case)) bp[[k]] <- bp_case(cells[cells$case == k, ])
# bpbounds takes monotonicity as X(1) >= X(0) and returns no monotone
# bounds when the data contradict it. The same cells with the instrument
# relabelled (z -> 1 - z) give the bounds for the other direction.
flip <- cells[cells$case == "negative_first_stage", ]
flip$z <- 1L - flip$z
bp[["negative_first_stage_zflip"]] <- bp_case(flip)
out$bpbounds <- bp

# ---- diversity: sites by species ----------------------------------------
sp_long <- read.csv("nonpar1_species.csv", stringsAsFactors = FALSE)
m <- xtabs(count ~ site + species, data = sp_long)
m <- matrix(as.numeric(m), nrow = nrow(m), dimnames = dimnames(m))
H <- diversity(m, index = "shannon")
S <- specnumber(m)
hill <- renyi(m, scales = c(0, 0.5, 1, 2, 3), hill = TRUE)
out$diversity <- list(
  site = rownames(m),
  n_records = unname(rowSums(m)),
  shannon = unname(H),
  shannon_base2 = unname(diversity(m, index = "shannon", base = 2)),
  richness = unname(S),
  pielou = unname(H / log(S)),             # J' = H / log(S), vegan's vignette
  gini_simpson = unname(diversity(m, index = "simpson")),     # 1 - sum p^2
  inv_simpson = unname(diversity(m, index = "invsimpson")),
  hill_0 = unname(hill[, "0"]), hill_0.5 = unname(hill[, "0.5"]),
  hill_1 = unname(hill[, "1"]), hill_2 = unname(hill[, "2"]),
  hill_3 = unname(hill[, "3"]),
  pooled = list(                           # all sites as one community
    shannon = diversity(colSums(m)), gini_simpson = diversity(colSums(m), "simpson"),
    inv_simpson = diversity(colSums(m), "invsimpson"),
    richness = specnumber(colSums(m))))

out$versions <- list(R = R.version.string,
                     bpbounds = as.character(packageVersion("bpbounds")),
                     vegan = as.character(packageVersion("vegan")))
write(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE, na = "null"),
      "nonpar1_bounds_R.json")
