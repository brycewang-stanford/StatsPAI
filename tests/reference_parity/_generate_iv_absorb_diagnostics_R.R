# First-stage F and Wu-Hausman F of an IV fit with absorbed fixed effects,
# R fixest. Input: the china_shock data written by the block below in Python:
#   a = sp.datasets.china_shock()
#   a["div"] = a.filter(like="reg_").to_numpy() @ range(1, 9)
#   a["z2"] = a["l_shind_manuf_cbp"] ** 2 + a["d_tradeotch_pw_lag"] ** 2
#   a.to_csv("cs.csv", index=False)
# Usage: Rscript _generate_iv_absorb_diagnostics_R.R cs.csv out.csv
suppressMessages(library(fixest))
args <- commandArgs(TRUE)
a <- read.csv(args[1])
out <- list()
for (weighted in c(FALSE, TRUE)) for (n_z in 1:2)
  for (fe in c("div+yr", "czone+yr")) for (v in c("iid", "hc1", "cluster")) {
    z <- c("d_tradeotch_pw_lag", "z2")[seq_len(n_z)]
    f <- as.formula(paste("d_sh_empl_mfg ~ l_shind_manuf_cbp |", fe,
                          "| d_tradeusch_pw ~", paste(z, collapse = "+")))
    V <- switch(v, iid = "iid", hc1 = "hetero", cluster = ~statefip)
    m <- feols(f, a, weights = if (weighted) ~timepwt48 else NULL,
               vcov = V, notes = FALSE)
    s <- fitstat(m, ~ ivf1 + ivwald1 + wh)
    out[[length(out) + 1]] <- data.frame(
      weighted, n_z, fe, vcov = v,
      ivf1 = s[[1]]$stat, ivwald1 = s[[2]]$stat, wh = s[[3]]$stat)
  }
d <- do.call(rbind, out)
d$fixest <- as.character(packageVersion("fixest"))
for (k in c("ivf1", "ivwald1", "wh")) d[[k]] <- sprintf("%.16g", d[[k]])
write.csv(d, args[2], row.names = FALSE, quote = FALSE)
