# R LeaveOutKSS reference for sp.akm(variance = "kss"). Run in this folder:
#   python _generate_akm_twoway_data.py
#   R_LIBS=~/.statspai-rlib-pc-panel Rscript _generate_akm_kss_R.R   -> akm_kss_R.json
# LeaveOutKSS 0.1.1 (CRAN, MIT) is the R translation of the MATLAB package of
# Kline, Saggio and Solvsten (2020). leave_out_level = "obs" leaves out one
# person-year observation, type_algorithm = "exact" computes the leverages
# without random projections, so the numbers are deterministic.
# The package prunes to the leave-one-WORKER-out connected set; the rows it
# keeps are written to the fixture so that both sides use the same sample.
# Its inputs must be sorted by worker and period; akm_twoway.csv is.
suppressMessages({library(LeaveOutKSS); library(jsonlite)})
d <- read.csv("akm_twoway.csv")
stopifnot(all(order(d$worker, d$year) == seq_len(nrow(d))))
d$row <- seq_len(nrow(d)) - 1L
key <- function(w, f, y) paste(w, f, sprintf("%.17g", y))
stopifnot(!anyDuplicated(key(d$worker, d$firm, d$lnw)))

run <- function(controls = NULL) {
  r <- leave_out_KSS(d$lnw, d$worker, d$firm, controls = controls,
                     leave_out_level = "obs", type_algorithm = "exact", paral = FALSE)
  e <- as.data.frame(r$effects)
  list(biased = as.list(r$estimates$biased),
       bias_corrected = as.list(r$estimates$bias_corrected),
       sample_info = r$sample_info$leave_one_out_connected_set,
       n = nrow(e), effects = e)
}
out <- list(versions = list(R = R.version.string,
                            LeaveOutKSS = as.character(packageVersion("LeaveOutKSS"))),
            settings = list(leave_out_level = "obs", type_algorithm = "exact"))
a <- run()
rows <- d$row[match(key(a$effects$id, a$effects$firm_id, a$effects$y_original),
                    key(d$worker, d$firm, d$lnw))]
stopifnot(!anyNA(rows), !is.unsorted(rows))
out$no_controls <- c(a[c("biased", "bias_corrected", "sample_info", "n")],
                     list(rows = rows, pe = a$effects$pe, fe = a$effects$fe))
b <- run(controls = as.matrix(d$x))
out$with_x <- b[c("biased", "bias_corrected", "sample_info", "n")]
write_json(out, "akm_kss_R.json", auto_unbox = TRUE, digits = I(17))
