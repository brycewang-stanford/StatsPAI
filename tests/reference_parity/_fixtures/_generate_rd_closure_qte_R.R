#!/usr/bin/env Rscript
# Screen for the quantile-treatment-effect part of sp.rd_distribution:
# QTE.RD::rd.qte (Qu and Yoon), local-linear quantile regression on each side
# of the cutoff, no bias correction, bandwidth 0.5 at the median.
#
# This is a different estimator of the same quantity (StatsPAI inverts the
# local-linear CDF), so the two agree only up to sampling error: the test
# built on this file is a screen, not a parity grade.
#
#   R_LIBS=~/.statspai-rlib-pc-rd Rscript \
#     tests/reference_parity/_fixtures/_generate_rd_closure_qte_R.R
suppressPackageStartupMessages({library(QTE.RD); library(jsonlite)})
.a <- commandArgs(trailingOnly = FALSE)
.f <- sub("^--file=", "", .a[grep("^--file=", .a)])
HERE <- if (length(.f)) dirname(normalizePath(.f[1])) else "."
d <- read.csv(file.path(HERE, "rd_closure.csv"))
tau <- c(0.1, 0.25, 0.5, 0.75, 0.9)
r <- rd.qte(y = d$y, x = d$x, d = as.numeric(d$x >= 0), x0 = 0, tau = tau, bdw = 0.5, bias = 0)
out <- list(tau = tau, bdw = 0.5, qte = as.numeric(r$qte),
            q_right = as.numeric(r$qp.est), q_left = as.numeric(r$qm.est),
            `_meta` = list(generated_by = "_generate_rd_closure_qte_R.R",
                           data = "rd_closure.csv", R = R.version.string,
                           QTE.RD = as.character(packageVersion("QTE.RD"))))
write_json(out, file.path(HERE, "rd_closure_qte_R.json"), digits = I(17),
           auto_unbox = TRUE, pretty = TRUE)
cat("wrote rd_closure_qte_R.json\n")
