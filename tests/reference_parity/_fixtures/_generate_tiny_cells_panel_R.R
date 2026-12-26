# Reference values for tests/reference_parity/test_random_data_sweep_parity.py
# Run in this folder. did 2.5.1.
suppressPackageStartupMessages(library(did))
d <- read.csv("tiny_cells_panel.csv")
m <- att_gt("y", "t", "id", "g", ~1, data = d, control_group = "notyettreated",
            base_period = "varying", bstrap = FALSE, cband = FALSE)
print(cbind(m$group, m$t, m$att, m$se), digits = 12)
a <- aggte(m, type = "simple", na.rm = TRUE)
print(c(a$overall.att, a$overall.se), digits = 12)
