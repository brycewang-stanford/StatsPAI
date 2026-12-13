# Reference values for sp.replay_correction from the authors' own code.
#   git clone https://github.com/Davidvandijcke/inference_after_coding_agents_replication
#   git -C <clone> checkout c96aaefc2efb3a55d8d74d6157e96129b4a57309
#   Rscript --vanilla _generate_replay_correction_R.R <clone>/code/lib/replay.R \
#     _fixtures/replay_correction_R.json
# Needs jsonlite. The file replay.R is MIT licensed and is not copied here.
a <- commandArgs(TRUE)
source(a[1])
g <- rbind(
  c(0.02516931664290065, 143, 1135, 133, 1850, .05),
  c(0.02516931664290065, 12, 1142, 13, 1858, .05),
  c(0.0284320863889777, 251, 1073, 243, 1909, .05),
  c(0.0269251960652278, 270, 1493, 133, 1493, .05),
  c(0.0411782718890429, 1348, 1494, 1351, 1494, .05),
  c(0.0123, 31, 500, 7, 500, .05), c(0.0123, 79, 500, 32, 500, .05),
  c(0.0123, 79, 500, 32, 500, .01), c(0.04, 5, 40, 3, 200, .05),
  c(0.04, 0, 40, 3, 200, .05), c(0.04, 5, 40, 0, 200, .05),
  c(0.04, 40, 40, 200, 200, .05), c(0.04, 40, 40, 0, 200, .05),
  c(0.3, 10, 60, 20, 60, .1), c(0.0001, 20, 40, 2, 200, .05),
  c(0.9, 10, 40, 30, 200, .05)
)
rows <- lapply(seq_len(nrow(g)), function(i) {
  r <- g[i, ]
  e <- replay_estimate(r[1], r[2], r[3], r[4], r[5])
  ci <- replay_interval_lr(r[1], r[2], r[3], r[4], r[5], gamma = 2 * r[6])$p_interval
  list(pvalue = r[1], tail_matches = r[2], tail_replays = r[3],
       body_matches = r[4], body_replays = r[5], alpha = r[6],
       p = e$p_value, lower = ci[["lower"]], upper = ci[["upper"]])
})
writeLines(jsonlite::toJSON(list(
  source = paste("code/lib/replay.R of github.com/Davidvandijcke/inference_after_coding_agents_replication",
                 "at c96aaefc2efb3a55d8d74d6157e96129b4a57309 (MIT License);",
                 "replay_estimate and replay_interval_lr(gamma = 2 * alpha)"),
  generator = "tests/reference_parity/_generate_replay_correction_R.R",
  r_version = R.version.string, rows = rows
), auto_unbox = TRUE, digits = NA, pretty = TRUE), a[2])
