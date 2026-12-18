# StatsPAI LP-DiD parity, non-absorbing treatment (R side) -- Module 92.
#
# No LP-DiD package is installed on this R side, so this is a DIRECT
# TRANSCRIPTION of the two sample rules, written independently from the
# Python code. The Stata side runs the authors' `lpdid` and is the
# reference that matters; this file checks the rules as stated in words.
#
# A status change at period s means d_s != d_{s-1}; the first period of
# the panel is not a change. With hh = max(h, 0) and k = max(-h - 1, 0):
#
#   stab  (stabilization window L = 3)
#     treated : d goes 0 -> 1 at t, no change in [t - (L + k), t - 1],
#               no change in [t + 1, t + hh]
#     control : no change in [t - (L + k), t + hh]
#   first (first entry against not-yet-treated)
#     treated : d goes 0 -> 1 at t, d == 0 in every earlier period,
#               no change in [t + 1, t + hh]
#     control : d == 0 in every period up to t + hh
#
# Outcome at horizon h: Y_{t+h} - Y_{t-1}; regressor: the treated dummy;
# calendar-time fixed effects; SE clustered by unit with G/(G-1) * (N-1)/(N-K).
# Pooled windows: the mean of Y_{t+h} over the window minus Y_{t-1}, on the
# sample of the window's far end (h = 4 for post, h = -3 for pre).
#
# Tolerance: rel < 1e-10.

.args <- commandArgs(trailingOnly = FALSE)
.file_arg <- grep("^--file=", .args, value = TRUE)
.script_dir <- if (length(.file_arg) > 0) {
  dirname(normalizePath(sub("^--file=", "", .file_arg[1])))
} else {
  getwd()
}
source(file.path(.script_dir, "_common.R"))

suppressPackageStartupMessages({
  library(sandwich)
  library(lmtest)
})

MODULE <- "92_lpdid_nonabsorbing"
COMPARED_HORIZONS <- c(-3, -2, 0, 1, 2, 3, 4)
L_STAB <- 3L

df <- read_csv_strict(MODULE)
df <- df[order(df$unit, df$time), ]
units <- unique(df$unit)
paths <- split(df$d, df$unit)
ys <- split(df$y, df$unit)

# TRUE when no status change falls in positions lo..hi (positions before the
# panel start, and position 1 itself, cannot hold a change).
no_change <- function(d, lo, hi) {
  lo <- max(lo, 2L)
  if (hi < lo) return(TRUE)
  all(d[lo:hi] == d[(lo - 1L):(hi - 1L)])
}

# Rows of the horizon-h sample: unit, time, treated dummy.
sample_at <- function(spec, h) {
  hh <- max(h, 0L)
  k <- max(-h - 1L, 0L)
  out <- list()
  for (u in units) {
    d <- paths[[as.character(u)]]
    n <- length(d)
    for (t in 2:n) {
      if (t + h < 1L || t + hh > n) next
      entry <- d[t] == 1 && d[t - 1L] == 0
      stays <- no_change(d, t + 1L, t + hh)
      if (spec == "stab") {
        before <- no_change(d, t - (L_STAB + k), t - 1L)
        treated <- entry && before && stays
        control <- no_change(d, t - (L_STAB + k), t + hh)
      } else {
        treated <- entry && all(d[1:(t - 1L)] == 0) && stays
        control <- all(d[1:(t + hh)] == 0)
      }
      if (!treated && !control) next
      out[[length(out) + 1L]] <- data.frame(
        unit = u, time = t, dd = as.numeric(treated), stringsAsFactors = FALSE
      )
    }
  }
  do.call(rbind, out)
}

fit_rows <- function(s, hs, statistic) {
  s$dy <- vapply(seq_len(nrow(s)), function(i) {
    y <- ys[[as.character(s$unit[i])]]
    mean(y[s$time[i] + hs]) - y[s$time[i] - 1L]
  }, numeric(1))
  fit <- lm(dy ~ dd + factor(time), data = s)
  vc <- sandwich::vcovCL(fit, cluster = s$unit, type = "HC0", cadjust = TRUE)
  n_obs <- nrow(s)
  vc <- vc * ((n_obs - 1) / (n_obs - fit$rank))
  ct <- lmtest::coeftest(fit, vcov. = vc)
  parity_row(
    module    = MODULE,
    statistic = statistic,
    estimate  = unname(ct["dd", "Estimate"]),
    se        = unname(ct["dd", "Std. Error"]),
    n         = n_obs
  )
}

rows <- list()
for (spec in c("stab", "first")) {
  for (h in COMPARED_HORIZONS) {
    rows[[length(rows) + 1L]] <- fit_rows(
      sample_at(spec, as.integer(h)), h, sprintf("%s_h%d_att", spec, h)
    )
  }
  rows[[length(rows) + 1L]] <- fit_rows(
    sample_at(spec, -3L), c(-3, -2), sprintf("%s_pooled_pre", spec)
  )
  rows[[length(rows) + 1L]] <- fit_rows(
    sample_at(spec, 4L), 0:4, sprintf("%s_pooled_post", spec)
  )
}

write_results(MODULE, rows,
              extra = list(reference_kind = "direct_transcription_no_r_package",
                           stabilization = L_STAB,
                           time_fe = TRUE,
                           cluster = "unit"))
