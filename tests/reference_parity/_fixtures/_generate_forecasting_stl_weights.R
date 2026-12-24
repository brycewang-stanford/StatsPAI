# Robustness weights of stats::stl after 1, 2 and 3 updates, on the "monthly"
# series of forecasting_series.csv. Base R only; run in this folder.
s <- read.csv("forecasting_series.csv")
y <- ts(s$y[s$series == "monthly"], frequency = 12)
f <- lapply(1:3, function(k) stl(y, s.window = 13, t.window = 21, inner = 1, outer = k))
out <- data.frame(do.call(cbind, lapply(f, function(x) x$weights)),
                  do.call(cbind, lapply(f, function(x) x$time.series[, "trend"])))
names(out) <- c(paste0("weights", 1:3), paste0("trend", 1:3))
out[] <- lapply(out, formatC, digits = 17, format = "g")
write.csv(out, "forecasting_stl_weights_R.csv", row.names = FALSE, quote = FALSE)
