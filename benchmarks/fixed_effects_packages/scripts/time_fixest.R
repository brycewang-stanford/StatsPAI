# Usage: Rscript time_fixest.R TASK DATADIR [REPEATS]
suppressMessages({library(fixest); library(data.table)})
setFixest_nthreads(2); setFixest_notes(FALSE); setDTthreads(2)
a <- commandArgs(TRUE); task <- a[1]; dir <- a[2]; reps <- if (length(a) > 2) as.integer(a[3]) else 3L
f <- list(castle = l_homicide ~ post | sid + year, jobs = y ~ x1 + x2 | worker + firm + year,
          big = y ~ x1 + x2 | firm + year, akm = y ~ x1 + x2 | worker + firm + year,
          akmhard = y ~ x1 + x2 | worker + firm + year,
          big_pois = cnt ~ x1 + x2 | firm + year)[[task]]
cl <- if (task == "castle") ~sid else ~firm
d <- as.data.frame(fread(file.path(dir, paste0(sub("_pois", "", task), ".csv"))))
w <- read.csv(file.path(dir, "jobs.csv")); invisible(feols(y ~ x1 + x2 | worker + firm + year, w, cluster = ~firm))
t <- numeric(reps)
for (i in seq_len(reps)) t[i] <- system.time({
  m <- if (task == "big_pois") fepois(f, d, cluster = cl) else feols(f, d, cluster = cl)
  s <- se(m) })[["elapsed"]]
rss <- NA
cat(sprintf("TIME|%s|fixest|%.4f|%.4f|%.4f|%d|%.12g|%.12g|%d|%s\n", task, median(t), min(t), max(t), reps,
            coef(m)[1], s[1], nobs(m), rss))
