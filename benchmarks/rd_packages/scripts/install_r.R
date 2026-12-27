# Current CRAN versions into one private library, rdrobust 4.0.0 into another. Usage: Rscript install_r.R <lib> <lib400>
l <- commandArgs(trailingOnly = TRUE)
install.packages(c("rdrobust", "rddensity", "lpdensity", "rdlocrand", "rdpower", "RDHonest"), lib = l[1],
                 repos = "https://cloud.r-project.org")
install.packages("https://cran.r-project.org/src/contrib/Archive/rdrobust/rdrobust_4.0.0.tar.gz", repos = NULL,
                 type = "source", lib = l[2])
