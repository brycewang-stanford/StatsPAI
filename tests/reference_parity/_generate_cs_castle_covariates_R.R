# R did 2.5.1 on the Castle doctrine data with four covariates, the reference of
# tests/test_gaps_econ_usability.py::test_cs_castle_covariates_flag_the_small_cohorts.
# Rscript tests/reference_parity/_generate_cs_castle_covariates_R.R <castle_2013.csv> <cells.csv>
# prints the overall ATT and its standard error and writes the cells.
suppressPackageStartupMessages(library(did)); a<-commandArgs(TRUE); d<-read.csv(a[1]); d$g<-ifelse(is.na(d$effyear),0,d$effyear)
r<-suppressWarnings(suppressMessages(att_gt("l_homicide","year","sid","g",xformla=~l_police+unemployrt+l_income+poverty,data=d,bstrap=FALSE,cband=FALSE,base_period="universal")))
write.csv(data.frame(group=r$group,time=r$t,R=r$att,Rse=r$se),a[2],row.names=FALSE)
for(ty in c("simple","dynamic"))cat(ty,tryCatch({s<-suppressWarnings(aggte(r,ty,na.rm=TRUE,bstrap=FALSE,cband=FALSE));c(s$overall.att,s$overall.se)},error=function(e)substr(conditionMessage(e),1,80)),"\n")
