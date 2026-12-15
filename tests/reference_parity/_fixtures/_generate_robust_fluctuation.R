# Reference values for sp.ltsreg and sp.cusum_test.
# R 4.5.2, robustbase (ltsReg), MASS (lqs), strucchange (efp, sctest).
#   Rscript _generate_robust_fluctuation.R
# Writes lts_robustbase.json and efp_strucchange.json.
suppressMessages({library(robustbase);library(MASS);library(jsonlite)})
set.seed(11)
n<-120; x1<-rnorm(n);x2<-rexp(n); y<-1+2*x1-x2+rnorm(n); i<-1:25; x1[i]<-rnorm(25,6,.5); y[i]<-rnorm(25,-12,1); syn<-data.frame(y=round(y,4),x1=round(x1,4),x2=round(x2,4))
DD<-list(stackloss=list(d=setNames(stackloss,c("air","water","acid","loss")),f=loss~air+water+acid),starsCYG=list(d=setNames(starsCYG,c("temp","light")),f=light~temp),syn=list(d=syn,f=y~x1+x2))
out<-list(R=R.version.string,robustbase=as.character(packageVersion("robustbase")),MASS=as.character(packageVersion("MASS")),sets=list())
for(k in names(DD)){ d<-DD[[k]]$d;f<-DD[[k]]$f; fits<-list()
 for(a in c(.5,.75)) for(corr in c(FALSE,TRUE)){
  set.seed(1); m<-ltsReg(f,data=d,alpha=a,nsamp=if(nrow(d)<60)"exact" else 5000,use.correction=corr); s<-summary(m)
  fits[[length(fits)+1]]<-list(alpha=a,correction=corr,h=m$quan,raw=unname(m$raw.coefficients),raw_scale=m$raw.scale,crit=m$crit,coef=unname(coef(m)),scale=m$scale,raw_weights=unname(m$raw.weights),weights=unname(m$lts.wt),raw_cnp2=m$raw.cnp2,cnp2=m$cnp2,se=unname(s$coefficients[,2]),df=unname(s$df),rsq=m$rsquared)
 }
 q<-lqs(f,data=d,method="lts",nsamp=if(nrow(d)<60)"exact" else 5000)
 out$sets[[k]]<-list(data=d,formula=deparse(f),fits=fits,lqs=list(coef=unname(coef(q)),crit=q$crit,h=q$call$quantile))
}
cat(toJSON(out,digits=I(16),auto_unbox=TRUE),file="lts_robustbase.json")

suppressMessages({library(strucchange);library(jsonlite)})
set.seed(3); n<-90; x1<-rnorm(n,1);x2<-cumsum(rnorm(n))/5; y<-1+.5*x1-x2*(1+.6*(1:n>55))+rnorm(n)
d<-round(data.frame(y,x1,x2),5); data(Nile)
out<-list(R=R.version.string,strucchange=as.character(packageVersion("strucchange")),data=d,nile=as.numeric(Nile),runs=list())
S<-list(d=list(f=y~x1+x2,d=d),nile=list(f=nile~1,d=data.frame(nile=as.numeric(Nile))))
for(k in names(S)) for(ty in c("RE","ME","OLS-MOSUM")) for(re in c(TRUE,FALSE)) for(h in c(.15,.25)) {
 if(!(ty %in% c("RE","ME")) && !re) next
 if(h==.25 && !(ty %in% c("ME","OLS-MOSUM"))) next
 e<-efp(S[[k]]$f,data=S[[k]]$d,type=ty,h=h,rescale=re)
 for(fn in c("max",if(ty=="RE")"range")){ s<-sctest(e,functional=fn)
 p<-as.matrix(e$process)
 out$runs[[length(out$runs)+1]]<-list(set=k,type=ty,rescale=re,h=h,functional=fn,stat=unname(s$statistic),p=unname(s$p.value),first=unname(p[2,]),mid=unname(p[ceiling(nrow(p)/2),]),rows=nrow(p))}
}
cat(toJSON(out,digits=I(16),auto_unbox=TRUE),file="efp_strucchange.json")
