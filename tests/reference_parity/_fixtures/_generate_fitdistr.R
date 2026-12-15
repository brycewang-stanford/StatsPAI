# Reference values for the families of sp.fit_distribution.
# R 4.5.2, MASS::fitdistr.   Rscript _generate_fitdistr.R
# Writes fitdistr_mass.json (synthetic samples and estimates).
suppressMessages({library(MASS);library(jsonlite)})
set.seed(4); n<-200
D<-list(gamma=round(rgamma(n,2.3,0.7),5)+1e-5,lognormal=round(rlnorm(n,.4,.8),5)+1e-5,exponential=round(rexp(n,.3),5),weibull=round(rweibull(n,1.7,4),5)+1e-5,beta=pmin(pmax(round(rbeta(n,2,5),5),1e-5),1-1e-5),logistic=round(rlogis(n,3,2),5),cauchy=round(rcauchy(n,-1,2),5),poisson=rpois(n,3.2),`negative binomial`=rnbinom(n,size=1.5,mu=4),geometric=rgeom(n,.3),chi2=round(rchisq(n,4),5)+1e-5)
out<-list(R=R.version.string,MASS=as.character(packageVersion("MASS")),data=D,fit=list())
ct<-list(reltol=1e-15,maxit=5000)
F<-list(gamma=function(x) fitdistr(x,"gamma",control=ct),lognormal=function(x) fitdistr(x,"lognormal"),exponential=function(x) fitdistr(x,"exponential"),weibull=function(x) fitdistr(x,"weibull",control=ct),beta=function(x) fitdistr(x,"beta",start=list(shape1=2,shape2=4),control=ct),logistic=function(x) fitdistr(x,"logistic",control=ct),cauchy=function(x) fitdistr(x,"cauchy",control=ct),poisson=function(x) fitdistr(x,"Poisson"),`negative binomial`=function(x) fitdistr(x,"negative binomial",control=ct),geometric=function(x) fitdistr(x,"geometric"),chi2=function(x) fitdistr(x,"chi-squared",start=list(df=3),method="BFGS",control=ct))
for(k in names(F)){f<-suppressWarnings(F[[k]](D[[k]])); out$fit[[k]]<-list(estimate=as.list(f$estimate),sd=as.list(f$sd),loglik=f$loglik)}
cat(toJSON(out,digits=I(16),auto_unbox=TRUE),file="fitdistr_mass.json")
