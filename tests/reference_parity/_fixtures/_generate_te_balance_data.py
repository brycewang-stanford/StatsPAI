"""Synthetic data of the balance and regression-adjustment checks (seeded)."""
import numpy as np
import pandas as pd
rng=np.random.default_rng(20261214); n=300
x1=rng.normal(size=n).round(4); x2=rng.gamma(2,1,n).round(4); x3=(rng.uniform(size=n)<.4).astype(int)
e=1/(1+np.exp(-(-.3+.5*x1+.2*x2-.4*x3)))
d=(rng.uniform(size=n)<e).astype(int)
u1=.2*x1-.3*x3+rng.gumbel(size=n); u2=-.4+.5*x2*.5+rng.gumbel(size=n); u0=rng.gumbel(size=n)
m=np.argmax(np.c_[u0,u1,u2],1)
cl=np.repeat(np.arange(30),10); ce=rng.normal(size=30)[cl]*.7
y=(1+.8*d+.5*x1+.3*x2-.2*x3+.3*d*x1+.4*(m==1)+.9*(m==2)+ce+rng.normal(size=n)).round(5)
yb=(rng.uniform(size=n)<1/(1+np.exp(-(-.5+.6*d+.5*x1+ce)))).astype(int)
yc=rng.poisson(np.exp(.2+.3*d+.2*x1+.3*ce))
w=rng.uniform(.5,2,n).round(3)
# matched sets: variable sizes, within x3; some unmatched
ms=np.full(n,np.nan); k=0
for g in (0,1):
    t=np.where((d==1)&(x3==g))[0]; c=list(np.where((d==0)&(x3==g))[0])
    for i in t:
        r=1+ (i%3)
        if len(c)<r: break
        c.sort(key=lambda j:(abs(x1[j]-x1[i]),j)); take=c[:r]; c=c[r:]
        k+=1; ms[i]=k; ms[take]=k
    # some sets with 2 treated
df=pd.DataFrame(dict(y=y,yb=yb,yc=yc,d=d,m=m,x1=x1,x2=x2,x3=x3,cl=cl,w=w,mset=ms))
# merge a few sets so that several treated share one set
for a,b in ((1,2),(5,6),(9,10)): df.loc[df.mset==b,"mset"]=a
df.to_csv("te_balance_data.csv",index=False); print(df.d.mean(), df.m.value_counts().to_dict(), df.mset.notna().sum(), df.mset.nunique())
