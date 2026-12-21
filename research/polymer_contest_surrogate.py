import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.ensemble import HistGradientBoostingClassifier

def main():
    r=np.random.default_rng(42); n=10000; T=24
    z=np.zeros((n,1))
    for t in range(T):
        a=np.pad(z,((0,0),(0,1)),constant_values=np.inf)
        b=np.pad(z,((0,0),(1,0)),constant_values=np.inf)
        z=np.minimum(a,b)+r.normal(size=a.shape)
    x=np.linspace(-1,1,T+1); f=r.uniform(-5,5,n)
    e=z-f[:,None]*x; w=e.argmin(1); obs=np.arange(0,T+1,6)
    X=np.column_stack([np.ones(n),f,x[w],e.min(1),e[:,obs]])
    k=n//2
    B=np.linalg.lstsq(X[:k],e[:k],rcond=None)[0]
    residual=e[:k]-X[:k]@B
    C=np.cov(residual.T)
    L=np.linalg.cholesky(C+1e-8*np.eye(T+1))
    mu=X[k:]@B
    for h in [1,3,6]:
        y=abs(x[(e[k:]-h*x).argmin(1)]-x[w[k:]])>=.5
        yt=abs(x[(e[:k]-h*x).argmin(1)]-x[w[:k]])>=.5
        p=[]
        for i in range(0,k,100):
            s=mu[i:i+100,None,:]+r.normal(size=(len(mu[i:i+100]),256,T+1))@L.T
            s=np.maximum(s,e[k+i:k+i+100].min(1)[:,None,None])
            s[np.arange(len(s)),:,w[k+i:k+i+100]]=e[k+i:k+i+100].min(1)[:,None]
            s[:,:,obs]=e[k+i:k+i+100][:,None,obs]
            p.extend((abs(x[(s-h*x).argmin(2)]-x[w[k+i:k+i+100],None])>=.5).mean(1))
        m=HistGradientBoostingClassifier(max_iter=100).fit(X[:k],yt)
        q=m.predict_proba(X[k:])[:,1]
        print(h,y.mean(),roc_auc_score(y,p),brier_score_loss(y,p),roc_auc_score(y,q),brier_score_loss(y,q))

if __name__ == "__main__":
    main()
