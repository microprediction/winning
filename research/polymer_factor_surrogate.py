import numpy as np
from sklearn.metrics import roc_auc_score,brier_score_loss
from sklearn.ensemble import HistGradientBoostingClassifier

def main():
    r=np.random.default_rng(42); n=10000; T=24; k=n//2
    z=np.zeros((n,1))
    for t in range(T):
        a=np.pad(z,((0,0),(0,1)),constant_values=np.inf)
        b=np.pad(z,((0,0),(1,0)),constant_values=np.inf)
        z=np.minimum(a,b)+r.normal(size=a.shape)
    x=np.linspace(-1,1,T+1); f=r.uniform(-5,5,n)
    e=z-f[:,None]*x; w=e.argmin(1); obs=np.arange(0,T+1,6)
    X=np.column_stack([np.ones(n),f,x[w],e.min(1),e[:,obs]])
    hs=[1,3,6]
    ys={h:abs(x[(e-h*x).argmin(1)]-x[w])>=.5 for h in hs}
    for h in hs:
        q=HistGradientBoostingClassifier(max_iter=100).fit(X[:k],ys[h][:k]).predict_proba(X[k:])[:,1]
        print('boost',h,roc_auc_score(ys[h][k:],q),brier_score_loss(ys[h][k:],q))
    B=np.linalg.lstsq(X[:k],e[:k],rcond=None)[0]
    C=np.cov((e[:k]-X[:k]@B).T)
    v,U=np.linalg.eigh(C)
    mu=X[k:]@B
    for rank in [0,2,4,8,25]:
        V=U[:,-rank:]*np.sqrt(np.maximum(v[-rank:],0)) if rank else np.zeros((25,0))
        D=np.maximum(np.diag(C-V@V.T),0)
        p={h:[] for h in hs}; rng=np.random.default_rng(123)
        for i in range(0,k,100):
            m=len(mu[i:i+100])
            s=mu[i:i+100,None,:]+rng.normal(size=(m,256,rank))@V.T+rng.normal(size=(m,256,25))*np.sqrt(D)
            low=e[k+i:k+i+m].min(1)
            s=np.maximum(s,low[:,None,None])
            s[np.arange(m),:,w[k+i:k+i+m]]=low[:,None]
            s[:,:,obs]=e[k+i:k+i+m][:,None,obs]
            for h in hs:
                p[h].extend((abs(x[(s-h*x).argmin(2)]-x[w[k+i:k+i+m],None])>=.5).mean(1))
        for h in hs:
            print(rank,h,roc_auc_score(ys[h][k:],p[h]),brier_score_loss(ys[h][k:],p[h]))

if __name__ == '__main__':
    main()
