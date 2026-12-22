"""Sensitivity to batch composition. Diagnostic refits, no candidate selection."""
from .retention import samples,bin_w,score
from .common import *

def run():
    m=model(15)
    U,T,train,v=samples()
    mu,sd=pc.feature_scale(m,initial=False)
    d=np.asarray(m["delta"])
    X=(U-mu)/sd
    y=(T-U[:,-6:]+d)/(2*d)
    iv=np.where(~train)[0]
    it=np.where(train)[0]
    check(len(it)==43198 and len(iv)==14400,"sample set")
    period=3+U[iv,19:22].argmax(axis=1)
    def at(z):
        return bin_w(z[np.arange(len(iv)),period])
    teacher=at(T[iv])
    fixed=at(score(m,U[iv])[1])
    prev=at(score(model(14),U[iv])[1])
    # Count the row identities sampled in the same update / position when N changes.
    def draws(n):
        gen=np.random.default_rng(m['seed']+1)
        pc.init(gen,tuple(m['correction_diagnostics']['sizes']))
        return gen.integers(0,n,(250,m['training']['batch']))
    a,b=draws(40318),draws(43198)
    counts=[]
    for i in range(len(a)):
        counts.append(len(set(a[i]).intersection(b[i])))
    width=int(m["hidden"])
    results=[]
    for seed in (None,17001,17002):
        ix=it if seed is None else np.random.default_rng(seed).permutation(it)
        p,tr=pc._train_head(X[ix],y[ix],X[iv],y[iv],width,m['seed']+1,m['training'])
        out=pc.squash(pc.forward(p,X[iv])[0],-d,d)
        current=at(np.clip(U[iv,-6:]+out,*m['bounds']))
        loss=float(np.mean(((out+d)/(2*d)-y[iv])**2))
        r=dict(permutation=seed,relative_to_v15=int(sum(current!=fixed)),relative_to_v14=int(sum(current!=prev)),
               normalized_mse=loss,vs_teacher=int(sum(current!=teacher)),
               steps=tr['history'][-1][0],best_step=min(tr['history'],key=lambda z:z[1])[0],
               fit_sha=digest([z.tolist() for z in p]),vs_local=int(sum(current!=local)) if seed else 0)
        if not seed:
            local=current
        print(r,flush=True)
        results.append(r)
    s=dict(n_train=len(it),n_hold=len(iv),head_seed=m['seed']+1,parent=m['sha256'],history=META['id'],
           draws_compared=a.size,same_slot=int(sum((a==b).ravel())),mean_shared_unique=float(np.mean(counts)),
           batch_size=a.shape[1],updates_sampled=a.shape[0],fits=results)
    save(OUT/'order_sensitivity.json',s)
    print(s['same_slot'],s['mean_shared_unique'])
if __name__=="__main__":run()
