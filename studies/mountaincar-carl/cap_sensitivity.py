"""Keep 200-step policy frozen. Check whether timeout loss persists at longer caps."""
from pathlib import Path
import json
import math
import numpy as np

from native_audit import GROUPS, DEV, WIDTH, NOISE, GOAL
GROUP=GROUPS["outer"]
CAPS=(200,400,800)
X=np.array([-.6+.002*(t+.5) for t in range(100)])[:,None,None]
ALL=(*DEV,*GROUP)
F,G=np.array(ALL).T[:,:,None]
A=np.array([-1,1])[None,None,:]

def step(x,v,a):
    v=np.clip(v+a*F-G*np.cos(3*x),-.07,.07)
    x=np.clip(x+v,-1.2,.6)
    v=np.where((x==-1.2)&(v<0),0,v)
    return x,v

def traces():
    x,v=step(X,np.zeros_like(X),-1)
    public_bin=np.floor(v.astype(np.float32).astype(np.float64)/WIDTH).astype(int)[...,0]
    x,v=step(x,v,A)
    elapsed=np.full(x.shape,-1)
    for t in range(2,max(CAPS)+1):
        if t>2: x,v=step(x,v,np.where(v.astype(np.float32)<0,-1,1))
        elapsed=np.where((x>=GOAL)&(v>=0)&(elapsed==-1),t,elapsed)
        if (elapsed>0).all(): break
    return public_bin,elapsed

def audit():
    b,t=traces()
    hit=np.where(t>0,t,max(CAPS)+1)
    dt=np.minimum(hit,200)
    obsrows=[]
    for i,(bins,times) in enumerate(zip(b,dt,strict=True)):
        diff=times[:len(DEV),1]-times[:len(DEV),0]
        fixed=int(diff.sum()<0)
        gap={}
        for j in range(len(DEV)):
            for d,w in NOISE: gap[bins[j]+d]=gap.get(bins[j]+d,0)+w*diff[j]
        for j in range(len(DEV),len(ALL)):
            for d,w in NOISE:
                use=int(gap[bins[j]+d]<0) if bins[j]+d in gap else fixed
                obsrows.append((j-len(DEV),hit[i,j,fixed],hit[i,j,use],w/10000))
    rows=np.asarray(obsrows)
    out={}
    for cap in CAPS:
        out[cap]={}
        for k in range(len(GROUP)):
            _,tb,ts,w=rows[rows[:,0]==k].T
            bsol=tb<=cap;sso=ts<=cap
            out[cap][k]={"blind":float(w@np.minimum(tb,cap)),"sensor":float(w@np.minimum(ts,cap)),
                         "blind_ok":float(w@bsol),"sensor_ok":float(w@sso),
                         "flips_up":float(w@(sso&~bsol)),"flips_down":float(w@(bsol&~sso))}
    gold=json.loads(Path("native_audit.json").read_text())["contexts"]["outer"]
    for k in range(4):
        for m,v in out[200][k].items(): assert math.isclose(v,gold[k][m],abs_tol=1e-10)
    return out
if __name__=="__main__": print(json.dumps(audit(),indent=2,sort_keys=True))
