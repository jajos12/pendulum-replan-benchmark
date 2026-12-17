"""Post hoc mechanism checks. No tuned acceptance threshold or new policy."""
import collections
import json
from cap_sensitivity import traces, GROUP, DEV, NOISE

def run():
    b,hit=traces()
    t=hit.copy()
    t[(t<0)|(t>200)]=200
    counts=collections.defaultdict(lambda:collections.Counter())
    for i,(bs,ends) in enumerate(zip(b,t,strict=True)):
        diff=ends[:len(DEV),1]-ends[:len(DEV),0]
        blind=int(diff.sum()<0)
        mix=collections.defaultdict(list)
        for j in range(len(DEV)):
            for d,w in NOISE: mix[bs[j]+d].append((j,w))
        for q in range(len(DEV),len(DEV)+len(GROUP)):
            for d,w in NOISE:
                support=mix.get(bs[q]+d)
                if not support: continue
                new=int(sum(m*diff[j] for j,m in support)<0)
                if new==blind: continue
                delta=int(ends[q,blind]-ends[q,new])
                row=counts[len(support)]
                row['switch_mass']+=w
                row['better_mass']+=w*(delta>0)
                row['worse_mass']+=w*(delta<0)
                row['timeout_transition_mass']+=w*(0<hit[i,q,blind]<=200 and not 0<hit[i,q,new]<=200)
                row['step_gain']+=w*delta
    return {k:dict(v) for k,v in sorted(counts.items())}
if __name__=="__main__": print(json.dumps(run(),indent=2,sort_keys=True))
