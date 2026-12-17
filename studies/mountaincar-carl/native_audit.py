"""Exact paired native MountainCar audit; compare outcomes, not trained policies."""
import math
import hashlib
import json
import warnings
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import numpy as np

warnings.filterwarnings("ignore", message="Module .* not found.*")
from carl.envs.gymnasium.classic_control.carl_mountaincar import CARLMountainCar
from carl.context.selection import CustomSelector

DEV = ((.001,.001875),(.001,.003125),(.00075,.0025),(.00125,.0025))
GROUPS = {"dev":DEV,"inner":((.001,.002125),(.001,.002875),(.000875,.0025),(.001125,.0025)),
          "outer":((.001,.001625),(.001,.003375),(.000625,.0025),(.001375,.0025)),
          "joint":((.00075,.001875),(.00075,.003125),(.00125,.001875),(.00125,.003125))}
NOISE=((-1,15),(0,70),(1,15))
WIDTH=.0001
GOAL=.45

def ctx(fg,x=None):
    c=dict(force=fg[0],gravity=fg[1],goal_position=GOAL,goal_velocity=0.)
    if x is not None:
        c.update(min_position_start=x,max_position_start=x)
    return c

def public(o):
    assert o["context"] == {} and o["obs"].dtype == np.float32
    return tuple(map(float,o["obs"]))

def scalar(x, fg, act):
    v=0.
    for t in range(1,201):
        a=-1 if t==1 else act-1 if t==2 else (-1 if np.float32(v)<0 else 1)
        v=max(-.07,min(.07,v + a*fg[0] - fg[1]*math.cos(3*x)))
        x=max(-1.2,min(.6,x+v))
        if x==-1.2 and v<0: v=0.
        if t==1: read=float(np.float32(v))
        if x>=GOAL and v>=0: return read,t,True
    return read,200,False

def native(x, fg, act, cap=200):
    base=gym.make("MountainCar-v0",max_episode_steps=cap)
    with CARLMountainCar(env=base,contexts={0:ctx(fg,x)},obs_context_features=[]) as e:
        o,i=e.reset(seed=1)
        px,v=public(o)
        assert px==float(np.float32(x)) and v==0. and i=={"context_id":0}
        for t in range(1,cap+1):
            a=0 if t==1 else act if t==2 else (0 if v<0 else 2)
            o,r,end,trunc,i=e.step(a)
            _,v=public(o)
            assert r==-1 and (not trunc or t==cap) and i=={"context_id":0}
            if t==1: read=v
            if end or trunc: return read,t,bool(end)
    raise AssertionError("Did not end by TimeLimit")

def leak_check():
    contexts={j:ctx(fg) for j,fg in enumerate(DEV)}
    with CARLMountainCar(contexts=contexts) as e:
        o,i=e.reset(seed=1)
        visible_default=sorted(o["context"])
        assert o["context"]["force"]==contexts[i["context_id"]]["force"]
    with CARLMountainCar(contexts=contexts,obs_context_features=[]) as e:
        stock=[]
        for idx in range(12):
            o,i=e.reset(seed=1); stock.append(int(i["context_id"]))
            o,r,t,tr,step_i=e.step(0)
            assert public(o) and step_i["context_id"]==i["context_id"]
        assert stock==[i%4 for i in range(12)]
        a=float(public(e.reset(seed=1)[0])[0])
        with gym.make("MountainCar-v0") as g:
            b=float(g.reset(seed=1)[0][0])
        rng=np.random.default_rng(1)
        assert b==float(np.float32(rng.uniform(-.6,-.4)))
        assert a==float(np.float32(rng.uniform(-.6,-.4))) and a!=b
    rng=np.random.default_rng(83119)
    def draw(selector):
        j=int(rng.integers(0,len(contexts)))
        return selector.contexts[selector.contexts_keys[j]],j
    iids=[]
    with CARLMountainCar(contexts=contexts,obs_context_features=[],context_selector=CustomSelector,
                         context_selector_kwargs={"selector_function":draw}) as e:
        resets=[]
        for idx in range(256):
            o,info=e.reset(seed=1)
            resets.append(public(o)); iids.append(int(info["context_id"]))
        assert len(set(resets))==1 and len(set(iids))==len(contexts)
        assert any(x!=y for x,y in zip(iids,stock*22))
    return {"stock_context_order":stock,"default_observation_context_keys":visible_default,
            "masked_raw_info_keys_reset_and_step":["context_id"],
            "iid_first_12_evaluator_only":iids[:12],
            "iid_sequence_sha256":hashlib.sha256(bytes(iids)).hexdigest(),
            "iid_cycle_match_rate":sum(c==i%4 for i,c in enumerate(iids))/256,
            "iid_repeated_seed_unique_public_resets":len(set(resets)),
            "seed_1_std_gym_reset_x":b,"seed_1_carl_reset_x":a}

def choose(x_bin, blind, policy):
    # No environment, context, step/reset metadata or episode index.
    return policy.get(x_bin,blind)

def main():
    assert version("gymnasium")=="0.29.1"
    assert version("carl-bench")=="1.1.1"
    summary=leak_check()
    stats={key:[dict(force=f,gravity=g,blind=0,sensor=0,blind_ok=0,sensor_ok=0,
                    flips_up=0,flips_down=0,unseen=0,harm_seen=0) for f,g in ctxs]
           for key,ctxs in GROUPS.items()}
    comparisons=0
    for t in range(100):
        x=-.6+.002*(t+.5)
        all_fg=dict.fromkeys(fg for group in GROUPS.values() for fg in group)
        outcomes={}
        for fg in all_fg:
            got=[native(x,fg,a) for a in (0,2)]
            expected=[scalar(x,fg,a) for a in (0,2)]
            assert got==expected,(x,fg,got,expected)
            assert got[0][0]==got[1][0]
            outcomes[fg]=got
            comparisons+=2
        blind=int(sum(outcomes[fg][1][1]-outcomes[fg][0][1] for fg in DEV)<0)
        deltas={}
        for fg in DEV:
            p,q=outcomes[fg]; k=math.floor(p[0]/WIDTH)
            for d,w in NOISE:
                deltas[k+d]=deltas.get(k+d,0)+w*(q[1]-p[1])
        rule={k:int(gap<0) for k,gap in deltas.items()}
        for key,ctxs in GROUPS.items():
            for fg,row in zip(ctxs,stats[key],strict=True):
                pair=outcomes[fg]; k=math.floor(pair[0][0]/WIDTH)
                _,bt,bc=pair[blind]
                for d,w in NOISE:
                    j=choose(k+d,blind,rule)
                    _,st,sc=pair[j]
                    for label,metric in [("blind",bt),("sensor",st),("blind_ok",bc),("sensor_ok",sc),
                                         ("flips_up",sc and not bc),("flips_down",bc and not sc),
                                         ("unseen",k+d not in rule),
                                         ("harm_seen",bc and not sc and k+d in rule)]:
                        row[label]+=w*metric
    for rows in stats.values():
        for row in rows:
            for label in row.keys()-{"force","gravity"}:
                row[label]/=10000
    joined={key:{label:sum(row[label] for row in rows)/len(rows)
                 for label in sorted(rows[0].keys()-{"force","gravity"})}
            for key,rows in stats.items()}
    result={"versions":{k:version(k) for k in ("gymnasium","carl-bench","numpy","ConfigSpace","pygame",
              "farama-notifications","more-itertools","scipy")},
            "parity_branch_count":comparisons,"information":summary,"averages":joined,"contexts":stats}
    print(json.dumps(result,indent=2,sort_keys=True))

if __name__=="__main__": main()
