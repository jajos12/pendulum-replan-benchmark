"""Run the entire outer comparison with genuine CARL rollouts to cap 400."""
import json
from pathlib import Path
from native_audit import native
from cap_sensitivity import X, ALL, DEV, traces
def main():
    _,elapsed=traces()
    count=0
    for i,x in enumerate(X[:,0,0]):
        for k,fg in enumerate(ALL[len(DEV):],len(DEV)):
            for j,a in enumerate((0,2)):
                _,steps,success=native(float(x),fg,a,cap=400)
                expected=int(elapsed[i,k,j])
                assert (steps,success)==(expected,True),(i,fg,a,steps,expected)
                count+=1
    print(json.dumps({"branches":count,"cap_steps":400,"all_candidate_branches_reach_goal":True}))
if __name__=="__main__": main()
