#!/usr/bin/env python3
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from scipy import sparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from malefly.pacman import MicroPacman
from malefly.learning import FlyReservoirController

def small_proxy(n=4096,k=20,seed=7):
    rng=np.random.default_rng(seed)
    rows=np.repeat(np.arange(n,dtype=np.int32),k)
    cols=rng.integers(0,n,size=n*k,dtype=np.int32)
    pre_sign=np.where(rng.random(n)<0.72,1.0,-1.0).astype(np.float32)
    data=rng.integers(1,5,size=n*k,dtype=np.int16).astype(np.float32)*pre_sign[cols]
    return sparse.coo_matrix((data,(rows,cols)),shape=(n,n),dtype=np.float32).tocsr()

def random_eval(env, episodes=60, seed=0):
    rng=np.random.default_rng(seed); rs=[]; fs=[]
    for _ in range(episodes):
        obs=env.reset(); done=False; total=0.; info={'foods':0}
        while not done:
            st=env.step(int(rng.integers(4))); obs=st.obs; done=st.done; total+=st.reward; info=st.info
        rs.append(total); fs.append(info.get('foods',0))
    return {'mean_return':float(np.mean(rs)),'std_return':float(np.std(rs)),'mean_foods':float(np.mean(fs))}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--episodes',type=int,default=600); ap.add_argument('--seed',type=int,default=3); ap.add_argument('--out',default='results/pacman.json')
    a=ap.parse_args(); out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    W=small_proxy(seed=a.seed)
    env=MicroPacman(seed=a.seed,ghost=True,max_steps=70)
    ctrl=FlyReservoirController(W,obs_dim=12,seed=a.seed,sim_steps=4,dt_ms=2.0)
    random_before=random_eval(MicroPacman(seed=a.seed+100,ghost=True,max_steps=70),episodes=60,seed=a.seed+999)
    before=ctrl.evaluate(MicroPacman(seed=a.seed+100,ghost=True,max_steps=70),episodes=60)
    t=time.perf_counter(); stats=ctrl.train(env,episodes=a.episodes); elapsed=time.perf_counter()-t
    after=ctrl.evaluate(MicroPacman(seed=a.seed+100,ghost=True,max_steps=70),episodes=60)
    result={"network":{"neurons":W.shape[0],"edges":int(W.nnz),"source":"scale-reduced sparse proxy; official loader included"},
            "training":{"episodes":a.episodes,"seconds":elapsed,"last100_return":float(np.mean(stats.returns[-100:])),"first100_return":float(np.mean(stats.returns[:100])),"last100_foods":float(np.mean(stats.foods[-100:])),"first100_foods":float(np.mean(stats.foods[:100]))},
            "eval_random":random_before,
            "eval_before":{k:v for k,v in before.items() if k not in ('returns','foods')},
            "eval_after":{k:v for k,v in after.items() if k not in ('returns','foods')},
            "curve":{"returns":stats.returns,"foods":stats.foods,"losses":stats.losses}}
    out.write_text(json.dumps(result,indent=2)); print(json.dumps({k:v for k,v in result.items() if k!='curve'},indent=2))
if __name__=='__main__': main()
