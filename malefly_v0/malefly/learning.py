from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from .snn import SparseLIF, EventSparseLIF, LIFParams

@dataclass
class TrainStats:
    returns: list
    foods: list
    losses: list

class FlyReservoirController:
    """Fixed recurrent SNN + reward-trained linear action readout.

    The recurrent graph is never modified. This cleanly separates connectome dynamics from
    the task-specific interface. A later milestone can replace the readout with dopamine-
    modulated plasticity inside anatomically identified circuits.
    """
    def __init__(self, W:sparse.spmatrix, obs_dim:int, n_actions:int=4, *, seed:int=0,
                 input_fraction:float=0.10, readout_fraction:float=0.30, sim_steps:int=6,
                 dt_ms:float=2.0, w_syn_mv:float=0.16, engine_cls=SparseLIF):
        self.rng=np.random.default_rng(seed)
        self.n=W.shape[0]; self.obs_dim=obs_dim; self.n_actions=n_actions; self.sim_steps=sim_steps
        p=LIFParams(dt_ms=dt_ms, delay_ms=2.0, w_syn_mv=w_syn_mv)
        self.brain=engine_cls(W,p)
        n_in=max(obs_dim*8, int(self.n*input_fraction))
        n_ro=max(128, int(self.n*readout_fraction))
        perm=self.rng.permutation(self.n)
        self.input_idx=perm[:n_in]
        self.readout_idx=perm[n_in:n_in+n_ro]
        # balanced random sensory projection; positive conductance pulses only
        self.encoder=self.rng.uniform(4.0,11.0,size=(obs_dim,n_in)).astype(np.float32)
        self.encoder*= (self.rng.random((obs_dim,n_in)) < 0.30)
        self.theta=np.zeros((n_ro+1,n_actions),dtype=np.float32)
        self.last_features=np.zeros(n_ro+1,dtype=np.float32)

    def reset_state(self): self.brain.reset()

    def features(self,obs:np.ndarray)->np.ndarray:
        drive=(np.asarray(obs,dtype=np.float32) @ self.encoder).astype(np.float32)
        counts=np.zeros(len(self.readout_idx),dtype=np.float32)
        ext=np.zeros(self.n,dtype=np.float32)
        for _ in range(self.sim_steps):
            ext.fill(0); ext[self.input_idx]=drive
            sp=self.brain.step(ext)
            counts+=sp[self.readout_idx]
        # Preserve useful subthreshold state as a reservoir feature so training does not depend
        # on an arbitrary global tonic current just to force spikes.
        v=(self.brain.v[self.readout_idx]-self.brain.p.v_rest)/(self.brain.p.v_threshold-self.brain.p.v_rest)
        feat=0.65*(counts/max(1,self.sim_steps))+0.35*np.clip(v,0,2)
        feat=np.concatenate([feat.astype(np.float32),np.array([1.0],dtype=np.float32)])
        norm=np.linalg.norm(feat[:-1])
        if norm>1e-6: feat[:-1]/=norm
        self.last_features=feat
        return feat

    def q(self,obs):
        f=self.features(obs); return f @ self.theta, f

    def act(self,obs,epsilon:float):
        q,f=self.q(obs)
        if self.rng.random()<epsilon: return int(self.rng.integers(self.n_actions)),q,f
        return int(np.argmax(q)),q,f

    def train(self,env,episodes:int=500,alpha:float=0.08,gamma:float=0.96,eps0:float=0.55,eps1:float=0.05):
        returns=[]; foods=[]; losses=[]
        for ep in range(episodes):
            obs=env.reset(); self.reset_state(); total=0.; ep_loss=[]
            eps=eps1+(eps0-eps1)*np.exp(-4.0*ep/max(1,episodes-1))
            done=False; last_info={"foods":0}
            while not done:
                a,q,f=self.act(obs,eps)
                st=env.step(a); total+=st.reward; last_info=st.info
                if st.done:
                    target=st.reward
                else:
                    q2,f2=self.q(st.obs)
                    target=st.reward+gamma*float(np.max(q2))
                td=target-float(q[a])
                self.theta[:,a]+=np.float32(alpha*td)*f
                ep_loss.append(td*td)
                obs=st.obs; done=st.done
            returns.append(total); foods.append(last_info.get("foods",0)); losses.append(float(np.mean(ep_loss) if ep_loss else 0))
        return TrainStats(returns,foods,losses)

    def evaluate(self,env,episodes:int=50):
        rs=[]; fs=[]
        for _ in range(episodes):
            obs=env.reset(); self.reset_state(); done=False; total=0.; info={"foods":0}
            while not done:
                q,_=self.q(obs); a=int(np.argmax(q)); st=env.step(a); obs=st.obs; done=st.done; total+=st.reward; info=st.info
            rs.append(total); fs.append(info.get("foods",0))
        return {"mean_return":float(np.mean(rs)),"std_return":float(np.std(rs)),"mean_foods":float(np.mean(fs)),"returns":rs,"foods":fs}
