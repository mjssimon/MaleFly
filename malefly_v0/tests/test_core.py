import numpy as np
import pandas as pd
from scipy import sparse
from malefly.connectome import build_from_frames
from malefly.snn import SparseLIF, LIFParams
from malefly.pacman import MicroPacman

def test_connectome_sign_and_filter():
    ann=pd.DataFrame({"bodyId":[1,2,3],"status":["Traced"]*3,"superclass":["x"]*3})
    nt=pd.DataFrame({"bodyId":[1,2,3],"predicted_nt":["acetylcholine","gaba","dopamine"]})
    edges=pd.DataFrame({"body_pre":[1,2,3],"body_post":[2,1,1],"weight":[4,5,9]})
    c=build_from_frames(ann,nt,edges)
    assert c.n_neurons==3
    # dopamine is intentionally omitted from fast signed current graph
    assert c.n_edges==2
    assert c.W[1,0] == 4
    assert c.W[0,1] == -5

def test_lif_spikes_with_external_drive():
    W=sparse.csr_matrix((2,2),dtype=np.float32)
    b=SparseLIF(W,LIFParams(dt_ms=1.0))
    ext=np.array([40.0,0.0],dtype=np.float32)
    fired=False
    for _ in range(20): fired = fired or bool(b.step(ext)[0])
    assert fired

def test_recurrent_delay():
    W=sparse.csr_matrix(np.array([[0,0],[30,0]],dtype=np.float32))
    p=LIFParams(dt_ms=1.0,delay_ms=2.0,w_syn_mv=1.0)
    b=SparseLIF(W,p)
    # force neuron 0 to spike, then remove drive; neuron 1 must not react instantaneously
    s0=b.step(np.array([1000.0,0],dtype=np.float32)); assert s0[0]==1
    v1=float(b.v[1])
    b.step(np.zeros(2,dtype=np.float32)); assert float(b.v[1])==v1
    b.step(np.zeros(2,dtype=np.float32)); assert float(b.v[1])>v1

def test_pacman_obs_and_step():
    e=MicroPacman(seed=4)
    o=e.reset(); assert o.shape==(12,)
    st=e.step(0); assert st.obs.shape==(12,)
