#!/usr/bin/env python3
import argparse, gc, json, sys, time, resource
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from malefly.connectome import make_scale_proxy
from malefly.snn import SparseLIF, EventSparseLIF, LIFParams

def bench(cls,W,n,steps,seed=9):
    p=LIFParams(dt_ms=2.0,delay_ms=2.0,w_syn_mv=0.06)
    b=cls(W,p)
    rng=np.random.default_rng(seed); sensory=rng.choice(n,size=min(4096,n),replace=False)
    ext=np.zeros(n,dtype=np.float32); ext[sensory]=45.0
    # warmup includes numba JIT for event-driven kernel
    b.step(ext); b.step(None)
    b.reset(); b.step(ext)
    times=[]; spike_counts=[]
    for i in range(steps):
        t=time.perf_counter(); s=b.step(ext if i<2 else None); times.append(time.perf_counter()-t); spike_counts.append(int(s.sum()))
    return {"step_seconds_mean":float(np.mean(times)),"step_seconds_p95":float(np.percentile(times,95)),"steps_per_second":float(1/np.mean(times)),"spikes":spike_counts}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--neurons',type=int,default=166691); ap.add_argument('--edges',type=int,default=25582938); ap.add_argument('--steps',type=int,default=8); ap.add_argument('--out',default='results/fullscale_benchmark.json')
    a=ap.parse_args(); t0=time.perf_counter(); c=make_scale_proxy(a.neurons,a.edges); build=time.perf_counter()-t0
    csr=bench(SparseLIF,c.W,a.neurons,a.steps)
    event=bench(EventSparseLIF,c.W,a.neurons,a.steps)
    rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result={"source":c.source,"neurons":c.n_neurons,"edges":c.n_edges,"build_seconds":build,"csr":csr,"event_driven":event,"speedup_event_vs_csr":float(csr['step_seconds_mean']/event['step_seconds_mean']),"peak_rss_mb":float(rss_kb/1024)}
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
