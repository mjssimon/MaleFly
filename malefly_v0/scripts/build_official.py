#!/usr/bin/env python3
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from malefly.connectome import load_official_streaming, save_npz

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('raw_dir'); ap.add_argument('--out',default='data/malecns_v1_graph.npz'); ap.add_argument('--min-synapses',type=int,default=3); ap.add_argument('--traced-only',action='store_true')
    a=ap.parse_args(); t=time.perf_counter(); c=load_official_streaming(a.raw_dir,traced_only=a.traced_only,min_synapses=a.min_synapses); save_npz(c,a.out)
    print(json.dumps({"source":c.source,"neurons":c.n_neurons,"edges":c.n_edges,"seconds":time.perf_counter()-t,"out":a.out},indent=2))
if __name__=='__main__': main()
