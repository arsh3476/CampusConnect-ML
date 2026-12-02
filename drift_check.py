"""Population Stability Index (PSI) check against the saved training baseline."""
import json, sys
from pathlib import Path
import numpy as np
from data import FEATURES, make_data
version=sys.argv[1] if len(sys.argv)>1 else 'v1'
meta=json.loads((Path(__file__).parent/'models'/version/'meta.json').read_text())
X,_=make_data(2000,seed=2026,drift=True)
def psi(expected,actual):
    e=np.asarray(expected,dtype=float)+1e-6; a=np.asarray(actual,dtype=float)+1e-6; e/=e.sum(); a/=a.sum()
    return float(np.sum((a-e)*np.log(a/e)))
for i,name in enumerate(FEATURES):
    base=meta['baseline']['features'][name]; edges=base['edges']; bins=np.searchsorted(edges,X[:,i],side='left'); counts=np.bincount(bins,minlength=len(edges)+1)
    score=psi(base['expected'],counts); print(f'{name}: PSI={score:.3f}', 'DRIFT' if score>=0.2 else 'OK')
