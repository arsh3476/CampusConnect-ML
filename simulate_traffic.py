"""Send a small synthetic traffic sample to the local predictor."""
import json, urllib.request
from data import make_data, FEATURES
X,_=make_data(100,seed=99)
for row in X:
    body=json.dumps(dict(zip(FEATURES,[float(v) for v in row]))).encode()
    req=urllib.request.Request('http://localhost:8000/predict',data=body,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=10) as res: print(res.read().decode())
