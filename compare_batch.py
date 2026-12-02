"""Compare individual predictions with one batch request."""
import json, urllib.request, time
from data import make_data, FEATURES
X,_=make_data(50,seed=8); students=[dict(zip(FEATURES,[float(v) for v in row])) for row in X]
def post(path,payload):
    req=urllib.request.Request('http://localhost:8000'+path,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=30) as r: return json.loads(r.read())
start=time.perf_counter(); batch=post('/predict/batch',{'students':students}); print('batch ms:',round((time.perf_counter()-start)*1000,2),'count:',batch['count'])
