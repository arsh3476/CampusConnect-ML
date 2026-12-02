"""CampusConnect toy placement prediction API. Synthetic data: not for real decisions."""
import json, os, threading, time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict
from data import FEATURES
MODELS_DIR=Path(__file__).parent/'models'
ACTIVE_VERSION=os.getenv('MODEL_VERSION','v1'); SHADOW_VERSION=os.getenv('SHADOW_VERSION','')
LOG_TARGET=os.getenv('PREDICTION_LOG','predictions.jsonl'); LOG_TO_STDOUT=LOG_TARGET.lower()=='stdout'; LOG_FILE=Path(LOG_TARGET)
DEFAULT_ORIGINS='http://localhost:5173,http://localhost:8080'
CORS_ORIGINS=[o.strip() for o in os.getenv('CORS_ORIGINS',DEFAULT_ORIGINS).split(',') if o.strip()]
state={}; log_lock=threading.Lock()
def load_model(version):
    if not version or '/' in version or chr(92) in version or version.startswith('.'): raise RuntimeError('Invalid model version')
    folder=MODELS_DIR/version
    if not folder.exists(): raise RuntimeError(f'Model folder not found: {folder}. Run python train.py first.')
    return joblib.load(folder/'model.joblib'), json.loads((folder/'meta.json').read_text())
@asynccontextmanager
async def lifespan(app: FastAPI):
    state['model'],state['meta']=load_model(ACTIVE_VERSION)
    if SHADOW_VERSION and SHADOW_VERSION!=ACTIVE_VERSION: state['shadow_model'],state['shadow_meta']=load_model(SHADOW_VERSION)
    yield
    state.clear()
app=FastAPI(title='CampusConnect Placement Predictor',version='1.0.0',lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=CORS_ORIGINS,allow_credentials=False,allow_methods=['GET','POST'],allow_headers=['Content-Type'])
class StudentFeatures(BaseModel):
    model_config=ConfigDict(extra='forbid')
    cgpa: float=Field(ge=0,le=10)
    internships: int=Field(ge=0,le=5)
    projects: int=Field(ge=0,le=12)
    coding_score: float=Field(ge=0,le=100)
class BatchRequest(BaseModel): students: list[StudentFeatures]=Field(min_length=1,max_length=500)
class Prediction(BaseModel): placed_probability: float; label: str; model_version: str
class BatchPrediction(BaseModel): model_version: str; count: int; predictions: list[Prediction]
def to_row(student): return [student.cgpa,student.internships,student.projects,student.coding_score]
def label_for(prob): return 'likely' if prob>=.5 else 'unlikely'
def score(rows):
    start=time.perf_counter(); probs=state['model'].predict_proba(rows)[:,1]; shadow=None
    if 'shadow_model' in state: shadow=state['shadow_model'].predict_proba(rows)[:,1]
    return probs,shadow,(time.perf_counter()-start)*1000
def log_predictions(rows,probs,shadow_probs,latency_ms):
    lines=[]
    for i,row in enumerate(rows):
        record={'time':datetime.now(timezone.utc).isoformat(),'inputs':dict(zip(FEATURES,[float(x) for x in row])),'probability':round(float(probs[i]),4),'model_version':state['meta']['version'],'latency_ms':round(latency_ms,2)}
        if shadow_probs is not None: record['shadow']={'version':state['shadow_meta']['version'],'probability':round(float(shadow_probs[i]),4)}
        lines.append(json.dumps(record))
    with log_lock:
        if LOG_TO_STDOUT: print('\n'.join(lines),flush=True)
        else:
            LOG_FILE.parent.mkdir(parents=True,exist_ok=True)
            with LOG_FILE.open('a',encoding='utf-8') as f: f.write('\n'.join(lines)+'\n')
@app.get('/health')
def health(): return {'status':'ok','model_version':state['meta']['version']}
@app.get('/model-info')
def model_info():
    info={k:v for k,v in state['meta'].items() if k!='baseline'}; info['shadow_version']=state.get('shadow_meta',{}).get('version'); return info
@app.post('/predict',response_model=Prediction)
def predict(student:StudentFeatures):
    rows=[to_row(student)]; probs,shadow,latency=score(rows); log_predictions(rows,probs,shadow,latency); p=float(probs[0])
    return Prediction(placed_probability=round(p,4),label=label_for(p),model_version=state['meta']['version'])
@app.post('/predict/batch',response_model=BatchPrediction)
def predict_batch(request:BatchRequest):
    rows=[to_row(s) for s in request.students]; probs,shadow,latency=score(rows); log_predictions(rows,probs,shadow,latency); version=state['meta']['version']
    return BatchPrediction(model_version=version,count=len(rows),predictions=[Prediction(placed_probability=round(float(p),4),label=label_for(float(p)),model_version=version) for p in probs])
