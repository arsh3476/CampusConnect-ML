import json, os, tempfile
from pathlib import Path
TEST_LOG=Path(tempfile.gettempdir())/'campusconnect_test_predictions.jsonl'
os.environ['PREDICTION_LOG']=str(TEST_LOG)
from fastapi.testclient import TestClient
from main import MODELS_DIR, app
GOOD={'cgpa':8.2,'internships':2,'projects':4,'coding_score':75}
STRONG={'cgpa':9.5,'internships':3,'projects':6,'coding_score':90}
WEAK={'cgpa':5.0,'internships':0,'projects':0,'coding_score':20}
def test_api_contract_and_prediction():
    with TestClient(app) as c:
        assert c.get('/health').json()['status']=='ok'
        assert c.get('/model-info').json()['version'] in ('v1','v2')
        r=c.post('/predict',json=GOOD); assert r.status_code==200
        assert 0<=r.json()['placed_probability']<=1
        assert r.json()['label'] in ('likely','unlikely')
def test_validation_and_behaviour():
    with TestClient(app) as c:
        assert c.post('/predict',json={**GOOD,'cgpa':15}).status_code==422
        assert c.post('/predict',json={k:v for k,v in GOOD.items() if k!='projects'}).status_code==422
        assert c.post('/predict',json={**GOOD,'cgpa':'high'}).status_code==422
        assert c.post('/predict',json=STRONG).json()['placed_probability']>c.post('/predict',json=WEAK).json()['placed_probability']
def test_batch_and_logging():
    with TestClient(app) as c:
        r=c.post('/predict/batch',json={'students':[STRONG,WEAK]}); assert r.status_code==200 and r.json()['count']==2
        assert c.post('/predict/batch',json={'students':[]}).status_code==422
        c.post('/predict',json=GOOD)
        lines=TEST_LOG.read_text().splitlines(); assert json.loads(lines[-1])['inputs']['cgpa']==GOOD['cgpa']
def test_quality_gate():
    for version in ('v1','v2'):
        meta=json.loads((MODELS_DIR/version/'meta.json').read_text()); assert meta['metrics']['roc_auc']>=0.7
