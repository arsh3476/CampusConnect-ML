"""Compare champion and shadow predictions from the JSONL prediction log."""
import json, os
from pathlib import Path
p=Path(os.getenv('PREDICTION_LOG','predictions.jsonl'))
if not p.exists(): raise SystemExit('No prediction log yet; send requests with SHADOW_VERSION set.')
rows=[json.loads(line) for line in p.read_text().splitlines() if line.strip()]
paired=[r for r in rows if 'shadow' in r]
if not paired: raise SystemExit('No shadow predictions in the log.')
print('paired predictions:',len(paired))
print('mean absolute probability difference:',sum(abs(r['probability']-r['shadow']['probability']) for r in paired)/len(paired))
