"""Compare two full runs without requiring machine-dependent timing equality."""
import argparse
import json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('reference',type=Path);p.add_argument('rerun',type=Path)
a=p.parse_args()
for name in ['config.json','data_audit.json','split_manifest.jsonl','test_predictions.json',
             'test_metrics.json','language_audit_sample.jsonl','feature_dimensions.json']:
    assert (a.reference/name).read_bytes()==(a.rerun/name).read_bytes(),name
for name in ['selection.json','validation_metrics.json']:
    x=json.loads((a.reference/name).read_text());y=json.loads((a.rerun/name).read_text())
    def strip(v):
        if isinstance(v,dict):return {k:strip(w) for k,w in v.items() if k!='fit_validation_seconds'}
        if isinstance(v,list):return [strip(w) for w in v]
        return v
    assert strip(x)==strip(y),name
print('PASS: cleaning, splits, language sample, feature dimensions, selected settings, validation/test metrics and all test predictions match exactly.')
