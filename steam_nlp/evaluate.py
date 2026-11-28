"""Metrics and deterministic qualitative-review candidates (not gold categories)."""
import re
import numpy as np
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,f1_score

def metrics(y,p):
    return dict(macro_f1=float(f1_score(y,p,average='macro',zero_division=0)),
                accuracy=float(accuracy_score(y,p)),
                per_class=classification_report(y,p,labels=[0,1],target_names=['not_recommended','recommended'],output_dict=True,zero_division=0),
                confusion_matrix=confusion_matrix(y,p,labels=[0,1]).tolist())

PATTERNS={
    'negation':r"\b(?:not|never|no|\w+n't)\b",
    'contrast_mixed_candidate':r'\b(?:but|however|although|though|yet)\b',
    'gaming_slang':r'\b(?:noob|nerf|buff|op|grind|grinding|p2w|gg|ez|fps|lag|laggy|rekt)\b',
}

def errors(test,predictions,out):
    records=[]; slices={}
    for name,pred in predictions.items():
        wrong=np.asarray(pred)!=test.label.to_numpy()
        slices[name]={}
        for category,pattern in PATTERNS.items():
            match=test.text.str.contains(pattern,regex=True).to_numpy()
            slices[name][category]=dict(reviews=int(match.sum()),errors=int((wrong & match).sum()),
                                       error_rate=float(wrong[match].mean()) if match.any() else None)
            for i in np.flatnonzero(wrong & match)[:5]:
                row=test.iloc[i]
                records.append(dict(model=name,category=category,record_id=row.record_id,
                                    text=row.text,label=int(row.label),prediction=int(pred[i])))
    import json
    with open(out/'error_candidates.jsonl','w') as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    return slices
