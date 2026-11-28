#!/usr/bin/env python3
"""One fresh CPU run, from raw file through frozen selection to final test."""
import os
# Explicit limits before numerical imports; avoid BLAS oversubscription in langid.
for variable in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[variable]='1'
import argparse
import hashlib
import importlib.metadata
import json
import platform
import warnings
from pathlib import Path
import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from steam_nlp.data import prepare
from steam_nlp.models import vectorizer,NBSVM
from steam_nlp.evaluate import metrics,errors

warnings.filterwarnings('error',category=ConvergenceWarning)

def save(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('results_new'))
    args=parser.parse_args()
    out=args.output
    if out.exists() and any(out.iterdir()):
        raise SystemExit('Use a new empty output directory to preserve previous results.')
    out.mkdir(parents=True,exist_ok=True)
    seed=2026
    config=dict(seed=seed,max_features=50000,min_df=2,nb_alpha=[0.1,0.5,1.0],
                lr_C=[0.1,1.0],nbsvm=dict(alpha=1.0,C=1.0,beta=0.25),
                language='langid top prediction en, unrestricted languages',
                split='StratifiedGroupKFold 10; test=0 validation=1 train=2..9',
                primary_metric='macro_f1',refit_train_validation=False,
                threshold='default (0 margin or 0.5 probability)',training_subsample=None)
    save(out/'config.json',config)
    env=dict(python=platform.python_version(),platform=platform.system(),
             numeric_threads=1,
             packages={p:importlib.metadata.version(p) for p in ['numpy','scipy','scikit-learn','pandas','langid','joblib','threadpoolctl']},
             input_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest())
    save(out/'environment.json',env)
    df,audit=prepare(args.data,out,seed)
    save(out/'data_audit.json',audit)
    train=df[df.split=='train']; val=df[df.split=='validation']
    y=train.label.to_numpy(); vy=val.label.to_numpy()
    candidates=[]; fitted={}; selected={}; dimensions={}
    # Nothing below examines test text or scores until selection.json is saved.
    majority=DummyClassifier(strategy='most_frequent').fit(np.zeros((len(y),1)),y)
    fitted['majority']=(None,majority)
    candidates.append(dict(model='majority',parameters={},**metrics(vy,majority.predict(np.zeros((len(vy),1))))))
    for name,ngram,kind in [('lr_unigram',(1,1),'lr'),('nb_unigram',(1,1),'nb'),
                             ('nb_unigram_bigram',(1,2),'nb'),('nbsvm',(1,2),'svm')]:
        vec=vectorizer(ngram,tfidf=kind=='lr')
        X=vec.fit_transform(train.text); V=vec.transform(val.text)
        dimensions[name]=dict(vocabulary=X.shape[1],train_nonzero=int(X.nnz),
                              sparse_train_bytes=int(X.data.nbytes+X.indices.nbytes+X.indptr.nbytes))
        best=-1
        grid=config['lr_C'] if kind=='lr' else config['nb_alpha'] if kind=='nb' else [1.0]
        for value in grid:
            if kind=='lr':
                params={'C':value}
                clf=LogisticRegression(C=value,solver='liblinear',max_iter=2000,random_state=seed)
            elif kind=='nb':
                params={'alpha':value}
                clf=MultinomialNB(alpha=value,fit_prior=True)
            else:
                params=config['nbsvm']; clf=NBSVM(**params,seed=seed)
            clf.fit(X,y)
            scores=metrics(vy,clf.predict(V))
            row=dict(model=name,parameters=params,**scores)
            candidates.append(row)
            if scores['macro_f1']>best:
                best=scores['macro_f1']; fitted[name]=(vec,clf); selected[name]=row
        print(name,'validation macro-F1',best,flush=True)
    selected['main_nb_variant']=max(['nb_unigram','nb_unigram_bigram'],key=lambda k:selected[k]['macro_f1'])
    save(out/'selection.json',selected); save(out/'validation_metrics.json',candidates)
    save(out/'feature_dimensions.json',dimensions)
    # Selection is now frozen. Evaluate BOTH predeclared NB variants to report the ablation.
    test=df[df.split=='test'].copy(); predictions={}; results={}
    for name,(vec,clf) in fitted.items():
        Xtest=vec.transform(test.text) if vec is not None else np.zeros((len(test),1))
        predictions[name]=clf.predict(Xtest)
        results[name]=metrics(test.label,predictions[name])
        obj=Pipeline([('features',vec),('classifier',clf)]) if vec is not None else clf
        with open(out/(name+'.joblib'),'wb') as stream:
            joblib.dump(obj,stream,compress=0)
        restored=joblib.load(out/(name+'.joblib'))
        reload_input=test.text if vec is not None else Xtest
        assert np.array_equal(restored.predict(reload_input),predictions[name]), name
    save(out/'test_metrics.json',results)
    prediction_rows=[]
    for i,row in enumerate(test.itertuples()):
        prediction_rows.append(dict(record_id=row.record_id,label=int(row.label),
                                    **{k:int(v[i]) for k,v in predictions.items()}))
    save(out/'test_predictions.json',prediction_rows)
    save(out/'error_slices.json',errors(test,predictions,out))
    print(json.dumps({k:{m:v[m] for m in ['macro_f1','accuracy']} for k,v in results.items()},indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
