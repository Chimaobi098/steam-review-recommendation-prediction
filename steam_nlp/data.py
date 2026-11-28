"""Safe loading, fixed cleaning, language filtering, and user-disjoint splits."""
import ast
import hashlib
import re
import unicodedata
from collections import Counter

TOKEN = re.compile(r"(?u)\b\w+(?:'\w+)*\b")

def normalize(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text).replace('’', "'").lower()).strip()

def tokenize(text):
    return TOKEN.findall(text)

def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def prepare(path, output, seed=2026):
    # Frozen-split consumers only need the shared text and hash functions above.
    import numpy as np
    import pandas as pd
    from langid.langid import LanguageIdentifier, model
    from sklearn.model_selection import StratifiedGroupKFold

    records = []; user_records = 0; invalid = 0
    with open(path, encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            # literal_eval parses Python literals without executing code.
            item = ast.literal_eval(line)
            if not isinstance(item, dict) or not isinstance(item.get('reviews'), list):
                raise ValueError(f'Invalid user record at line {line_no}')
            user_records += 1
            for j, r in enumerate(item['reviews']):
                if (not isinstance(item.get('user_id'), str) or not item['user_id']
                    or not isinstance(r.get('review'), str) or type(r.get('recommend')) is not bool):
                    invalid += 1; continue
                text = normalize(r['review'])
                records.append(dict(record_id=f'{line_no}:{j}', user=digest(item['user_id']),
                                    text=text, label=int(r['recommend'])))
    df = pd.DataFrame(records)
    g = df.groupby('text').label
    audit = dict(user_records=user_records, raw_reviews=len(df)+invalid, invalid_records=invalid,
                 valid_labels={str(k):int(v) for k,v in df.label.value_counts().items()},
                 empty_reviews=int(df.text.eq('').sum()),
                 normalized_unique_texts=int(df.text.nunique()),
                 normalized_duplicate_groups=int((g.size()>1).sum()),
                 normalized_duplicate_excess=int(len(df)-df.text.nunique()),
                 normalized_conflicting_groups=int((g.nunique()>1).sum()))
    df = df[df.text.ne('')].copy()
    # Same equivalence relation as the model tokenizer, including apostrophes and digits.
    df['key'] = df.text.map(lambda x: ' '.join(tokenize(x)))
    audit['no_tokens_removed'] = int(df.key.eq('').sum())
    df = df[df.key.ne('')].copy()
    conflicts = df.groupby('key').label.nunique()
    bad = set(conflicts[conflicts>1].index)
    audit['token_conflicting_groups'] = len(bad)
    audit['conflicting_records_removed'] = int(df.key.isin(bad).sum())
    df = df[~df.key.isin(bad)].copy()
    n = len(df)
    # Stable file order defines the surviving review and its author; do not relabel.
    df = df.drop_duplicates('key', keep='first').copy()
    audit['duplicate_records_removed'] = n-len(df)
    identifier = LanguageIdentifier.from_modelstring(model, norm_probs=True)
    detected = []
    for n, text in enumerate(df.text, 1):
        detected.append(identifier.classify(text))
        if n % 10000 == 0: print(f'Language detection: {n}/{len(df)}', flush=True)
    df['language'] = [x[0] for x in detected]
    df['language_score'] = [float(x[1]) for x in detected]
    audit['language_counts'] = dict(Counter(df.language))
    # Predeclared top-language rule, all 97 languages. No calibrated confidence claim.
    samples = []
    for keep in [True, False]:
        part = df[df.language.eq('en') == keep]
        samples.append(part.sample(min(20,len(part)),random_state=seed))
    pd.concat(samples)[['record_id','text','language','language_score']].to_json(
        output/'language_audit_sample.jsonl', orient='records',lines=True,force_ascii=False)
    audit['language_removed'] = int(df.language.ne('en').sum())
    df = df[df.language.eq('en')].copy().reset_index(drop=True)
    df['text_hash'] = df.key.map(digest)
    # Fold 0=test, fold 1=validation, folds 2..9=train. Never choose folds by model scores.
    folds = np.empty(len(df),dtype=int)
    splitter = StratifiedGroupKFold(n_splits=10,shuffle=True,random_state=seed)
    for fold, (_,idx) in enumerate(splitter.split(df.text,df.label,df.user)):
        folds[idx] = fold
    df['split'] = np.where(folds==0,'test',np.where(folds==1,'validation','train'))
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        for col in ['user','text_hash']:
            assert set(df.loc[df.split==a,col]).isdisjoint(df.loc[df.split==b,col]), (a,b,col)
    audit['retained_reviews'] = len(df)
    audit['splits'] = {s:dict(reviews=len(d),users=int(d.user.nunique()),
                          not_recommended=int((d.label==0).sum()),recommended=int(d.label.sum()),
                          recommended_fraction=float(d.label.mean())) for s,d in df.groupby('split')}
    df[['record_id','user','text_hash','label','split']].to_json(output/'split_manifest.jsonl',orient='records',lines=True)
    return df, audit
