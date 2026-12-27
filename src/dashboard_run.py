"""Evaluate one selected experiment using the same estimators and folds as train.py."""
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from .dataset import generate, assemble
from .model import select, scale, mapping, project, scores, classifiers
from .evaluate import metrics
from sklearn.dummy import DummyClassifier


@threadpool_limits.wrap(limits=1)
def execute(cfg, key, name, progress=lambda n: None):
    X, y, _ = assemble(*generate(cfg))
    splits = StratifiedKFold(cfg['folds'], shuffle=True, random_state=cfg['seed'])
    rows, features, messages = [], [], []
    for fold, (tr, te) in enumerate(splits.split(X,y)):
        seed = cfg['seed']+100+fold
        train = X.iloc[tr]
        target = y.iloc[tr].to_numpy()
        scaler, masks, ranks, flags = select(train, target, cfg, seed)
        ix = masks[key]
        a = scale(train,scaler)[:,ix]
        mapper = mapping(a,cfg)
        z = project(mapper,a)
        model = classifiers(cfg,seed)[name] if mapper is not None else DummyClassifier(strategy='prior')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.fit(z,target)
        messages.extend(f'Fold {fold+1} • {w.message}' for w in caught)
        if flags:
            messages.append(f'Fold {fold+1} • Selection fallbacks across ABTs {flags}')
        s, p = scores(model,project(mapper,scale(X.iloc[te],scaler)[:,ix]))
        rows.extend(zip([fold]*len(te),X.index[te],y.iloc[te],s,p))
        for col in X.columns[ix]:
            features.append((fold,col,ranks.get(key,{}).get(col,np.nan)))
        progress((fold+1)/cfg['folds'])
    pred = pd.DataFrame(rows,columns=['fold','id','y','score','probability'])
    feat = pd.DataFrame(features,columns=['fold','feature','importance'])
    return pred, feat, messages


def summarize(pred, threshold):
    return pd.DataFrame([dict(fold=i,**metrics(g.y,g.score,threshold))
                         for i,g in pred.groupby('fold')])
