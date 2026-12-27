"""Run synthetic ten-fold experiments. One resumable checkpoint per fold."""
import argparse
import hashlib
import json
import logging
import platform
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from .dataset import generate, assemble
from .model import select, scale, mapping, project, fit_models, scores


def config(path='config.yaml', smoke=False):
    cfg = yaml.safe_load(Path(path).read_text())
    if smoke:
        cfg['selection']['trees'] = 8
        cfg['models']['RF']['n_estimators'] = 8
        cfg['models']['AdaBoost']['n_estimators'] = 5
        cfg['models']['MLP']['max_iter'] = 30
    return cfg


def fit_fold(X, y, cfg, seed, sweep=False):
    scaler, masks, ranks, flags = select(X, y, cfg, seed)
    a = scale(X, scaler)
    fits = {}
    for key, ix in masks.items():
        mapper = mapping(a[:, ix], cfg)
        if mapper is None:
            flags[key] = 'prior'
        z = project(mapper, a[:, ix])
        fits[key] = (mapper, fit_models(z, y, cfg, seed, sweep))
    return dict(scaler=scaler, masks=masks, ranks=ranks, flags=flags, fits=fits)


def predict(state, X, y, fold):
    a = scale(X, state['scaler'])
    for key, (mapper, models) in state['fits'].items():
        z = project(mapper, a[:, state['masks'][key]])
        if not np.isfinite(z).all():
            raise ValueError('Nonfinite KPCA')
        for name, model in models.items():
            score, prob = scores(model, z)
            for uid, actual, s, p in zip(X.index, y, score, prob):
                yield (fold, uid, key, name, actual, s, p)


@threadpool_limits.wrap(limits=1)
def run(cfg, root, resume=False, sweep=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    ck = root/'checkpoints'
    ck.mkdir(exist_ok=True)
    X, y, end = assemble(*generate(cfg))
    d = cfg['data']
    assert X.shape == (sum(d['counts']), 1156+int(d['total_change'])+2*int(not d['average_cordance']))
    splits = list(StratifiedKFold(cfg['folds'], shuffle=True,
                  random_state=cfg['seed']).split(X, y))
    source = Path(__file__).parent
    manifest = dict(origin='SYNTHETIC', config=cfg, sweep=sweep,
                    python=platform.python_version(), sklearn=sklearn.__version__,
                    input_hash=joblib.hash((X, y, end)),
                    code_hash=hashlib.sha256(b''.join((source/f).read_bytes() for f in
                              ['dataset.py','model.py','train.py'])).hexdigest(),
                    test_ids=[X.index[test].tolist() for _, test in splits])
    meta = root/'manifest.json'
    if meta.exists() and (not resume or json.loads(meta.read_text()) != manifest):
        raise ValueError('Use a fresh --out folder or --resume with identical settings')
    meta.write_text(json.dumps(manifest, indent=2))
    X.to_csv(root/'synthetic_predictors.csv')
    pd.concat([y, end], axis=1).to_csv(root/'synthetic_outcomes.csv')
    rows, features, diagnostics = [], [], []
    for fold, (train, test) in enumerate(splits):
        path = ck/f'fold_{fold}.joblib'
        if resume and path.exists():
            state = joblib.load(path)
            if state['signature'] != joblib.hash(manifest):
                raise ValueError('Incompatible checkpoint')
        else:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                state = fit_fold(X.iloc[train], y.iloc[train].to_numpy(), cfg,
                                 cfg['seed']+100+fold, sweep)
            state['warnings'] = [str(w.message) for w in caught]
            state['signature'] = joblib.hash(manifest)
            tmp = path.with_suffix('.tmp')
            joblib.dump(state, tmp, compress=1)
            tmp.replace(path)
        rows.extend(predict(state, X.iloc[test], y.iloc[test], fold))
        for key, ix in state['masks'].items():
            selected = X.columns[ix]
            for col, imp in state['ranks'].get(key, dict.fromkeys(selected, np.nan)).items():
                features.append((fold, key, col, imp, col in selected))
            mapper = state['fits'][key][0]
            diagnostics.append((fold,key,len(ix),len(mapper.eigenvalues_) if mapper else 0,
                                state['flags'].get(key,'')))
        (root/f'warnings_{fold}.txt').write_text('\n'.join(state['warnings']))
        logging.info('Synthetic fold %d/%d complete, %d warnings', fold+1, len(splits),
                     len(state['warnings']))
    for filename, data, cols in [
        ('predictions', rows, 'fold id experiment model y score probability'),
        ('features', features, 'fold experiment feature importance selected'),
        ('dimensions', diagnostics, 'fold experiment width components fallback')]:
        df = pd.DataFrame(data, columns=cols.split())
        df.insert(0,'origin','SYNTHETIC')
        df.to_csv(root/(filename+'.csv'), index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--out', default='runs/full')
    for flag in ['smoke','resume','sweep']:
        parser.add_argument('--'+flag, action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    run(config(args.config, args.smoke), args.out, args.resume, args.sweep)
