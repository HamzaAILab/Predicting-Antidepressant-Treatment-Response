"""Optional checks of a completed default run, executed from the project root."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import joblib

root = Path(sys.argv[1] if len(sys.argv)>1 else 'runs/full')
pred = pd.read_csv(root/'predictions.csv')
truth = pd.read_csv(root/'synthetic_outcomes.csv', index_col='id')
assert len(pred) == 4284 and pred.score.between(0,1).all()
assert (truth.loc[pred.id,'y'].values == pred.y.values).all()
assert pred.groupby(['experiment','model']).id.nunique().eq(51).all()
assert pred.groupby('id').fold.nunique().eq(1).all()
assert len(pd.read_csv(root/'fold_metrics.csv')) == 980
print('Verified 4,284 predictions across 84 configurations and 51 synthetic IDs.')
print('All ground-truth labels in the prediction file match the outcome file.')
if (root/'checkpoints').exists():
    rows = []
    for fold in range(10):
        state = joblib.load(root/'checkpoints'/f'fold_{fold}.joblib')
        for name, (_,models) in state['fits'].items():
            m = models['MLP']
            rows.append(dict(fold=fold, experiment=name, epochs=m.n_iter_,
                             last_loss=m.loss_, reached_cap=m.n_iter_==m.max_iter))
    t = pd.DataFrame(rows)
    t.to_csv('verification/mlp_iterations.csv',index=False)
    print('MLP fits reaching iteration limit:',t.reached_cap.sum(),'of',len(t))
    print('Total convergence warnings:',sum(f.read_text().count('Maximum iterations') for f in root.glob('warnings*')))
print('Fallback flags:',pd.read_csv(root/'dimensions.csv').fallback.count())
