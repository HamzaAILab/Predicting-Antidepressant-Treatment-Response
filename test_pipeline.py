"""End-to-end synthetic smoke and integrity checks. Run with python test_pipeline.py."""
import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.dataset import generate, assemble, response, PANEL
from src.model import select, scale
from src.train import config, run
from src.evaluate import evaluate, metrics


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.cfg = config(smoke=True)
        self.tables, self.end = generate(self.cfg)
        self.X, self.y, _ = assemble(self.tables, self.end)

    def test_inputs(self):
        self.assertEqual(self.X.shape, (51,1157))
        self.assertEqual(self.y.sum(),27)
        self.assertEqual(self.X[PANEL].shape,(51,12))
        self.assertFalse(any('w12' in name for name in self.X))
        pd.testing.assert_frame_equal(self.X,assemble(*generate(self.cfg))[0])
        self.assertEqual(response(np.array([30,30]),np.array([15,16])).tolist(),[1,0])
        self.tables['scalp'].iloc[:2,0] = np.nan
        self.assertEqual(len(assemble(self.tables,self.end)[0]),49)
        self.cfg['data'].update(total_change=False,average_cordance=False)
        self.assertEqual(assemble(*generate(self.cfg))[0].shape,(51,1158))

    def test_fold_isolation(self):
        def fit(x):
            return select(x.iloc[6:], self.y.iloc[6:], self.cfg, 7)
        before = fit(self.X)
        changed = self.X.copy()
        changed.iloc[:6,:] = 999
        after = fit(changed)
        np.testing.assert_equal(before[0].data_max_,after[0].data_max_)
        self.assertEqual(before[2],after[2])
        self.assertTrue(np.isfinite(scale(changed,after[0])).all())

    def test_metrics(self):
        result = metrics([1,1,0,0,0],[.9,.5,.7,.8,.1])
        self.assertEqual([result[k] for k in ['tp','fn','fp','tn']],[1,1,2,1])
        self.assertAlmostEqual(result['f1'],.4)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run(self.cfg,root)
            result = evaluate(root)
            self.assertEqual(len(result),84)
            p = pd.read_csv(root/'predictions.csv')
            self.assertEqual(len(p),51*84)
            self.assertTrue(p.score.between(0,1).all())
            self.assertEqual(p.groupby('id').fold.nunique().max(),1)
            self.assertEqual(p.fold.nunique(),10)
            for i in range(10):
                state = joblib.load(root/f'checkpoints/fold_{i}.joblib')
                train = self.X.drop(p[p.fold==i].id.unique())
                np.testing.assert_allclose(state['scaler'].data_max_,train.max())
                self.assertEqual(len(state['masks']['E_fixed']),12)
            for name in ['figure1','figure2','fixed_panel']:
                self.assertGreater((root/(name+'.png')).stat().st_size,1000)
            for n in range(1,8):
                self.assertTrue((root/f'table{n}.csv').is_file())
            run(self.cfg,root,resume=True)
            pd.testing.assert_frame_equal(p,pd.read_csv(root/'predictions.csv'))
            self.cfg['seed'] += 1
            with self.assertRaises(ValueError):
                run(self.cfg,root,resume=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
