"""Run from the project directory with python test_dashboard.py."""
import unittest
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from src.dashboard_run import execute, summarize
from src.train import config


class Dashboard(unittest.TestCase):
    def test_paper_and_run(self):
        app = AppTest.from_file('dashboard.py',default_timeout=90).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value,'0.901')
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value,'0.740')
        next(b for b in app.button if b.label=='Back to paper').click().run()
        self.assertEqual(app.metric[0].value,'0.901')
        for key, model in zip(['A','B','C','E','E_fixed','D'],['SVM','MLP','CART','GNB','RF','AdaBoost']):
            app.selectbox[0].select(key).run()
            app.selectbox[2 if key in ('A','B') else 1].select(model).run()
            self.assertFalse(app.exception)

    def test_all_models(self):
        for key, name in zip(['A_beta','B_alpha1','C','D','E','E_fixed'],config()['models']):
            p,f,_ = execute(config(smoke=True),key,name)
            self.assertEqual(p.id.nunique(),51)
            self.assertEqual(len(summarize(p,.5)),10)
            self.assertTrue(p.score.between(0,1).all())
            self.assertTrue(len(f)>0)

    def test_reference_run(self):
        p,_,_ = execute(config(),'D','RF')
        old=pd.read_csv('example_results/predictions.csv')
        old=old[(old.experiment=='D') & (old.model=='RF')]
        np.testing.assert_allclose(p.sort_values('id').score,old.sort_values('id').score)


if __name__=='__main__':
    unittest.main(verbosity=2)
