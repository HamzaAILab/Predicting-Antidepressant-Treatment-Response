"""Rebuild synthetic Tables 1–7 and Figures 1–2 from held-out scores."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, auc
from .dataset import PANEL


def metrics(y, s, threshold=0.5):
    """V1–V2, p. 6. Responders are the positive class."""
    tn, fp, fn, tp = confusion_matrix(y, np.asarray(s)>threshold, labels=[0,1]).ravel()
    def ratio(a, b):
        return a/b if b else np.nan
    f1 = ratio(2*tp, 2*tp+fp+fn)
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, sensitivity=ratio(tp,tp+fn),
                specificity=ratio(tn,tn+fp), ppv=ratio(tp,tp+fp), npv=ratio(tn,tn+fn),
                accuracy=(tn+tp)/len(y), f1=f1, macro_f1=(f1+ratio(2*tn,2*tn+fp+fn))/2,
                auc=roc_auc_score(y,s))


def plot_roc(df, key, root, points):
    grid = np.linspace(0,1,points)
    fig, ax = plt.subplots(figsize=(8.5,5.4), layout='constrained')
    curves, areas = [], []
    for fold, d in df.groupby('fold'):
        x, y, _ = roc_curve(d.y,d.score)
        areas.append(auc(x,y))
        ax.plot(x,y,alpha=.45,lw=1.1,label=f'Fold {fold+1:02}    {areas[-1]:.2f}')
        curve = np.interp(grid,x,y)
        curve[0] = 0
        curves.append(curve)
    mean, sd = np.mean(curves,axis=0), np.std(curves,axis=0)
    ax.fill_between(grid,np.maximum(0,mean-sd),np.minimum(1,mean+sd),color='#bfd5ea',alpha=.5,label='±1 SD')
    ax.plot([0,1],[0,1],'--',color='#b14e38',label='Chance')
    ax.plot(grid,mean,color='#123b68',lw=2.6,label='Mean ROC')
    ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02),xlabel='False positive rate',ylabel='True positive rate')
    title = {'D':'Combined features','E':'Adaptive selection','E_fixed':'Fixed Table 6 panel'}[key]
    ax.set_title(f'{key}  /  {title}  •  Random forest\nSynthetic data  |  Fold AUC {np.mean(areas):.3f} ± {np.std(areas):.3f}',
                 loc='left',pad=12)
    ax.legend(bbox_to_anchor=(1.02,1),loc='upper left',title='ROC      AUC',frameon=False)
    filename = {'D':'figure1','E':'figure2','E_fixed':'fixed_panel'}[key]
    fig.savefig(root/(filename+'.png'),dpi=180)
    plt.close(fig)
    return auc(grid,mean)


def evaluate(root):
    root = Path(root)
    cfg = json.loads((root/'manifest.json').read_text())['config']
    p = pd.read_csv(root/'predictions.csv')
    x = pd.read_csv(root/'synthetic_predictors.csv',index_col='id')
    out = pd.read_csv(root/'synthetic_outcomes.csv',index_col='id')
    def save(df, name):
        df = df.copy()
        df.insert(0,'origin','SYNTHETIC')
        df.to_csv(root/(name+'.csv'), index=False,float_format='%.8g')
    summary = []
    for label, sub in [('all',out),('responders',out[out.y==1]),('nonresponders',out[out.y==0])]:
        a = x.loc[sub.index]
        bl = a.madrs_bl_total
        variables = dict(age=a.age,baseline=bl,week1=a.madrs_w1_total,week12=sub.madrs_w12_total,
                         change1=100*(a.madrs_w1_total/bl-1),change12=100*(sub.madrs_w12_total/bl-1))
        for name, vals in variables.items():
            summary.append(dict(group=label,n=len(a),male=a.male.sum(),measure=name,mean=vals.mean(),sd=vals.std()))
    save(pd.DataFrame(summary),'table1')
    by_fold, pooled, means = [], [], []
    for (exp, model), group in p.groupby(['experiment','model']):
        if set(group.id)!=set(x.index) or group.id.duplicated().any():
            raise ValueError('Incomplete or repeated predictions')
        for score in (['score','probability'] if model.startswith('RF') else ['score']):
            tag = dict(experiment=exp, model=model, scoring=score)
            pooled.append({**tag,**metrics(group.y,group[score],cfg['threshold'])})
            records = []
            for fold, d in group.groupby('fold'):
                rec = metrics(d.y,d[score],cfg['threshold'])
                records.append(rec)
                by_fold.append(dict(**tag,fold=fold,**rec))
            m = pd.DataFrame(records)
            means.append({**tag, **m.mean().to_dict(), 'auc_sd':m.auc.std(ddof=0),
                          **{k+'_valid':int(v) for k,v in m.count().items()}})
    means = pd.DataFrame(means)
    save(means,'means')
    save(pd.DataFrame(by_fold),'fold_metrics')
    save(pd.DataFrame(pooled),'pooled')
    primary = means[means.scoring=='score']
    for num, key in [(2,'A'),(3,'B'),(4,'C'),(5,'D'),(7,'E'),('E_fixed','E_fixed')]:
        order = [key+'_'+band for band in ['alpha1','alpha2','beta','delta','theta']] if key in ('A','B') else [key]
        t = primary.pivot(index='experiment',columns='model',values='f1').loc[order,list(cfg['models'])]
        rf = primary[primary.model=='RF'].set_index('experiment')
        t['RF_AUC'] = rf.auc
        t['RF_AUC_SD'] = rf.auc_sd
        save(t.reset_index(),'table'+str(num))
    f = pd.read_csv(root/'features.csv')
    e = f[f.experiment=='E'].groupby('feature').agg(eligible=('fold','size'),
                       selected=('selected','sum'),importance_sum=('importance','sum'))
    e['mean_importance'] = e.importance_sum/cfg['folds']
    e['frequency'] = e.selected/cfg['folds']
    e['published_rank'] = pd.Series(dict(zip(PANEL,range(1,13))))
    e = e.sort_values('mean_importance',ascending=False)
    save(e.reset_index(),'ranking_all')
    save(e[e.selected>0].head(12).reset_index(),'table6')
    areas = []
    for key in ['D','E','E_fixed']:
        area = plot_roc(p[(p.model=='RF') & (p.experiment==key)],key,root,cfg['roc_points'])
        areas.append(dict(experiment=key,area_under_mean_curve=area))
    save(pd.DataFrame(areas),'mean_roc_areas')
    return primary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='runs/full')
    print(evaluate(parser.parse_args().out).query("model == 'RF'")[['experiment','f1','auc','auc_sd']])
