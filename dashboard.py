"""Local Streamlit explorer for the Jaworska et al. reconstruction."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import json
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.metrics import roc_curve
from src.dashboard_run import execute, summarize
from src.evaluate import metrics
from src.train import config

st.set_page_config(page_title='EEG Response · Hamza AI Lab',layout='wide')
ROOT = Path(__file__).resolve().parent
ref = ROOT/'reference_results'
paper = pd.read_csv(ref/'published_metrics.csv').set_index('experiment')
ops = pd.read_csv(ref/'published_operating_points.csv').set_index('experiment')
panel = pd.read_csv(ref/'published_panel.csv')
cfg = config(ROOT/'config.yaml')
names = {'A':'Source EEG','B':'Scalp EEG','C':'Clinical','D':'Combined features',
         'E':'Selected features','E_fixed':'Fixed 12 features'}
models = list(cfg['models'])
teal, navy, muted = '#008678','#173D61','#B2C9D9'
st.markdown("""<style>
.block-container{padding-top:2.3rem;padding-bottom:2rem;max-width:1500px}
header[data-testid="stHeader"]{background:transparent;height:2rem}
[data-testid="stSidebar"]>div:first-child{padding-top:0}
[data-testid="stSidebarUserContent"]{padding-top:2.2rem}
h1{font-size:2.05rem!important;letter-spacing:-.06rem}
[data-testid="stMetric"]{border:1px solid #dbe6ec;padding:13px 16px;border-radius:14px;background:#f8fbfc}
[data-testid="stMetricValue"]{font-weight:650;color:#123958;font-size:1.8rem}
.kicker{font-size:11px;font-weight:750;letter-spacing:1.6px;color:#00786f}
.brand{font-weight:800;font-size:21px;letter-spacing:-.6px;color:#153550}
</style>""",unsafe_allow_html=True)
with st.sidebar:
    st.markdown('<div class="brand">HAMZA <span style="color:#008678">AI LAB</span></div>',unsafe_allow_html=True)
    st.caption('EEG  /  RESPONSE PREDICTION')
    exp = st.selectbox('Experiment',list(names),index=3,format_func=lambda k:k+' · '+names[k])
    key = exp
    if exp in ['A','B']:
        key += '_'+st.selectbox('Frequency band',['alpha1','alpha2','beta','delta','theta'],index=1)
    model = st.selectbox('Classifier',models,format_func=lambda m:dict(RF='Random Forest',GNB='Gaussian Naïve Bayes').get(m,m))
    run = st.button('Run',type='primary',use_container_width=True)
    st.caption('Run trains on synthetic data using ten folds.')
    with st.expander('Model settings',expanded=True):
        p = cfg['models'][model]
        def adjust(k,label,low,high,step):
            p[k] = st.number_input(label,low,high,p[k],step,key=model+k)
        if model in ['RF','AdaBoost']:
            adjust('n_estimators','Trees',1,500,1)
        if model in ['RF','CART']:
            adjust('max_depth','Maximum depth',1,50,1)
        if model=='AdaBoost':
            adjust('learning_rate','Learning rate',0.01,2.,0.05)
        if model=='SVM':
            adjust('C','Regularization C',0.01,100.,0.1)
            p['kernel']=st.selectbox('Kernel',['rbf','linear','poly'])
        if model=='MLP':
            p['hidden_layer_sizes']=[st.number_input('Hidden units',1,256,p['hidden_layer_sizes'][0])]
            adjust('max_iter','Maximum epochs',10,5000,10)
            adjust('learning_rate_init','Learning rate',0.0001,0.1,0.0001)
        if model=='GNB':
            p['var_smoothing']=10.**st.slider('Log10 variance smoothing',-12,-2,-9)
        cfg['kpca']['components']=st.number_input('KPCA components',1,44,cfg['kpca']['components'])
    with st.expander('Selection and simulation'):
        cfg['seed']=st.number_input('Random seed',0,1000000,cfg['seed'])
        cfg['data']['signal']=st.slider('Synthetic signal',0.,1.5,cfg['data']['signal'],0.05)
        cfg['selection']['trees']=st.number_input('Extra Trees',5,500,cfg['selection']['trees'])
        for k in (['A','B','C','E'] if exp=='E' else ['A','B','C'] if exp=='D' else [] if exp=='E_fixed' else [exp]):
            th=cfg['selection']['thresholds']
            th[k]=st.number_input(k+' importance cutoff',0.,0.1,th[k],0.001,format='%.3f')
    st.page_link('https://doi.org/10.3389/fpsyt.2018.00768', label='Read the article')
signature = json.dumps([cfg,key,model],sort_keys=True)
if run:
    bar=st.progress(0.,text='Training on synthetic data…')
    result=execute(cfg,key,model,bar.progress)
    st.session_state.result=(signature,result)
    bar.empty()
if st.session_state.get('result',[None])[0]==signature:
    pred,feat,warns=st.session_state.result[1]
    live=True
else:
    live=False
row=paper.loc[key] if key in paper.index else None
st.markdown('<div class="kicker">BIOMEDICAL MACHINE LEARNING &nbsp; / &nbsp; '+('SYNTHETIC RUN' if live else 'PUBLISHED RESULTS' if row is not None else 'PREDEFINED PANEL')+'</div>',unsafe_allow_html=True)
st.title('Antidepressant response prediction')
st.caption(f'{key} · {names[exp]}   /   {model}   /   51 participants   /   27 responders   /   Week 12 outcome')
if not live and 'result' in st.session_state:
    st.info('The controls differ from your last run. Click Run to evaluate these settings.')
if live and st.button('Back to paper' if row is not None else 'Back to panel'):
    del st.session_state.result
    st.rerun()
charts={}
def show(fig,title,tag,height=310):
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    st.markdown('**'+title+'**')
    fig.update_layout(height=height,margin=dict(l=50,r=28,t=20,b=55),plot_bgcolor='white',
                      font=dict(color=navy),hovermode='closest')
    st.plotly_chart(fig,use_container_width=True,theme=None,key=tag,
                    config={'displaylogo':False,'toImageButtonOptions':{'filename':tag,'scale':2}})
    charts[tag]=fig

def cards(items):
    for c,(label,value) in zip(st.columns(len(items)),items):
        c.metric(label,value)

def bars(series,title,tag,height=310):
    v=series.sort_values()
    fig=go.Figure(go.Bar(x=v.values,y=v.index,orientation='h',marker_color=teal,
                         texttemplate='%{x:.3f}',textposition='auto'))
    fig.update_xaxes(rangemode='tozero',gridcolor='#eaf0f4')
    show(fig,title,tag,height)

if not live:
    if row is not None:
        cards([(model+' F1',f'{row[model]:.3f}'),('RF AUC',f'{row.RF_AUC:.2f}'),
               ('RF AUC SD',f'{row.RF_AUC_SD:.2f}'),('RF accuracy',f'{ops.loc[key,"accuracy"]:.0%}' if key in ops.index else '—')])
        st.caption('Published values from Tables 2–5 and 7. AUC and operating points are reported for Random Forest only. Controls apply to the next synthetic run.')
        a,b=st.columns(2)
        with a:
            fig=go.Figure(go.Bar(x=models,y=row[models],marker_color=[teal if k==model else muted for k in models],
                                 text=row[models].round(3),textposition='outside'))
            fig.update_yaxes(range=[0,1.06],gridcolor='#eaf0f4')
            show(fig,'Published F1 by classifier','published_f1')
        with b:
            if key in ops.index:
                bars(ops.loc[key].rename(index={'sensitivity':'Sensitivity','specificity':'Specificity','ppv':'PPV','npv':'NPV','accuracy':'Accuracy'}),'Reported RF operating point','published_rf')
            else:
                bars(paper.loc[paper.index.str.startswith(exp),model] if exp!='C' else paper.loc[['C','D','E'],model],model+' · Published F1 comparison','published_comparison')
        st.download_button('Export published CSV',paper.to_csv().encode(),'published_metrics.csv','text/csv')
    else:
        st.info('This separate fixed-panel analysis uses Table 6. The paper reports Experiment E with feature selection. Click Run to evaluate this fixed panel.')
    with st.expander('Table 6 · Ranked features',expanded=row is None):
        st.dataframe(panel,hide_index=True,width='stretch')
    with st.expander('All published scores'):
        st.dataframe(paper,width='stretch')
    st.caption('ROC coordinates and participant-level predictions are unavailable for the original cohort. Run a simulation to explore ROC curves and confusion counts.')
else:
    cutoff=st.slider('Decision threshold · positive when score exceeds cutoff',0.,1.,float(cfg['threshold']),0.01)
    folds=summarize(pred,cutoff)
    pool=metrics(pred.y,pred.score,cutoff)
    cards([('Synthetic F1',f'{folds.f1.mean():.3f}'),('Synthetic AUC',f'{folds.auc.mean():.3f}'),
           ('Published F1',f'{row[model]:.3f}' if row is not None else '—'),('Pooled accuracy',f'{pool["accuracy"]:.1%}')])
    st.caption('F1 and AUC are fold means. Accuracy and confusion counts pool 51 held-out predictions. The threshold changes synthetic classifications only.')
    if warns:
        with st.expander(f'{len(warns)} training notices · review before interpreting'):
            st.write(warns)
    a,b=st.columns(2)
    with a:
        roc=go.Figure()
        for i,g in pred.groupby('fold'):
            x,y,_=roc_curve(g.y,g.score)
            roc.add_scatter(x=x,y=y,name=f'Fold {i+1}',line=dict(width=1,color=muted),mode='lines',showlegend=False)
        x,y,_=roc_curve(pred.y,pred.score)
        roc.add_scatter(x=x,y=y,name='Pooled',line=dict(width=3,color=teal),mode='lines',showlegend=False)
        roc.add_shape(type='line',x0=0,x1=1,y0=0,y1=1,line=dict(dash='dot',color=navy))
        roc.update_xaxes(title='False positive rate')
        roc.update_yaxes(title='True positive rate')
        show(roc,'Synthetic ROC · pooled and ten folds','synthetic_roc')
    with b:
        counts=[[pool['tn'],pool['fp']],[pool['fn'],pool['tp']]]
        cm=go.Figure(go.Heatmap(z=counts,x=['No response','Response'],y=['No response','Response'],
                    texttemplate='%{z}',textfont_size=22,colorscale=['#edf7f5',teal],showscale=False,zmin=0))
        cm.update_yaxes(autorange='reversed',title='Actual')
        cm.update_xaxes(title='Predicted')
        show(cm,'Synthetic confusion matrix','synthetic_confusion')
    if exp in ['D','E_fixed']:
        rank=feat.feature.value_counts()/cfg['folds']
        title='Selection frequency · D' if exp=='D' else 'Fixed panel · inclusion frequency'
        st.caption('These features have no joint selection importance. Bars show the fraction of folds containing each feature.')
    else:
        rank=feat.groupby('feature').importance.sum()/cfg['folds']
        title='Extra Trees importance · mean across folds'
        st.caption('Unselected features count as zero. Importance refers to the selector before KPCA.')
    bars(rank.nlargest(15),title,'synthetic_features',420)
    with st.expander('Fold scores and settings'):
        st.dataframe(folds,hide_index=True)
        st.json(cfg)
    files={'synthetic_predictions':pred.assign(predicted=(pred.score>cutoff).astype(int)),
           'synthetic_folds':folds,'synthetic_features':feat,'synthetic_pooled':pd.DataFrame([pool])}
    if row is not None:
        files['published_reference']=paper.loc[[key]].reset_index()
    buf=BytesIO()
    with ZipFile(buf,'w',ZIP_DEFLATED) as archive:
        for label,df in files.items():
            archive.writestr(label+'.csv',df.to_csv(index=False))
        archive.writestr('settings.json',json.dumps(dict(origin='synthetic',experiment=key,model=model,
                          config=cfg,applied_threshold=cutoff,warnings=warns),indent=2))
        for i,(label,fig) in enumerate(charts.items()):
            archive.writestr(label+'.html',fig.to_html(include_plotlyjs=True))
    st.download_button('Download run and interactive figures',buf.getvalue(),f'Synthetic_{key}_{model}.zip','application/zip')
st.divider()
st.caption('Jaworska et al. (2019) · Frontiers in Psychiatry 9, 768 · Research demonstration only. No patient records or clinical recommendations.')
