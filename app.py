from pathlib import Path
import hashlib, json, io, re, wave, base64
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import streamlit as st
import requests
from engine import run

st.set_page_config(page_title='Industrial AI | Machine Health',layout='wide')
ROOT=Path(__file__).resolve().parent; (ROOT/'data').mkdir(exist_ok=True)
st.title('Industrial AI · Machine Health Monitoring')
st.caption('Random Forest / XGBoost / Autoencoder / CNN-LSTM · Local analytics')
@st.cache_data
def load(blob,ext):
    f=io.BytesIO(blob)
    if ext=='.csv': return pd.read_csv(f)
    if ext=='.xlsx': return pd.read_excel(f)
    if ext=='.parquet': return pd.read_parquet(f)
    if ext=='.json': return pd.read_json(f)
    raise ValueError('Unsupported format')
u=st.file_uploader('Upload dataset',type=['csv','xlsx','json','parquet'])
if not u: st.info('Upload a dataset to begin. Graphs appear only after Play.'); st.stop()
blob=u.getvalue(); digest=hashlib.sha256(blob).hexdigest()[:12]
try: df=load(blob,Path(u.name).suffix.lower())
except Exception as e: st.error(str(e)); st.stop()
if df.empty: st.error('Dataset is empty'); st.stop()
df.columns=df.columns.astype(str); csv=df.to_csv(index=False).encode(); (ROOT/'data'/f'{digest}.csv').write_bytes(csv)
a,b,c=st.columns(3); a.metric('Rows',f'{len(df):,}'); b.metric('Parameters',len(df.columns)); c.metric('Missing values',int(df.isna().sum().sum()))
st.download_button('Download converted CSV',csv,file_name='converted.csv')
with st.expander('Detected parameters and dataset preview',expanded=True):
    st.dataframe(pd.DataFrame({'Parameter':df.columns,'Type':df.dtypes.astype(str).values,'Missing':df.isna().sum().values}),hide_index=True); st.dataframe(df.head(10))
with st.sidebar:
    st.header('Analysis settings'); time=st.selectbox('Time column',['(row order)']+list(df.columns),index=next((i+1 for i,v in enumerate(df.columns) if v.lower() in ['timestamp','time','datetime','date']),0)); label_options=['(unlabelled)']+[v for v in df.columns if v!=time]; label=st.selectbox('Ground truth / failure label',label_options,index=label_options.index('label') if 'label' in label_options else 0); positive=None
    if label!='(unlabelled)':
        classes=df[label].dropna().astype(str).unique().tolist(); positive=st.selectbox('Positive (fault) class',classes,index=classes.index('1') if '1' in classes else 0)
    numeric=[v for v in df.select_dtypes(include='number').columns if v not in [time,label]]; features=st.multiselect('Sensor parameters',numeric,default=numeric); window=st.slider('CNN-LSTM sequence length',5,60,20); st.caption('First 70% training · last 30% held-out test.'); play=st.button('▶ Play / Run analysis',type='primary',use_container_width=True)
key=(digest,time,label,positive,tuple(features),window)
if st.session_state.get('key')!=key: st.session_state.pop('result',None); st.session_state['key']=key; st.session_state['chat']=[]; st.session_state['limits']={}; st.session_state['alarm_seen']=None
if time!='(row order)':
    if pd.api.types.is_numeric_dtype(df[time]): axis=df[time]
    else: axis=pd.to_datetime(df[time],errors='coerce')
    if axis.isna().any(): st.error('Time column contains invalid values. Choose another column or row order.'); st.stop()
    df=df.assign(__axis=axis).sort_values('__axis',kind='stable').reset_index(drop=True); axis=df.pop('__axis')
else: axis=pd.Series(np.arange(len(df)),name='Row')
if play:
    st.session_state.pop('result',None)
    if not features: st.error('Select at least one numerical parameter.')
    else:
        try:
            with st.spinner('Training four models and evaluating held-out data…'): st.session_state['result']=run(df,features,None if label=='(unlabelled)' else label,positive,window)
            st.session_state['chat']=[]
        except Exception as e: st.error(f'Analysis failed: {e}'); st.exception(e)
r=st.session_state.get('result')
if r is None: st.info('Press Play to train the models and display graphs.'); st.stop()
for note in r['notes']: st.warning(note)
scores=r['scores']; cut=r['cut']; test=df.iloc[cut:].reset_index(drop=True); t=axis.iloc[cut:].reset_index(drop=True); names=['Ensemble','Random Forest','XGBoost','Autoencoder','CNN-LSTM']; cols=st.columns(5)
for col,name in zip(cols,names): col.metric(name+' AUC',f"{r['auc'][name]:.3f}" if name in r['auc'] else 'N/A')
st.subheader('Model performance')
st.dataframe(pd.DataFrame([{'Model':m,'Training accuracy (%)':100*r['training_accuracy'][m] if m in r['training_accuracy'] else None,'Test accuracy (%)':100*r['accuracy'][m] if m in r['accuracy'] else None,'ROC-AUC':r['auc'].get(m)} for m in names]),hide_index=True)
st.caption('Accuracy uses genuine labels and a fixed score cutoff of 0.5. Ensemble training accuracy is not reported; CNN-LSTM excludes initial incomplete windows.')
st.subheader('Sensor thresholds and alarms')
limits=st.session_state.setdefault('limits',{})
with st.form('limits_form'):
    sensor=st.selectbox('Sensor to configure',features)
    low=st.text_input('Minimum (optional)'); high=st.text_input('Maximum (optional)')
    save=st.form_submit_button('Save sensor limits')
    if save:
        try:
            lo=float(low) if low.strip() else None; hi=float(high) if high.strip() else None
            if any(not np.isfinite(v) for v in [lo,hi] if v is not None) or (lo is not None and hi is not None and lo>hi): raise ValueError('Invalid limits')
            limits[sensor]=(lo,hi)
        except ValueError as exc: st.error(str(exc))
if limits:
    st.write(pd.DataFrame([{'Sensor':p,'Minimum':v[0],'Maximum':v[1]} for p,v in limits.items()]))
    if st.button('Clear all sensor limits'): limits.clear(); st.rerun()
violations=[]
for p,(lo,hi) in limits.items():
    mask=pd.Series(False,index=df.index)
    if lo is not None: mask |= df[p]<lo
    if hi is not None: mask |= df[p]>hi
    if mask.any(): violations.append((p,int(mask.sum()),str(axis.loc[mask].iloc[-1])))
sound=st.checkbox('Enable audible alarm',value=True)
if violations:
    for p,count,last in violations: st.error(f'⚠ {p}: {count} readings outside limits; last at {last}')
else: st.info('No configured threshold violations.' if limits else 'Set sensor limits here or ask the chatbot to configure thresholds.')
def alarm_audio():
    buf=io.BytesIO(); samples=(np.sin(2*np.pi*880*np.arange(16000)/16000)*12000).astype('<i2')
    with wave.open(buf,'wb') as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(samples.tobytes())
    return buf.getvalue()
if sound and violations:
    signature=str((digest,limits,violations)); fresh=st.session_state.get('alarm_seen')!=signature
    try: st.audio(alarm_audio(),format='audio/wav',autoplay=fresh)
    except TypeError: st.audio(alarm_audio(),format='audio/wav')
    st.session_state['alarm_seen']=signature
    st.caption('If browser blocks automatic sound, press the audio play control.')

threshold=st.slider("Model score alert threshold",0.0,1.0,0.5,0.05)
# Limit rendered points only; metrics and exports use every test row.
idx=np.unique(np.linspace(0,len(t)-1,min(len(t),6000),dtype=int))
def show_graphs(name, sensor, key):
    def line_chart(x, y, title, ylabel, color, xlabel='Time / row', bounds=None, refs=()):
        from matplotlib.figure import Figure
        import matplotlib.dates as mdates
        fig=Figure(figsize=(10,3.5), layout='constrained')
        ax=fig.subplots()
        xx=np.asarray(x); yy=np.asarray(y,dtype=float)
        ax.plot(xx,yy,color=color,linewidth=1.2)
        for v in refs:
            if v is not None: ax.axhline(v,color='red',linestyle='--',linewidth=1)
        ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
        if bounds: ax.set_ylim(*bounds)
        if np.issubdtype(xx.dtype,np.datetime64):
            loc=mdates.AutoDateLocator(); ax.xaxis.set_major_locator(loc); ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax.grid(alpha=.2)
        st.pyplot(fig,clear_figure=True)
    line_chart(t.iloc[idx],test[sensor].iloc[idx],sensor+' over time',sensor,'#0284c7',refs=limits.get(sensor,()))
    line_chart(t.iloc[idx],scores[name].iloc[idx],name+' score over time','Model score','#ea580c',bounds=(0,1),refs=(threshold,))
    if name in r['curves']:
        f,z=r['curves'][name]
        line_chart(f,z,f"{name} ROC (AUC {r['auc'][name]:.3f})",'True positive rate','#16a34a',xlabel='False positive rate',bounds=(0,1))
    else:
        st.info('ROC unavailable: valid ground-truth labels with both classes are required in the test period.')

st.subheader('Interactive graphs')
section=st.radio('Graph section',['Main overview']+names[1:],horizontal=True,key='graph_section')
sensor=st.selectbox('Sensor to display',features,key='graph_sensor_'+digest)
name=st.selectbox('Model to display',names,key='graph_model_'+digest) if section=='Main overview' else section
try:
    show_graphs(name,sensor,'active_graph')
except Exception as exc:
    st.error('Graph rendering failed: '+str(exc)); st.exception(exc)
st.caption('One sensor and one model at a time. Model scores use all training features.')
export=pd.concat([t.rename('analysis_time'),test[features],scores],axis=1)
if r['truth'] is not None: export['actual_fault']=r['truth']
export['ensemble_alert']=(scores.Ensemble>=threshold).astype(int); st.download_button('Export model results CSV',export.to_csv(index=False),'model_results.csv')
st.subheader('Data assistant'); st.caption('Built-in statistical answers; optional local Ollama for natural-language questions. No cloud API required.')
summary={'rows':len(df),'test_rows':len(test),'parameters':features,'statistics':df[features].describe().to_dict(),'test_statistics':test[features].describe().to_dict(),'auc':r['auc'],'training_accuracy':r['training_accuracy'],'test_accuracy':r['accuracy'],'sensor_limits':limits,'sensor_violations':violations,'alert_threshold':threshold,'alerts':{m:int((scores[m]>=threshold).sum()) for m in names},'peak_score_time':{m:str(t.iloc[int(scores[m].argmax())]) for m in names},'correlations':test[features].corr().to_dict(),'notes':r['notes']}
with st.expander('Chatbot settings'):
    ollama=st.checkbox('Use local Ollama language model'); model=st.text_input('Ollama model','llama3.2:3b')
    st.caption('Without Ollama, ask about parameters, missing values, AUC, alerts, peaks, correlations or sensor statistics.')
def answer(q):
    match=re.fullmatch(r'set\s+(.+?)\s+(min|max)\s+(-?\d+(?:\.\d+)?)',q.strip(),re.I)
    if match:
        p=next((p for p in features if p.lower()==match[1].lower()),None)
        if p is None: return 'Unknown sensor. Available: '+', '.join(features)
        lo,hi=limits.get(p,(None,None)); v=float(match[3]); lo,hi=(v,hi) if match[2].lower()=='min' else (lo,v)
        if lo is not None and hi is not None and lo>hi: return 'Minimum cannot exceed maximum.'
        limits[p]=(lo,hi); return f'Saved {p}: minimum {lo}, maximum {hi}. Alerts updated.'
    if 'threshold' in q.lower() or 'limit' in q.lower(): return 'Enter your desired sensor limits using: set '+features[0]+' max 40 or set '+features[0]+' min 20. Values are examples only; use your equipment limits. Current limits: '+str(limits)
    if 'accuracy' in q.lower(): return 'Training accuracy: '+str(r['training_accuracy'])+'; held-out test accuracy: '+str(r['accuracy'])+' (fractions; genuine labels required).'
    if ollama:
        try:
            res=requests.post('http://localhost:11434/api/chat',json={'model':model,'stream':False,'messages':[{'role':'system','content':'Answer only from supplied computed dataset summary. Do not invent values or causal explanations. State when exact row-level data is unavailable. Scores are not calibrated probabilities.'},{'role':'user','content':json.dumps(summary,default=str)+'\nQuestion: '+q}]},timeout=120); res.raise_for_status(); return res.json()['message']['content']
        except Exception as e: return f'Local Ollama unavailable: {e}. Disable Ollama for built-in answers.'
    q=q.lower()
    if 'auc' in q or 'roc' in q or 'best model' in q: return ('ROC-AUC: '+', '.join(f'{k}: {v:.4f}' for k,v in sorted(r['auc'].items(),key=lambda a:-a[1]))) if r['auc'] else 'No valid ROC-AUC: genuine two-class test labels are required.'
    if 'missing' in q: return df.isna().sum().to_string()
    if 'alert' in q or 'anomal' in q or 'fault' in q: return f'Rows above display threshold {threshold}: '+str(summary['alerts'])+' (not confirmed failures).'
    if 'peak' in q and 'score' in q: return str(summary['peak_score_time'])
    if 'correl' in q: return test[features].corr().round(3).to_string()
    for p in features:
        if p.lower() in q:
            s=test[p]; return f'{p} (test period): mean {s.mean():.4g}, min {s.min():.4g}, max {s.max():.4g}, std {s.std():.4g}. Units are as supplied.'
    if 'parameter' in q or 'column' in q: return ', '.join(df.columns)
    if 'row' in q or 'summary' in q: return f'{len(df)} rows; {len(test)} test rows. '+str(summary['alerts'])
    return 'This question needs the local Ollama model or a more specific query about AUC, alerts, parameters, correlations or sensor statistics.'
if not st.session_state['chat']:
    st.session_state['chat']=[('assistant','What minimum or maximum thresholds should I monitor for '+', '.join(features)+'? Enter commands such as set '+features[0]+' max 40 (example only).')]
for role,msg in st.session_state['chat']:
    with st.chat_message(role): st.write(msg)
if q:=st.chat_input('Ask about your dataset or graphs'):
    st.session_state['chat'].append(('user',q)); st.session_state['chat'].append(('assistant',answer(q))); st.rerun()
